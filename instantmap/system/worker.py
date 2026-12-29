"""A serial, disposable worker. Only native workspaces survive between scenes."""
import asyncio
import contextlib
import gc
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import traceback
from runtime.stream.memory_guard import cuda_oom

PREFIX = b'IMAP_WORKER '


def warmup():
    # Never read a user's photo directory for initialization. Shift random
    # texture strips at different depths to exercise the solver's lazy kernels.
    import numpy as np
    import cv2
    import joint10
    import sfm10
    joint10.j.setup()
    rng = np.random.default_rng(7401)
    with tempfile.TemporaryDirectory(prefix='instantmap-warm-') as temp:
        texture = cv2.GaussianBlur(rng.integers(0,256,(480,800),dtype=np.uint8),(3,3),0.)
        for i in range(12):
            frame = np.vstack([texture[80*j:80*(j+1),i*d:i*d+640]
                               for j,d in enumerate((4,8,5,7,3,6))])
            if not cv2.imwrite(str(Path(temp)/f'{i:03}.jpg'),frame):
                raise OSError('Unable to create temporary warmup frames')
        sfm10.reconstruct(temp)


def serve():
    backend=os.getenv('INSTANTMAP_TRAINER','instantgs')
    # The private and stock libraries expose the same native module name.
    # Resolve it once in this child, before session setup or joint10 warmup.
    if backend=='instantpgsr':
        from ..instantpgsr import activate
        try:
            activate()
        except Exception as exc:
            print(PREFIX.decode()+json.dumps(dict(kind='failed',message=str(exc)[:360])),flush=True)
            return
    import torch
    from .pipeline import execute
    from ..sfm import session

    def interrupt(*_):
        raise KeyboardInterrupt

    def emit(kind, **data):
        print(PREFIX.decode()+json.dumps(dict(kind=kind, **data)),flush=True)

    def progress(stage,fraction,detail=''):
        emit('progress',stage=stage,fraction=fraction,detail=detail)

    signal.signal(signal.SIGTERM,interrupt)
    with session():
        if os.environ.get('INSTANTMAP_PREWARM','1')!='0':
            begin=time.monotonic()
            try:
                warmup()
                print('Kernel warmup seconds',round(time.monotonic()-begin,3),flush=True)
            except Exception:
                traceback.print_exc()
                # A failed warmup must never prevent a normal request.
                import sfm10
                sfm10.close()
            finally:
                gc.collect()
                torch.cuda.empty_cache()
        emit('ready')
        for line in sys.stdin:
            try:
                request=json.loads(line)
                source,output=request.pop('source'),request.pop('output')
                execute(source,output,progress=progress,backend=backend,**request)
                gc.collect()
                torch.cuda.empty_cache()
                emit('completed')
            except Exception as exc:
                traceback.print_exc()
                emit('failed',message='CUDA out of memory' if cuda_oom(exc) else str(exc)[:360])
                return  # Never reuse native state after an error.


class Worker:
    """Supervisor. Do not keep another scene or an unbounded allocator pool alive."""
    def __init__(self,state):
        self.state=state
        self.default_backend=os.getenv('INSTANTMAP_TRAINER','instantgs')
        self.backend=None
        self.proc=None
        self.on=None
        self.lock=asyncio.Lock()
        self.ready=False
        self.last=time.monotonic()

    async def _read(self,until,status=None):
        p=self.proc
        oom=False
        while True:
            line=await p.stdout.readline()
            if not line:
                if oom:raise RuntimeError('CUDA out of memory')
                raise RuntimeError(f'Offline worker exited ({await p.wait()})')
            self.on.write(line)
            if not line.startswith(PREFIX):
                if not oom:
                    oom=cuda_oom(line.decode('utf8','replace'))
                continue
            event=json.loads(line[len(PREFIX):])
            kind=event.pop('kind')
            if kind==until:return
            if kind=='failed':
                raise RuntimeError('CUDA out of memory' if oom else event['message'])
            if kind=='progress' and status is not None:status.update(event)

    async def _stop(self):
        p,self.proc=self.proc,None
        self.backend=None
        self.ready=False
        if p:
            if p.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    p.terminate()
            try:await asyncio.wait_for(p.communicate(),8)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):p.kill()
                await p.wait()
        if self.on:self.on.close()
        self.on=None

    def cancel(self):
        if self.proc and self.proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self.proc.terminate()

    async def _start(self,backend=None):
        # SfM-only jobs can reuse either host. A trainer switch needs a clean
        # process so Python cannot reuse the other _instantgs binary.
        if self.ready and self.proc and self.proc.returncode is None and backend in (None,self.backend):return
        await self._stop()
        backend=backend or self.default_backend
        self.on=(self.state/'warmup.log').open('wb',buffering=0)
        self.proc=await asyncio.create_subprocess_exec(sys.executable,'-Bu','-m',__name__,
            env=dict(os.environ,INSTANTMAP_TRAINER=backend),
            stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.STDOUT,
            limit=2**21,start_new_session=True)
        await self._read('ready')
        self.backend=backend
        self.ready=True
        self.last=time.monotonic()

    async def prime(self):
        async with self.lock:
            try:await self._start()
            except BaseException:
                await self._stop()
                raise

    async def run(self,status,*,backend=None,**request):
        if request.get('mode')=='gs' and backend is None:backend=self.default_backend
        async with self.lock:
            try:
                if status.get('cancel'):raise RuntimeError('Cancelled')
                await self._start(backend)
                if status.get('cancel'):raise RuntimeError('Cancelled')
                self.on.close()
                self.on=(self.state/'last-job.log').open('wb',buffering=0)
                self.proc.stdin.write((json.dumps(request)+'\n').encode())
                await self.proc.stdin.drain()
                await self._read('completed',status)
                self.last=time.monotonic()
                if os.environ.get('INSTANTMAP_PREWARM','1')=='0':
                    await self._stop()
            except BaseException:
                await self._stop()
                raise

    async def stop(self):
        async with self.lock:
            await self._stop()


if __name__=='__main__':
    try:serve()
    except KeyboardInterrupt:pass
