"""Prepare a single isolated rebuild while the phone is still capturing."""
import json
import logging
import os
import handoff
from pathlib import Path
import subprocess
import sys
import select
from types import SimpleNamespace
from time import perf_counter

HERE = Path(__file__).resolve().parent


def configure(phone, env):
    from phone_refit import ENV, normalize
    settings = normalize(getattr(phone, 'phone_refit', {'backend': 'instantgs'}))
    env[ENV] = json.dumps(settings, sort_keys=True)
    return env[ENV]


def _prepare(owner, folder, free, *, standby=False):
    if os.getenv('INSTANTMAP_PREWARM','1')=='0':
        return
    try:
        env=dict(os.environ)
        env.pop('STREAM_TRACK_GPU',None)
        env.pop('STREAM_REPLAY_CAPTURE',None)
        owner.prepared_refit = configure(owner, env)
        # Imports are useful even when there is no room to warm the GPU.
        mode = 'standby' if standby else ('warm' if free and free>=8*2**30 else 'import')
        with (folder/('standby.log' if standby else 'prepare.log')).open('ab') as log:
            owner.offline_process=handoff.spawn([sys.executable,'-Bu',str(Path(__file__).resolve()),mode],
                cwd=HERE,env=env,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT)
    except Exception:
        logging.exception('Prestart unavailable, will launch on demand')


def prepare(phone, free):
    if phone is None or not phone.archive or phone.incoming < 4 or phone.finish.is_set():
        return
    backend = getattr(phone, 'phone_refit', {}).get('backend', 'instantgs')
    if getattr(phone, 'prepared_backend', None) == backend:
        return
    discard(phone)
    phone.prepared_backend = backend
    _prepare(phone, phone.archive.path, free() if callable(free) else free)


def standby(folder, options):
    """Import one potential rerun worker. No synthetic solve or model allocation."""
    owner=SimpleNamespace(phone_refit=options)
    _prepare(owner, folder, None, standby=True)
    return owner


def discard(phone):
    p=getattr(phone,'offline_process',None)
    if p is not None:
        phone.offline_process=None
        handoff.detach(p)
        if p.poll() is None:p.terminate()
        try:p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        if p.stdin and not p.stdin.closed:
            try:p.stdin.close()
            except BrokenPipeError:pass


def submit(phone, run, cmd, env):
    settings = configure(phone, env)
    p=getattr(phone,'offline_process',None)
    # Native extensions share a module name. Only the preset and prior can
    # safely change after imports, never the selected native backend.
    if (p is not None and p.poll() is None
            and json.loads(phone.prepared_refit)['backend']==json.loads(settings)['backend']):
        try:
            p.stdin.write((json.dumps([Path(cmd[2]).name,cmd[3:],perf_counter(),settings])+'\n').encode())
            p.stdin.close()
            phone.offline_process=None
            return p
        except BrokenPipeError:
            logging.warning('Rebuild worker exited while preparing, launching on demand')
    discard(phone)
    with (run/'worker.log').open('xb') as log:
        return handoff.spawn(cmd,cwd=HERE,env=env,stdin=subprocess.DEVNULL,
                                stdout=log,stderr=subprocess.STDOUT)


def main():
    os.umask(0o077)
    from phone_refit import activate
    options = activate()
    start=perf_counter()
    try:
        from instantmap.system.worker import warmup
        import joint10, offline_worker, resume_worker, quality_scan, viewer
        from geometry_filter import _kernel,enabled
        if enabled():_kernel()
        mode=sys.argv[1]
        if options.get('zipdepth'):
            from instantmap.zipdepth import trt
            if trt.PLAN.is_file() and os.getenv('INSTANTMAP_ZIPDEPTH_BACKEND')!='torch':
                try:trt.bindings()
                except ImportError:pass
        if mode=='warm' and joint10.j.torch.cuda.mem_get_info()[0]>=8*2**30:
            try:
                warmup()
            finally:
                joint10.sfm10.close()
                joint10.j.torch.cuda.empty_cache()
            if options.get('zipdepth'):
                from instantmap.zipdepth.inference import get_engine
                get_engine('cuda:0')
    except Exception:
        logging.exception('No synthetic warmup')
    elapsed=perf_counter()-start
    print('Prepared in',elapsed,flush=True)
    if sys.argv[1]=='standby' and not select.select([sys.stdin],[],[],120.)[0]:
        return
    line=sys.stdin.buffer.readline(65536)
    if not line:return
    script,args,requested,settings=json.loads(line)
    from phone_refit import ENV, normalize
    selected = normalize(json.loads(settings))
    if selected['backend'] != options['backend']:
        raise ValueError('Prepared trainer changed')
    os.environ[ENV] = json.dumps(selected)
    output=Path(args[args.index('--out')+1])
    with (output.parent/'worker.log').open('xb') as log:
        os.dup2(log.fileno(),1)
        os.dup2(log.fileno(),2)
    print('Prepared during capture',round(elapsed,3),'s. Remaining wait',
          round(max(0.,start+elapsed-requested),3),
          flush=True)
    if script=='offline_worker.py':
        from offline_worker import main as run
    elif script=='resume_worker.py':
        from resume_worker import main as run
    else:
        raise ValueError('Unknown phone rebuild')
    try:
        run(args)
    finally:
        handoff.finish()


if __name__=='__main__':main()
