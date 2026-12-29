"""One on-demand, isolated InstantPGSR renderer per selected archive.

The parent owns no PLY tensors. A private socket carries bounded JSON and raw
JPEG bytes, leaving stdout and stderr available for native diagnostics.
"""
import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import threading
from time import monotonic
import weakref


_HEADER = struct.Struct('<II')
_MAX_REQUEST = 16384
_IDLE = 120.
_COLD = 45.
_HOT = 12.


def _read(sock, size):
    data = bytearray(size)
    remaining = memoryview(data)
    while remaining:
        n = sock.recv_into(remaining)
        if not n:
            raise EOFError('InstantPGSR renderer disconnected')
        remaining = remaining[n:]
    return data


def _receive(sock, *, request=False):
    size, payload = _HEADER.unpack(_read(sock, _HEADER.size))
    if (size > (_MAX_REQUEST if request else 8 << 20)
            or payload > (0 if request else 32 << 20)):
        raise RuntimeError('Invalid InstantPGSR frame size')
    message = json.loads(_read(sock, size))
    if not isinstance(message, dict):
        raise RuntimeError('Invalid InstantPGSR renderer message')
    return message, bytes(_read(sock, payload))


def _packet(message, length=0):
    raw = json.dumps(message, allow_nan=False, separators=(',', ':')).encode()
    return _HEADER.pack(len(raw), length) + raw


def _send(sock, message, data=b''):
    sock.sendall(_packet(message, len(data)))
    if data:
        sock.sendall(data)


def _release(proc, sock):
    sock.close()  # EOF asks the child to destroy the encoder and renderer.
    try:
        proc.wait(timeout=.75)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=1.)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _idle(ref):
    owner = ref()
    if owner is None:
        return
    with owner._lock:
        if owner._timer is not threading.current_thread():
            return
        delay = owner._last + _IDLE - monotonic()
        if delay > 0:
            owner._schedule(delay)
        else:
            owner._stop()


class ArchiveRenderer:
    """Synchronous viewer API for an archive registered by the trusted service."""
    def __init__(self, root, device):
        self._root = Path(root).resolve()
        self._device = int(device)
        self._lock = threading.Lock()
        self._closed = False
        self._timer = self._dispose = self._sock = self._scene = None

    @property
    def gs(self):
        """Sparse display metadata only. Never expose a second GPU model."""
        with self._lock:
            if self._closed:
                raise RuntimeError('Renderer closed')
            if self._scene is None:
                from viewer import Renderer
                self._scene = Renderer._archive(self._root, json.loads((self._root/'run.json').read_text()))
            return self._scene

    def _schedule(self, delay):
        self._timer = threading.Timer(delay, _idle, (weakref.ref(self),))
        self._timer.daemon = True
        self._timer.start()

    def _start(self):
        local, remote = socket.socketpair()
        try:
            with remote:
                proc = subprocess.Popen(
                    [sys.executable, '-Bu', '-m', 'instantmap.instantpgsr.view_worker',
                     str(remote.fileno()), str(self._device), str(self._root)],
                    pass_fds=(remote.fileno(),), stdin=subprocess.DEVNULL)
        except BaseException:
            local.close()
            raise
        self._attach(proc, local)

    def _attach(self, proc, local):
        self._sock = local
        self._last = monotonic()
        self._loaded = False
        self._dispose = weakref.finalize(self, _release, proc, local)
        self._schedule(_IDLE)

    @classmethod
    def adopt(cls, root, device, proc):
        """Own an already trained renderer. On idle expiry reopen its archive."""
        viewer = cls(root, device)
        viewer._attach(proc, proc.view_socket)
        proc.view_socket = None
        return viewer

    def _stop(self):
        if self._timer:
            self._timer.cancel()
        if self._dispose:
            self._dispose()
        self._timer = self._dispose = self._sock = None

    def prime(self):
        """Begin library imports asynchronously, before the archive exists."""
        with self._lock:
            if self._closed:
                raise RuntimeError('Renderer closed')
            if self._sock is None:
                self._start()
            self._last = monotonic()
        return self

    def _call(self, operation, params=None):
        # Reject malformed requests before starting or interrupting the worker.
        request = _packet(dict(op=operation, params=params))
        if len(request) > _MAX_REQUEST + _HEADER.size:
            raise ValueError('Render request too large')
        with self._lock:
            if self._closed:
                raise RuntimeError('Renderer closed')
            timeout = _COLD
            try:
                if self._sock is None:
                    self._start()
                if self._loaded:
                    timeout = _HOT
                self._sock.settimeout(timeout)
                self._sock.sendall(request)
                result, data = _receive(self._sock)
            except TimeoutError as exc:
                self._stop()
                raise RuntimeError(f'InstantPGSR renderer timed out after {timeout:g}s') from exc
            except (EOFError, OSError) as exc:
                self._stop()
                raise RuntimeError(f'InstantPGSR renderer unavailable: {exc}') from exc
            except BaseException:
                self._stop()
                raise
            self._last = monotonic()
            self._loaded = True
            if 'error' in result:
                if result.get('invalid'):
                    raise ValueError(result['error'])
                self._stop()
                raise RuntimeError(result['error'])
            return data, result['meta']

    def render(self, params=None):
        if params is None:
            params = {}
        if not isinstance(params, dict) or params.get('channel', 'rgb') not in ('rgb', 'depth', 'normal'):
            raise ValueError('Invalid render parameters or channel')
        return self._call('render', params)

    def info(self):
        return self._call('info')[1]

    def warmup(self, width=800, quality=85):
        return self._call('warmup', dict(width=width, quality=quality))[1]

    def close(self):
        with self._lock:
            self._closed = True
            self._scene = None
            self._stop()


def _preload():
    """Load libraries only. The training process still owns the GPU."""
    from . import activate
    activate()
    from viewer import _private_planes
    if not _private_planes:
        raise RuntimeError('Rebuild InstantPGSR with scripts/build_instantpgsr.py to render geometry')
    from scene import GaussianModel
    from .preview import PlanePreview


def _open(root, device):
    import torch
    from viewer import Renderer
    torch.cuda.set_device(device)
    return Renderer.from_run(root, planes=True)


def _respond(sock, view, request):
    try:
        op = request['op']
        data = b''
        if op == 'render':
            data, meta = view.render(request['params'])
        elif op == 'info':
            meta = view.info()
        elif op == 'warmup':
            meta = view.warmup(**request['params'])
        else:
            raise ValueError('Unknown render operation')
        _send(sock, dict(meta=meta), data)
    except ValueError as exc:
        _send(sock, dict(invalid=True, error=str(exc)[:512]))


def _serve(sock, root, device):
    view = None
    try:
        preload_error = None
        try:
            _preload()
        except Exception as exc:
            # Report import errors to the first caller, even after a long prime.
            preload_error = str(exc)
        while True:
            request, _ = _receive(sock, request=True)
            if preload_error is not None:
                raise RuntimeError(preload_error)
            if view is None:
                view = _open(root, device)
            _respond(sock, view, request)
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass
    except Exception as exc:
        _send(sock, dict(error=f'InstantPGSR renderer: {exc}'[:512]))
    finally:
        if view is not None:
            view.close()


if __name__ == '__main__':
    with socket.socket(fileno=int(sys.argv[1])) as connection:
        _serve(connection, Path(sys.argv[3]), int(sys.argv[2]))
