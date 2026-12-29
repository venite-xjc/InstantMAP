"""Transfer a phone PGSR fit to a renderer without reopening CUDA or the PLY.

Each child runs one solve. The same thread handles preview requests between
scoring batches, so the native renderer and plane buffers are never reentrant.
The archive is still the source of truth on failure, restore and idle expiry.
"""
import json
import logging
import os
import select
import socket
import subprocess

_FD = 'INSTANTMAP_VIEW_FD'
_root = _model = _connection = _viewer = None


def spawn(cmd, *, env, **kwargs):
    from phone_refit import ENV
    if (env.get('INSTANTMAP_HANDOFF', '1') == '0'
            or json.loads(env[ENV])['backend'] != 'instantpgsr'):
        return subprocess.Popen(cmd, env=env, **kwargs)
    local, child = socket.socketpair()
    try:
        with child:
            fd = child.fileno()
            proc = subprocess.Popen(cmd, env={**env, _FD: str(fd)}, pass_fds=(fd,), **kwargs)
    except BaseException:
        local.close()
        raise
    proc.view_socket = local
    return proc


def pending(proc):
    return isinstance(getattr(proc, 'view_socket', None), socket.socket)


def detach(proc):
    if pending(proc):
        proc.view_socket.close()
        proc.view_socket = None


def retain(root, gaussian):
    global _model, _root
    if _FD in os.environ:
        _root, _model = root.resolve(), gaussian


def model(root):
    return _model if _root is not None and root.resolve() == _root else None


def publish(root, data, write_json):
    global _connection, _viewer
    write_json(root/'published.json', dict(registered=data['registered']))
    if _FD not in os.environ:
        return
    _connection = socket.socket(fileno=int(os.environ.pop(_FD)))
    try:
        from viewer import Renderer
        if model(root) is None:
            raise RuntimeError('Missing resident Gaussian model')
        _viewer = Renderer.from_run(root, planes=True, trained=_model)
        # Prioritize the first frame over starting the quality sweep.
        pump(timeout=2.)
        pump(timeout=.1)  # Validation immediately follows the first render.
    except Exception:
        logging.exception('Could not present the resident model')
        _close()


def _close():
    global _connection, _viewer
    if _connection is not None:
        _connection.close()
        _connection = None
    if _viewer is not None:
        _viewer.close()
        _viewer = None


def pump(timeout=0.):
    if _connection is None:
        return
    from instantmap.instantpgsr.view_worker import _receive, _respond
    try:
        if select.select([_connection], [], [], timeout)[0]:
            request, _ = _receive(_connection, request=True)
            _respond(_connection, _viewer, request)
    except (EOFError, BrokenPipeError, ConnectionResetError):
        _close()
    except Exception:
        logging.exception('Resident viewer stopped')
        _close()


def finish():
    """A ready model remains usable even if background scoring failed."""
    if _connection is None:
        return
    try:
        (_root/'quality.done').touch()
        import torch
        from instantmap.zipdepth.inference import _engine
        _engine.cache_clear()
        torch.cuda.empty_cache()
        while _connection is not None:
            pump(timeout=None)
    finally:
        _close()
