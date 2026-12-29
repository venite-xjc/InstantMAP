"""Windows desktop adapter. Compute runs in the selected local WSL2 distribution.

The Windows process owns the LAN listener, certificates and browser. Only the
loopback desktop port crosses WSL. SSH clients never enter this module.
"""
import asyncio
import contextlib
import http.client
import ntpath
import os
from pathlib import Path
import platform
import re
import subprocess
import webbrowser

from . import bridge


def _wsl():
    distro = os.environ.get('INSTANTMAP_WSL_DISTRO')
    return ['wsl.exe'] + (['--distribution', distro] if distro else [])


def _translate(command, value):
    """Ask the distribution about its real mount points, including custom ones."""
    try:
        path = subprocess.check_output([*command, '-a', '-u', value], encoding='utf-8',
                                       timeout=10, stderr=subprocess.DEVNULL).rstrip('\r\n')
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise ValueError('Cannot map this drive in WSL. Check the distribution and drive.') from exc
    if not path.startswith('/') or '\n' in path:
        raise ValueError('Invalid WSL path')
    return path


def pasted_path(value):
    """Handle a Windows drive path pasted in a WSL workbench before root validation."""
    if isinstance(value, str) and re.match(r'^[A-Za-z]:[\\/]', value):
        if platform.system() != 'Linux' or 'microsoft' not in platform.release().lower():
            raise ValueError('Use a directory on the GPU host.')
        return _translate(['/usr/bin/wslpath'], ntpath.normpath(value))
    return value


def _linux_path(value):
    value = os.fspath(value)
    if not value or value.startswith(('\\\\', '//')):
        raise ValueError('Use a local drive path or an absolute path inside the WSL distribution.')
    if value.startswith(('/', '~/')) or value == '~':
        return value
    absolute = ntpath.abspath(ntpath.expanduser(value))
    if absolute.startswith('\\\\'):
        raise ValueError('Use an absolute Linux path for a WSL share.')
    return _translate([*_wsl(), '--exec', '/usr/bin/wslpath'], absolute)


def _command(args, origin=''):
    checkout = os.getenv('INSTANTMAP_WSL_ROOT') or Path(__file__).resolve().parents[2]
    root = _linux_path(checkout)
    if not root.startswith('/'):
        raise ValueError('INSTANTMAP_WSL_ROOT must be an absolute Linux or Windows path.')
    command = [*_wsl(), '--cd', root, '--exec', 'bash', 'bin/instantmap', args.action]
    # Send arguments individually. Never join operator paths into shell code.
    host_only = {'action', 'open', 'phone_port', 'phone_ip', 'phone_interface',
                 'cert', 'key', 'mobile_url', 'depth_options'}
    paths = {'input', 'output', 'input_root', 'output_root', 'save_root', 'state'}
    for key, value in vars(args).items():
        if key == 'input_root' and not value:
            value = os.getenv('INSTANTMAP_WINDOWS_INPUT')
        if key in host_only or value is None or value is False:
            continue
        flag = '--' + key.replace('_', '-')
        if key in paths:
            for path in value if isinstance(value, list) else [value]:
                command.extend([flag, _linux_path(path)])
        elif key == 'views':
            command.extend([flag, *map(str, value)])
        elif value is True:
            command.append(flag)
        else:
            command.extend([flag, str(value)])
    if origin:
        command.extend(['--mobile-url', origin])
    return command


async def _serve(args):
    if args.mobile_url:
        raise ValueError('--mobile-url is reserved for a Linux service using a separate phone bridge.')
    bridge.check_local_port(args.port)
    async with bridge.PhoneListener(args) as listener:
        command = await asyncio.to_thread(_command, args, listener.origin)
        process = await asyncio.create_subprocess_exec(*command)
        try:
            deadline = asyncio.get_running_loop().time() + 300
            while process.returncode is None:
                try:
                    status = await asyncio.to_thread(bridge._health, args.port)
                except (OSError, http.client.HTTPException):
                    if asyncio.get_running_loop().time() >= deadline:
                        raise RuntimeError('WSL service did not start. Check localhost forwarding and the WSL logs.')
                    await asyncio.sleep(.5)
                else:
                    await bridge._sync_phone(listener, status)
                    if args.open:
                        await asyncio.to_thread(webbrowser.open, f'http://127.0.0.1:{args.port}/')
                    return await bridge._watch_phone(listener, process)
            return process.returncode
        finally:
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.terminate()
                await process.wait()


def launch(args):
    """Forward an already validated local compute command to Linux."""
    try:
        if args.action == 'serve':
            code = asyncio.run(_serve(args))
        else:
            code = subprocess.run(_command(args)).returncode
    except FileNotFoundError as exc:
        raise RuntimeError('WSL is unavailable. Install WSL2 or use connect for a remote GPU.') from exc
    if code:
        raise SystemExit(code)
