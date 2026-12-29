"""Desktop SSH forward and HTTPS phone endpoint. Requires only Python 3.9+, ssh and openssl."""
import asyncio
import contextlib
from copy import copy
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import shlex
import socket
import ssl
import subprocess
import sys
import tempfile
import webbrowser
from datetime import datetime

from instantmap.system.frontend import asset


MIME = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css'}
LOCAL = '127.0.0.1'


def _lan_address():
    # Prefer the physical network over a potential VPN default route on macOS.
    if sys.platform == 'darwin':
        for interface in ('en0', 'en1'):
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                ip = subprocess.check_output(
                    ['/usr/sbin/ipconfig', 'getifaddr', interface], timeout=2,
                    text=True, stderr=subprocess.DEVNULL).strip()
                if ip:
                    return ip
    try:
        # Datagram connect selects a local interface without sending a packet.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(('192.0.2.1', 9))
            return sock.getsockname()[0]
    except OSError as exc:
        raise ValueError('Cannot find a LAN interface. Specify --phone-ip.') from exc


def _interface_address(name):
    if sys.platform=='win32':
        # Adapter names can include spaces, non-ASCII characters and quotes.
        # Supply the value as data, without PowerShell string interpolation.
        if not name or len(name)>256 or any(ord(c)<32 for c in name):
            raise ValueError('Invalid network interface')
        command=(
            'Get-NetIPAddress -AddressFamily IPv4 -AddressState Preferred -ErrorAction Stop | '
            'Where-Object { $_.InterfaceAlias -eq $env:IMAP_ADAPTER -and !$_.SkipAsSource } | '
            'Select-Object -First 1 -ExpandProperty IPAddress')
        return subprocess.check_output(['powershell.exe','-NoProfile','-NonInteractive','-Command',command],
            env=dict(os.environ, IMAP_ADAPTER=name), timeout=6, text=True, stderr=subprocess.DEVNULL).strip()
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,31}',name):
        raise ValueError('Invalid network interface')
    if sys.platform=='darwin':
        return subprocess.check_output(['/usr/sbin/ipconfig','getifaddr',name],
            timeout=2,text=True,stderr=subprocess.DEVNULL).strip()
    raw=subprocess.check_output(['ip','-j','-4','addr','show','dev',name],
        timeout=2,text=True,stderr=subprocess.DEVNULL)
    for interface in json.loads(raw):
        for address in interface.get('addr_info',[]):
            if address.get('family')=='inet':return address['local']
    raise ValueError(f'No IPv4 address for {name}')


def phone_origin(a):
    """Resolve a fresh address without changing the configured interface or fixed IP."""
    if not (1 <= a.phone_port <= 65535 and 1 <= a.port <= 65535):
        raise ValueError('Invalid viewer or phone port')
    interface=getattr(a,'phone_interface',None)
    ip = ipaddress.IPv4Address(_interface_address(interface) if interface else a.phone_ip or _lan_address())
    if ip.is_unspecified or ip.is_multicast or ip.is_reserved:
        raise ValueError('Use the specific LAN IPv4 address of this machine as --phone-ip')
    if not interface and not a.phone_ip and ip.is_global:
        raise ValueError('No private LAN detected. Set --phone-ip or disable the phone listener.')
    return 'https://' + str(ip) + (f':{a.phone_port}' if a.phone_port != 443 else '')


def _openssl():
    executable=shutil.which('openssl')
    if not executable and sys.platform=='win32':
        # Git for Windows normally keeps OpenSSL off the global PATH.
        for location in ('ProgramFiles', 'ProgramW6432', 'LOCALAPPDATA'):
            directory=os.getenv(location)
            if directory:
                root=Path(directory)/'Programs' if location=='LOCALAPPDATA' else Path(directory)
                candidate=root/'Git/usr/bin/openssl.exe'
                if candidate.is_file():return str(candidate)
    return executable or 'openssl'


def _tls(a):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    if a.cert or a.key:
        if not (a.cert and a.key):
            raise ValueError('Provide both --cert and --key')
        ctx.load_cert_chain(Path(a.cert).expanduser(), Path(a.key).expanduser())
        return ctx

    # Use a config file because macOS LibreSSL does not always support -addext.
    with tempfile.TemporaryDirectory(prefix='instantmap-') as tmp:
        cert, key, conf = (Path(tmp) / name for name in ('cert.pem', 'key.pem', 'openssl.cnf'))
        conf.write_text(
            '[req]\nprompt=no\ndistinguished_name=dn\nx509_extensions=ext\n'
            f'[dn]\nCN={a.phone_ip}\n[ext]\nsubjectAltName=IP:{a.phone_ip}\n'
            'basicConstraints=critical,CA:FALSE\nextendedKeyUsage=serverAuth\n')
        try:
            subprocess.run([_openssl(), 'req', '-x509', '-newkey', 'rsa:2048', '-nodes',
                            '-sha256', '-days', '7', '-config', conf, '-out', cert,
                            '-keyout', key], check=True, capture_output=True, timeout=20,
                           stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError('Cannot create a temporary certificate. Install openssl '
                               'or provide --cert and --key. Use --no-phone for desktop only.') from exc
        ctx.load_cert_chain(cert, key)
    print('Phone HTTPS uses a temporary self-signed certificate. For trusted HTTPS '
          'supply --cert and --key.', flush=True)
    return ctx


async def _reply(writer, status, host, data=b'', mime='text/plain'):
    policy = ("default-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; "
              "script-src 'self'; style-src 'self'; img-src 'self' data: blob:; "
              f"media-src 'self' blob:; connect-src wss://{host}")
    headers = [f'HTTP/1.1 {status}', 'Connection: close', f'Content-Length: {len(data)}',
               f'Content-Type: {mime}', 'Cache-Control: no-store', 'Referrer-Policy: no-referrer',
               'X-Content-Type-Options: nosniff', 'X-Frame-Options: DENY',
               'Cross-Origin-Resource-Policy: same-origin', 'Cross-Origin-Opener-Policy: same-origin',
               'Permissions-Policy: camera=(self), microphone=(), geolocation=()',
               f'Content-Security-Policy: {policy}']
    writer.write(('\r\n'.join(headers) + '\r\n\r\n').encode('ascii') + data)
    await writer.drain()


async def _pump(reader, writer):
    while chunk := await reader.read(128 * 1024):
        writer.write(chunk)
        await writer.drain()


class _Camera:
    """A fixed static file set and a single WebSocket. Authentication stays on the GPU service."""
    def __init__(self, origin, port):
        self.origin = origin
        self.host = origin.removeprefix('https://')
        self.port = port
        self.active = 0

    async def __call__(self, reader, writer):
        self.active += 1
        try:
            if self.active > 24:
                return await _reply(writer, '503 Service Unavailable', self.host)
            await self._request(reader, writer)
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError,
                OSError, ValueError):
            pass
        finally:
            self.active -= 1
            writer.close()
            with contextlib.suppress(OSError, asyncio.TimeoutError):
                await asyncio.wait_for(writer.wait_closed(), 1)

    async def _request(self, reader, writer):
        raw = await asyncio.wait_for(reader.readuntil(b'\r\n\r\n'), 8)
        lines = raw[:-4].decode('latin1').split('\r\n')
        method, path, version = lines[0].split(' ')
        headers = {}
        for line in lines[1:]:
            name, sep, value = line.partition(':')
            name = name.lower()
            if not sep or not re.fullmatch(r'[a-z0-9_-]+', name) or name in headers:
                return await _reply(writer, '400 Bad Request', self.host)
            headers[name] = value.strip()
        navigation = (headers.get('sec-fetch-mode') == 'navigate' and
                      headers.get('sec-fetch-dest') == 'document' and path in ('/', '/phone.html'))
        if (method != 'GET' or version != 'HTTP/1.1' or headers.get('host') != self.host or
                headers.get('origin', self.origin) != self.origin or
                (not navigation and headers.get('sec-fetch-site', 'none') not in ('none', 'same-origin')) or
                'transfer-encoding' in headers or headers.get('content-length', '0') != '0'):
            return await _reply(writer, '403 Forbidden', self.host)

        if path == '/ws/phone':
            key = headers.get('sec-websocket-key', '')
            if (headers.get('origin') != self.origin or headers.get('upgrade', '').lower() != 'websocket'
                    or 'upgrade' not in headers.get('connection', '').lower().replace(' ', '').split(',')
                    or headers.get('sec-websocket-version') != '13'
                    or not re.fullmatch(r'[A-Za-z0-9+/]{22}==', key)):
                return await _reply(writer, '403 Forbidden', self.host)
            return await self._relay(reader, writer, key)

        if path == '/':
            path = '/phone.html'
        if not path.startswith('/') or 'upgrade' in headers:
            return await _reply(writer, '404 Not Found', self.host)
        file = asset(path[1:], phone=True)
        if file is None:
            return await _reply(writer, '404 Not Found', self.host)
        await _reply(writer, '200 OK', self.host, file.read_bytes(), MIME[file.suffix])

    async def _relay(self, reader, writer, key):
        upstream, out = await asyncio.wait_for(asyncio.open_connection(LOCAL, self.port), 6)
        tasks = []
        try:
            # Never forward cookies, auth headers, paths, extensions or arbitrary request bodies.
            out.write((f'GET /ws/phone HTTP/1.1\r\nHost: {LOCAL}:{self.port}\r\n'
                       f'Origin: {self.origin}\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n'
                       f'Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: {key}\r\n\r\n').encode('ascii'))
            await out.drain()
            response = await asyncio.wait_for(upstream.readuntil(b'\r\n\r\n'), 12)
            if not response.startswith(b'HTTP/1.1 101 '):
                return await _reply(writer, '502 Bad Gateway', self.host)
            writer.write(response)
            await writer.drain()
            tasks = [asyncio.create_task(_pump(reader, out)), asyncio.create_task(_pump(upstream, writer))]
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            out.close()


class PhoneListener:
    """Keep established camera sockets alive when replacing the HTTPS listener."""
    def __init__(self, args):
        self.args, self.server, self.origin = args, None, ''
        self.lock = asyncio.Lock()

    async def refresh(self):
        async with self.lock:
            origin = await asyncio.to_thread(phone_origin, self.args)
            if origin == self.origin and self.server and self.server.is_serving():
                return origin
            bound = copy(self.args)
            bound.phone_ip = origin.removeprefix('https://').split(':')[0]
            ctx = await asyncio.to_thread(_tls, bound)
            server = await asyncio.start_server(_Camera(origin, bound.port), bound.phone_ip,
                bound.phone_port, ssl=ctx, limit=16 * 1024, ssl_handshake_timeout=8)
            old, self.server, self.origin = self.server, server, origin
            if old:old.close()
            return origin

    async def __aenter__(self):
        if not getattr(self.args,'no_phone',False):
            await self.refresh()
        return self

    async def __aexit__(self,*exc):
        if self.server:self.server.close()


def _remote_path(path):
    # Preserve the remote home shorthand without evaluating arbitrary shell syntax.
    if re.match(r'^[A-Za-z]:[\\/]|^\\\\',path):
        raise ValueError('SSH paths must be on the Linux GPU host. Use /path or ~/path.')
    if path == '~':
        return '"$HOME"'
    if path.startswith('~/'):
        return '"$HOME"/' + shlex.quote(path[2:])
    return shlex.quote(path)


def _startup(a, origin):
    if not a.project or a.project.startswith('-') or a.gpu < 0:
        raise ValueError('Specify a remote project directory and one non-negative GPU index')
    args = ['./bin/instantmap', 'serve', '--gpu', str(a.gpu), '--port', str(a.port)]
    args.extend(['--mobile-url', shlex.quote(origin)] if origin else ['--no-phone'])
    if getattr(a,'state',None):
        args.extend(['--state', _remote_path(a.state)])
    for path in a.input_root or []:
        args.extend(['--input-root', _remote_path(path)])
    if a.output_root:
        args.extend(['--output-root', _remote_path(a.output_root)])
    for path in a.save_root or []:
        args.extend(['--save-root', _remote_path(path)])
    log = f'workspace/serve-{a.port}.log'
    return (f'set -e; umask 077; cd {_remote_path(a.project)}; test -x ./bin/instantmap; '
            f'mkdir -p workspace; nohup {" ".join(args)} </dev/null >>{log} 2>&1 &')


def _health(port):
    connection = http.client.HTTPConnection(LOCAL, port, timeout=3)
    try:
        connection.request('GET', '/health', headers={'Connection': 'close'})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f'Port {port} returned HTTP {response.status} for /health')
        data = json.loads(response.read(16384))
        if not isinstance(data, dict) or data.get('product') != 'InstantMAP' or data.get('status') != 'ok':
            raise RuntimeError(f'Unexpected service on port {port}')
        return data
    finally:
        connection.close()


def _publish(port, origin, check):
    # The desktop key stays on the loopback SSH forward. Never include it in a URL.
    conn = http.client.HTTPConnection(LOCAL,port,timeout=4)
    try:
        conn.request('GET','/')
        index = conn.getresponse()
        key = re.search(rb'name="local-key" content="([a-f0-9]{64})"',index.read(256*1024))
        if index.status!=200 or not key:raise RuntimeError('Desktop authentication unavailable')
        conn.request('POST','/relay',headers={'X-InstantMAP-Key':key[1].decode(),
            'X-InstantMAP-IP':origin.removeprefix('https://').split(':')[0],
            'X-InstantMAP-Port':origin.removeprefix('https://').partition(':')[2] or '443',
            'X-InstantMAP-Check':str(check)})
        response=conn.getresponse()
        if response.status!=200 or json.load(response).get('mobile')!=origin:
            raise RuntimeError('Phone address update rejected. Check --phone-port.')
    finally:
        conn.close()


async def _sync_phone(listener,data):
    if getattr(listener.args,'no_phone',False):return
    origin=await listener.refresh()
    changed=data.get('mobile')!=origin
    requested=data.get('mobile_request',0)
    if changed or requested!=data.get('mobile_check',0):
        if not data.get('relay'):
            raise RuntimeError(f'Running service advertises {data.get("mobile")!r}. '
                               'Match --phone-ip and --phone-port or upgrade the GPU service.')
        await asyncio.to_thread(_publish,listener.args.port,origin,requested)
        if changed:print(f'Phone HTTPS updated to {origin}',flush=True)


async def _watch_phone(listener,tunnel):
    if getattr(listener.args,'no_phone',False):return await tunnel.wait()
    previous = None
    # Keep a single waiter for the lifetime of this SSH process.
    exited = asyncio.create_task(tunnel.wait())
    try:
        while True:
            done,_ = await asyncio.wait([exited],timeout=2)
            if done:return exited.result()
            try:
                data=await asyncio.to_thread(_health,listener.args.port)
                await _sync_phone(listener,data)
                previous=None
            except (OSError,ValueError,RuntimeError,subprocess.SubprocessError,http.client.HTTPException) as exc:
                if str(exc)!=previous:print(f'Phone address sync will retry: {exc}',flush=True)
                previous=str(exc)
    finally:
        exited.cancel()


async def _ready(a, tunnel, listener):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 60
    started = False
    while loop.time() < deadline:
        if tunnel.returncode is not None:
            raise RuntimeError(f'SSH forwarding failed. Check {a.host} and local port {a.port}.')
        try:
            data = await asyncio.to_thread(_health, a.port)
        except ConnectionRefusedError:
            # Local forward is still negotiating the SSH session.
            pass
        except (ConnectionResetError, BrokenPipeError, http.client.RemoteDisconnected):
            # Forward is listening but the far end has no HTTP service yet.
            if not a.start:
                raise RuntimeError('GPU service unavailable. Start it remotely or use --start.') from None
            if not started:
                print(f'Starting InstantMAP on {a.host} (GPU {a.gpu})…', flush=True)
                startup = await asyncio.create_subprocess_exec('ssh', '-T', a.host, _startup(a, listener.origin))
                if await startup.wait():
                    raise RuntimeError(f'Cannot start {a.project}/bin/instantmap on {a.host}')
                started = True
                deadline = loop.time() + 300
        except (socket.timeout, TimeoutError):
            pass
        else:
            await _sync_phone(listener,data)
            return
        await asyncio.sleep(.5)
    raise RuntimeError(f'Timed out waiting for {a.host}:{a.port}. '
                       f'Check {a.project}/workspace/serve-{a.port}.log.')


async def _connect(a):
    if not re.fullmatch(r'[a-zA-Z0-9_@.:%\[\]-]+', a.host) or a.host.startswith('-'):
        raise ValueError('Specify an SSH hostname, user@host or SSH config alias')
    check_local_port(a.port)
    forward = f'{LOCAL}:{a.port}:{LOCAL}:{a.port}'
    def note(message):
        print(datetime.now().isoformat(timespec='seconds'), message, flush=True)

    # Keep the same TLS listener and certificate while re-establishing the tunnel.
    # No viewer key or phone pairing token is kept on disk by the bridge.
    async with PhoneListener(a) as listener:
        opened = False
        delay = 1
        while True:
            tunnel = await asyncio.create_subprocess_exec(
                'ssh', '-NT', *([] if sys.platform=='win32' else ['-S','none']), '-o', 'ExitOnForwardFailure=yes',
                '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=5',
                '-o', 'ServerAliveCountMax=2', '-L', forward, a.host)
            try:
                await _ready(a, tunnel, listener)
                desktop = f'http://{LOCAL}:{a.port}/'
                note(f'InstantMAP  {desktop}' + (f'  Phone HTTPS  {listener.origin}' if listener.origin else ''))
                if not opened:
                    print('Ctrl+C closes the bridge only.',flush=True)
                    if a.open:
                        await asyncio.to_thread(webbrowser.open, desktop)
                opened = True
                delay = 1
                code = await _watch_phone(listener,tunnel)
                note(f'SSH exited ({code}). Reconnecting in {delay}s.')
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, http.client.HTTPException) as exc:
                if not opened or 'advertises' in str(exc) or 'Unexpected service' in str(exc):
                    raise
                note(f'{exc} Retrying in {delay}s.')
            finally:
                if tunnel.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        tunnel.terminate()
                    await tunnel.wait()
            await asyncio.sleep(delay)
            delay = min(15, delay * 2)


def check_local_port(port):
    # A local service on this port must not be mistaken for the GPU host.
    with socket.socket() as test:
        if sys.platform=='win32':
            test.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            test.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        test.bind((LOCAL, port))


def connect(a):
    asyncio.run(_connect(a))
