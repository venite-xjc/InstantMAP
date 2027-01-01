"""Command-line interface. Only the selected operation loads native code."""
import argparse
import json
import os
from pathlib import Path
import sys

from . import __version__


def configure(gpu):
    if gpu is None or gpu<0:raise ValueError('Specify one GPU index')
    os.environ['CUDA_VISIBLE_DEVICES']=str(gpu)
    os.environ['STREAM_TRACK_GPU']=str(gpu)
    if os.getenv('SFM_BACKEND','cuda').strip().lower()=='hip':
        os.environ['HIP_VISIBLE_DEVICES']=str(gpu)
    root=Path(__file__).resolve().parents[1]
    paths=[root,root/'runtime/fast',root/'runtime/fast/gpu',root/'runtime/stream',root/'runtime/fast/pydeps']
    if os.getenv('INSTANTGS_ROOT'):paths.append(Path(os.environ['INSTANTGS_ROOT']))
    sys.path[:0]=list(map(str,paths))
    os.environ['PYTHONPATH']=os.pathsep.join(dict.fromkeys([*map(str,paths),*os.getenv('PYTHONPATH','').split(os.pathsep)]))


def parse():
    p=argparse.ArgumentParser(prog='instantmap',description='InstantMAP · reconstruct a scene from unposed images')
    # Preserve WSL paths such as /home/user and Windows drive letters until
    # the host launcher has resolved them in the selected distribution.
    path_arg=str if sys.platform=='win32' else Path
    p.add_argument('--version',action='version',version=__version__)
    commands=p.add_subparsers(required=True,dest='action')
    for mode,help_text in [('sfm','Sparse reconstruction → COLMAP'),('gs','SfM + 3DGS → COLMAP and Gaussian PLY')]:
        job=commands.add_parser(mode,help=help_text)
        job.add_argument('-i','--input',required=True,type=path_arg,help='Image directory or video file')
        job.add_argument('-o','--output',required=True,type=path_arg,help='New or empty directory')
        job.add_argument('--video',action='store_true',help='Use sequential matching for ordered images (automatic for video files)')
        job.add_argument('--fps',type=float,default=5,help='Video file sampling rate')
        job.add_argument('--width',type=int,default=0,help='Video frame width cap, 0 = original')
        if mode=='gs':
            job.add_argument('--geometry',action='store_true',help='Multi-view floater suppression and scale bounds')
            job.add_argument('--pgsr-preset',choices=('fast','full'),
                             help='InstantPGSR V2 full-image loss for one rotating view or all views in each batch')
            job.add_argument('--pgsr-distortion',type=float,metavar='WEIGHT',
                             help='InstantPGSR V2 ray depth distortion weight in [0,10], default 0.4, 0 to disable')
            job.add_argument('--zipdepth',action='store_true',
                             help='Enable ZipDepth depth supervision for InstantPGSR (off by default)')
            job.add_argument('--zipdepth-weight',type=float,metavar='WEIGHT',
                             help='ZipDepth loss weight in (0, 10], default 0.5. Requires --zipdepth')
            job.add_argument('--zipdepth-patch',type=float,metavar='FRACTION',
                             help='Maximum local structure fraction in [0, 1]. Default 0.5 on supported builds, 0 for pixel-only. Requires --zipdepth')
            job.add_argument('--backend',default=os.getenv('INSTANTMAP_TRAINER','instantgs'),
                             help='instantgs (default), instantpgsr (single-view planes), or an installed trainer')
        job.add_argument('--gpu',type=int,default=0)
    planes=commands.add_parser('planes',help='Export RGB, normals, distance, alpha and depth from a saved model')
    planes.add_argument('-i','--input',type=path_arg,required=True,help='InstantMAP result with cameras.json and .instantmap/')
    planes.add_argument('-o','--output',type=path_arg,required=True,help='New or empty directory for NPZ maps')
    planes.add_argument('--gpu',type=int,default=0)
    selection=planes.add_mutually_exclusive_group(required=True)
    selection.add_argument('--views',nargs='+',type=int,help='Zero-based camera indices from cameras.json')
    selection.add_argument('--all',action='store_true',help='One full-resolution NPZ per camera')
    gui=commands.add_parser('serve',help='Single-GPU desktop application and phone service')
    gui.add_argument('--gpu',type=int,default=0)
    gui.add_argument('--input-root',type=path_arg,action='append',help='Repeat for multiple input roots')
    gui.add_argument('--output-root',type=path_arg,help='Default save folder (project workspace/results)')
    gui.add_argument('--save-root',type=path_arg,action='append',help='Additional writable folder for exports (repeatable)')
    gui.add_argument('--state',type=path_arg,help='Capture and session directory (project workspace/state)')
    gui.add_argument('--mobile-url',help='Phone relay HTTPS origin, if using SSH')
    connect=commands.add_parser('connect',help='SSH bridge from Windows, Mac or Linux to a Linux GPU host')
    connect.add_argument('host')
    connect.add_argument('--start',action='store_true',help='Start the remote GPU service if necessary')
    connect.add_argument('--project',default='code/InstantMAP',help='Project relative to remote home, or absolute')
    connect.add_argument('--gpu',type=int,default=0)
    connect.add_argument('--input-root',action='append')
    connect.add_argument('--output-root',help='Default save folder on the GPU host')
    connect.add_argument('--save-root',action='append',help='Additional writable folder on the GPU host (repeatable)')
    connect.add_argument('--state',help='Capture and session directory on the GPU host')
    for command in (gui,connect):
        command.add_argument('--no-phone',action='store_true',help='Skip the phone HTTPS listener')
        command.add_argument('--port',type=int,default=17501,help='Loopback viewer port')
        command.add_argument('--phone-port',type=int,default=17502)
        address=command.add_mutually_exclusive_group()
        address.add_argument('--phone-ip',help='Fixed LAN IPv4 address for the HTTPS camera page')
        address.add_argument('--phone-interface',help='Follow IPv4 changes on a network interface, e.g. en0')
        command.add_argument('--cert',help='PEM certificate for phone HTTPS listener')
        command.add_argument('--key',help='PEM private key')
        command.add_argument('--open',action='store_true',help='Open the desktop browser')
    check=commands.add_parser('doctor',help='Report installed dependencies and GPU availability')
    check.add_argument('--gpu',type=int,default=0)
    args=p.parse_args()
    if args.action in ('connect','serve'):
        if not 1<=args.port<=65535 or not 1<=args.phone_port<=65535:
            p.error('Invalid viewer or phone port')
        if args.no_phone and getattr(args,'mobile_url',None):
            p.error('--no-phone cannot be used with --mobile-url')
    if args.action=='gs':
        from .system.pipeline import check_distortion, zipdepth_options
        try:check_distortion('gs',args.backend,args.pgsr_distortion)
        except ValueError as exc:p.error(str(exc))
        if args.pgsr_preset and args.backend != 'instantpgsr':
            p.error('--pgsr-preset requires --backend instantpgsr')
        if args.geometry and args.backend != 'instantgs':
            p.error('--geometry requires --backend instantgs')
        try:args.depth_options=zipdepth_options('gs',args.backend,args.zipdepth,args.zipdepth_weight,args.zipdepth_patch)
        except ValueError as exc:p.error(str(exc))
    return args


def doctor(root):
    """Check the native components built in this checkout, even without Torch."""
    import platform
    import shutil
    import subprocess

    runtime = root / 'runtime'
    backend = (os.environ.get('SFM_BACKEND') or 'cuda').strip().lower()
    if backend not in ('cuda', 'hip'):
        raise RuntimeError(f"Unsupported SFM_BACKEND={backend!r}; expected 'cuda' or 'hip'")
    gpu_dir = runtime / ('fast/gpu_hip' if backend == 'hip' else 'fast/gpu')
    full = backend == 'cuda' and (gpu_dir / '_fixed_ba.so').is_file()
    online = backend == 'cuda' and (runtime / 'stream/_stream_map.so').is_file()
    target = 'full' if full else 'sfm'
    flags = ['--skip-pgsr'] if full else []
    if online and not full:
        flags.append('--with-online')
    print(platform.platform(), sys.version)
    if backend == 'hip':
        print('hipcc', shutil.which('hipcc'))
    else:
        print('nvcc', shutil.which('nvcc'))
    if not (gpu_dir / '_graph10.so').is_file():
        raise RuntimeError(f'Build SfM first with SFM_BACKEND={backend} bash runtime/fast/build.sh sfm '
                           'or bash scripts/bootstrap.sh sfm')
    # Use the installer probes in their own process to preserve the CUDA import order.
    sys.stdout.flush()
    result = subprocess.run([sys.executable, '-B', str(root/'scripts/check_native.py'), target, *flags])
    if result.returncode:
        raise RuntimeError(f'{target} checks failed. See docs/INSTALL.md for build requirements.')
    if full:
        from .system.capabilities import doctor as optional_features
        optional_features()
    else:
        print('SfM installation. For InstantGS and the workbench run bash scripts/bootstrap.sh full.')


def main():
    os.umask(0o077)
    a=parse()
    if a.action=='connect':
        from .system.bridge import connect
        return connect(a)
    if sys.platform=='win32':
        from .system.windows import launch
        return launch(a)
    configure(a.gpu)
    if a.action=='planes':
        from .system.planes import export_planes
        export_planes(a.input, a.output, a.views)
        return
    if a.action=='serve':
        # The default workspace must survive launching from a different cwd.
        workspace=Path(__file__).resolve().parents[1]/'workspace'
        a.state=(a.state or workspace/'state').expanduser().resolve()
        a.output_root=a.output_root or workspace/'results'
        os.environ['INSTANTMAP_STATE']=str(a.state)
        from .system.online import serve
        return serve(a)
    if a.action=='doctor':
        return doctor(Path(__file__).resolve().parents[1])
    # Let the transactional output context clean up a cancelled Web job.
    import signal
    def stop(signum,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    from .system.pipeline import execute
    def report(stage,fraction,detail=''):
        print('IMAP_EVENT '+json.dumps(dict(stage=stage,fraction=fraction,detail=detail)),flush=True)
    result=execute(a.input,a.output,mode=a.action,video=a.video,fps=a.fps,width=a.width,backend=getattr(a,'backend','instantgs'),geometry=getattr(a,'geometry',False),
                   pgsr_preset=getattr(a,'pgsr_preset',None),pgsr_distortion=getattr(a,'pgsr_distortion',None),
                   progress=report,**getattr(a,'depth_options',{}))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:raise SystemExit(130)
    except Exception as error:
        if os.getenv('INSTANTMAP_DEBUG'):raise
        print(f'InstantMAP: {error}',file=sys.stderr)
        raise SystemExit(1)
