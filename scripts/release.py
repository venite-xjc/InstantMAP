"""Source archives only. Operator configuration, binaries and data never ship."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
from time import gmtime
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
COMMON = ('LICENSE', 'THIRD_PARTY_NOTICES.md', 'third_party/licenses/ZipDepth.txt',
          '.gitignore', '.gitattributes', 'SECURITY.md')
INCLUDE = COMMON + ('bin','instantmap','frontend','runtime/fast','runtime/stream','runtime/gsenv.sh',
           'scripts','docs','requirements-sfm.txt','requirements.txt',
           'CONTRIBUTING.md', '.github/workflows/ci.yml',
           '.launch.env.example','Start InstantMAP.command','instantmap.cmd','README.md','README.zh-CN.md','CITATION.cff')
SOURCE_TYPES = {'.py', '.cc', '.cu', '.cpp', '.h', '.cuh', '.md', '.sh', '.js', '.cjs',
                '.mjs', '.css', '.html', '.command'}
EXTRA = {'bin/instantmap','frontend/garden.bin','runtime/fast/gpu/vendor/LICENSE','runtime/fast/hip/gpu/vendor/LICENSE','docs/mip360-raw.tar.gz',
         'docs/instantpgsr.csv','docs/instantpgsr-v2.csv','docs/mip360.csv','docs/zipdepth.csv',
         'docs/zipdepth-patch.csv','frontend/InstantMAP.png','frontend/mark.svg',
         'docs/assets/instantmap-demo.avif','docs/assets/instantmap-demo.jpg','docs/assets/instantmap-demo.mp4',
         'docs/assets/banner.svg','docs/assets/benchmark.svg','docs/assets/benchmark.zh-CN.svg',
         'docs/sfm-benchmarks.csv','docs/sfm-solver.csv',
         'docs/assets/workbench-offline.gif','docs/assets/workbench-phone.gif','docs/assets/workbench-review.gif',
         'docs/assets/workbench.jpg','docs/assets/workbench-gs.jpg','docs/assets/showcase.jpg',
         'docs/assets/workbench-live.png','docs/assets/workbench-live-dark.png',
         'docs/nvs-scenes.csv','docs/render-gallery.csv','docs/assets/novel-views.jpg',
         'docs/assets/cloud.jpg','docs/assets/view.jpg',
         'docs/assets/cloud.zh-CN.jpg','docs/assets/view.zh-CN.jpg'}
EXTRA.update(f'docs/assets/badges/{name}.svg' for name in (
    'en', 'zh', 'install', 'install-zh', 'cli', 'cli-zh', 'web', 'web-zh', 'license'))
SKIP = {'__pycache__','pydeps','.venv','build','.DS_Store','server.py'}
LOCAL_ONLY = {'scripts/benchmark_vggt.py', 'scripts/score_vggt.py', 'scripts/compare_v10.py',
              'scripts/render_planes.py', 'docs/VALIDATION.md'}
GS = {'bridge9.py','errors9.cc','gs_pipe.py','infra8.py','joint6.py','joint7.py',
      'joint9.py','joint10.py','pack7.cc','pyramid7.py','pyramid7.cu','pyramid8.py',
      'pyramid8.cu','shared_rgb.cu','shared_rgb.py','summary6.py'}


def sources():
    for name in INCLUDE:
        item = ROOT / name
        if item.is_symlink() or item.resolve() != item or not item.exists():
            raise FileNotFoundError(name)
        for path in sorted(item.rglob('*')) if item.is_dir() else [item]:
            rel = path.relative_to(ROOT)
            if rel.as_posix() in LOCAL_ONLY:
                continue
            if rel.parts[:2] == ('instantmap', 'web') or rel.parts[:3] in {
                    ('runtime','stream','samples'), ('runtime','stream','tests')}:
                continue
            if not path.is_file() or path.is_symlink() or set(rel.parts) & SKIP:
                continue
            if path != item and any(part.startswith('.') for part in rel.parts):
                continue
            apple = rel.parts[:3] == ('runtime', 'fast', 'apple') and (
                path.suffix in ('.metal', '.mm', '.hpp') or
                path.name in ('Makefile', 'solver.mk', 'bindings.patch', 'LICENSE-CudaSift'))
            if not apple and path.suffix not in SOURCE_TYPES and rel.as_posix() not in EXTRA and name != rel.as_posix():
                continue
            yield rel.as_posix()


def standalone(path):
    if path.startswith('runtime/fast/'):
        return Path(path).name not in GS
    if path.startswith('runtime/stream/'):
        rel = Path(path).relative_to('runtime/stream')
        return rel.parts[0] in ('fastpose','front','localba','asyncba') or str(rel) in ('build.sh','native.cc','stream.py','tracker.py')
    return path.startswith('instantmap/sfm/') or path in (
        'instantmap/__init__.py','scripts/env.sh','scripts/bootstrap.sh',
        'scripts/check_native.py','requirements-sfm.txt')


def depth_only(path):
    return path.startswith('instantmap/zipdepth/') or path in (
        'instantmap/__init__.py','scripts/setup_zipdepth.py','scripts/build_zipdepth_trt.py',
        'scripts/check_native.py')


def source_bundle(folder, files):
    """An independent, cloneable snapshot. Never stage files in the developer's checkout."""
    target = folder / 'InstantMAP.bundle'
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp) / 'InstantMAP'
        work.mkdir()
        for name in files:
            src, dst = ROOT/name, work/name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
            dst.chmod(0o755 if src.stat().st_mode & 0o111 else 0o644)
        env = {k:v for k,v in os.environ.items() if not k.startswith('GIT_')}
        env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM='1')
        if 'SOURCE_DATE_EPOCH' in env:
            date = f"@{int(env['SOURCE_DATE_EPOCH'])} +0000"
            env.update(GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
        def git(*args):
            subprocess.run(['git','-c','user.name=InstantMAP contributors','-c','user.email=',
                            '-c','core.hooksPath=/dev/null',*args], cwd=work, env=env, check=True)
        git('init','-q','-b','main')
        git('add','--',*files)
        git('commit','-qm','InstantMAP source snapshot')
        bundle = Path(tmp)/target.name
        git('bundle','create',str(bundle),'HEAD','main')
        git('bundle','verify',str(bundle))
        bundle.replace(target)
    return target


def add_source(archive, name, relative):
    """Normalize archive permissions, including on hosts with a restrictive umask."""
    src = ROOT / relative
    stamp = int(os.getenv('SOURCE_DATE_EPOCH', int(src.stat().st_mtime)))
    info = ZipInfo(name, date_time=gmtime(max(stamp, 315532800))[:6])
    info.create_system = 3
    info.external_attr = (0o100755 if src.stat().st_mode & 0o111 else 0o100644) << 16
    archive.writestr(info, src.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)


def release(folder, *, bundle=False):
    folder = Path(folder).resolve()
    folder.mkdir(exist_ok=True, parents=True)
    files = sorted(sources())
    missing = EXTRA.difference(files)
    if missing:
        raise RuntimeError(f'Missing release assets: {sorted(missing)}')
    archives = []
    for title, choose, readme in [('InstantMAP',lambda path: True,None),
                                  ('InstantMAP-SfM', standalone, 'docs/SFM.md'),
                                  ('InstantMAP-ZipDepth', depth_only, 'docs/ZIPDEPTH_STANDALONE.md')]:
        archive = folder / (title+'.zip')
        with ZipFile(archive, 'w', compression=ZIP_DEFLATED, compresslevel=9) as z:
            for rel in files:
                if rel in COMMON or choose(rel):
                    add_source(z, title+'/'+rel, rel)
            if readme:
                add_source(z, title+'/README.md', readme)
        with ZipFile(archive) as z:
            if z.testzip():
                raise RuntimeError(f'Invalid source archive {archive}')
            print(archive.name, len(z.namelist()), 'files', archive.stat().st_size, 'bytes')
        archives.append(archive)
    if bundle:
        archives.append(source_bundle(folder,files))
    checksums = ''.join(f'{hashlib.sha256(a.read_bytes()).hexdigest()}  {a.name}\n' for a in archives)
    (folder/'SHA256SUMS').write_text(checksums)
    return archives


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', action='store_true', help='Also create a local Git snapshot with a new history')
    release(ROOT/'dist', bundle=parser.parse_args().bundle)
