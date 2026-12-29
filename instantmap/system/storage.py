"""Server-side input and export locations. Read and write roots are independent."""
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import tempfile
from threading import Lock

from .pipeline import IMAGES, MOVIES


_UNSAFE = 'Unsafe result path'
_CHANGED = 'Result has changed. Review it again.'
_UNKNOWN = 'Result contains unrecognized files'


def _linked(info):
    # On Windows a directory junction need not have the symlink bit set.
    return (stat.S_ISLNK(info.st_mode) or
            getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _mounts():
    # ismount alone cannot identify a same-device Linux bind mount.
    try:
        rows = Path('/proc/self/mountinfo').read_bytes().splitlines()
    except OSError:
        return set()
    paths = set()
    for row in rows:
        fields = row.split(maxsplit=5)
        if len(fields) >= 5:
            raw = re.sub(rb'\\([0-7]{3})', lambda m: bytes([int(m[1], 8)]), fields[4])
            paths.add(os.fsdecode(raw))
    return paths


def snapshot_tree(path, *, allowed_dir=None):
    """Fingerprint an owned tree without reading image or model contents.

    Paths in the returned file set are relative and always use forward slashes.
    The public PLY and the renderer's copy often share a single inode.
    """
    path = Path(path)
    if not path.is_absolute() or path == path.parent or path.resolve(strict=True) != path:
        raise ValueError(_UNSAFE)
    files, sizes, mounts = set(), {}, _mounts()
    digest = hashlib.sha256()
    device = path.lstat().st_dev

    def visit(item, relative):
        info = item.lstat()
        if _linked(info) or info.st_dev != device or str(item) in mounts:
            raise ValueError(_UNSAFE)
        # Renaming the top directory into private staging changes its ctime.
        fields = (relative, info.st_dev, info.st_ino, info.st_mode, info.st_size,
                  info.st_mtime_ns, info.st_ctime_ns if relative else None)
        digest.update(repr(fields).encode('utf-8'))
        if stat.S_ISDIR(info.st_mode):
            if os.path.ismount(item):
                raise ValueError(_UNSAFE)
            if relative and allowed_dir and not allowed_dir(relative):
                raise ValueError(_UNKNOWN)
            for child in sorted(item.iterdir(), key=lambda p: p.name):
                visit(child, relative + '/' + child.name if relative else child.name)
        elif relative and stat.S_ISREG(info.st_mode):
            files.add(relative)
            sizes[info.st_ino or relative] = info.st_size
        else:
            raise ValueError(_UNSAFE)

    visit(path, '')
    return digest.hexdigest(), files, sum(sizes.values())


def delete_trees(snapshots):
    """Detach *all* approved trees, verify them again, then remove their data.

    Each staging directory is private and on the source filesystem. A failed
    move or a substituted directory aborts before the first unlink.
    """
    staged = {}
    try:
        for root in snapshots:
            # The caller just validated the entire inventory. Recheck cheap
            # path invariants here and all file identities once detached.
            if (not root.is_absolute() or root == root.parent or root.resolve(strict=True) != root
                    or _linked(root.lstat()) or os.path.ismount(root)):
                raise ValueError(_CHANGED)
            temp = Path(tempfile.mkdtemp(prefix='.instantmap-remove-', dir=root.parent))
            staged[root] = temp / 'item'
            root.rename(staged[root])
        for root, moved in staged.items():
            if snapshot_tree(moved)[0] != snapshots[root]:
                raise ValueError(_CHANGED)
        for moved in staged.values():
            shutil.rmtree(moved)
    finally:
        for root, moved in reversed(staged.items()):
            if os.path.lexists(moved) and not os.path.lexists(root):
                moved.rename(root)
            try:
                moved.parent.rmdir()
            except OSError:
                logging.exception('Could not remove temporary deletion folder %s', moved.parent)


def result_cache(root):
    """Read pre-rename exports in place. New exports always use .instantmap."""
    current = root / '.instantmap'
    legacy = root / '.rayomap'
    return legacy if not current.exists() and legacy.is_dir() else current


def _host_path(value):
    # Both the source box and the output chooser accept pasted drive paths.
    # Translate before resolving links and checking the configured roots.
    if os.name != 'nt' and isinstance(value, str) and len(value) > 1 and value[1] == ':':
        from .windows import pasted_path
        value = pasted_path(value)
    return Path(value).expanduser()


def safe_child(root,name):
    if (not isinstance(name,str) or not name.strip() or name.startswith('.') or
            name!=Path(name).name or len(name)>128 or len(os.fsencode(name))>255 or
            any(c in name for c in '\0\\/')):
        raise ValueError('Invalid output name')
    p=root/name
    if p.is_symlink() or p.resolve().parent!=root:raise ValueError('Unsafe output path')
    return p


def _owned_export(root):
    """Only remove files produced by the InstantMAP exporters, including legacy caches."""
    cache = result_cache(root).name
    dirs = {cache, cache+'/gs', 'images', 'planes', 'sparse', 'sparse/0', 'point_cloud'}
    def allowed(name):
        return name in dirs or bool(re.fullmatch(r'point_cloud/iteration_[0-9]+', name))

    stamp, files, size = snapshot_tree(root, allowed_dir=allowed)
    known = {'metrics.json', 'cameras.json', 'frames.json', 'planes/first.npz',
             'sparse/0/cameras.bin', 'sparse/0/images.bin', 'sparse/0/points3D.bin'}
    known.update(cache+'/'+f for f in ('trajectory.npz', 'map.npz', 'inputs.json', 'run.json',
                                      'quality.json', 'gs/onlinegs.json', 'gs/onlinegs.ply'))
    owned = {p for p in files if p.rsplit('/', 1)[-1] not in ('.DS_Store', 'Thumbs.db')}
    images = {p[7:] for p in owned if p.startswith('images/')}
    try:
        metrics = json.loads((root/'metrics.json').read_text(encoding='utf-8'))
        if not isinstance(metrics, dict) or metrics.get('mode') not in ('sfm', 'gs'):
            raise ValueError(_UNKNOWN)
        steps = metrics.get('steps')
        if steps is None and cache+'/gs/onlinegs.json' in files:
            steps = json.loads((root/cache/'gs/onlinegs.json').read_text(encoding='utf-8')).get('steps')
        if type(steps) is int:
            known.add(f"point_cloud/iteration_{steps}/point_cloud.ply")
        if images:
            # Never infer ownership from a folder named "images". Ordinary
            # directory inputs stay in place. Only video and phone exports
            # own numbered JPEGs, recorded in their manifests.
            inputs = root/cache/'inputs.json'
            spec = json.loads(inputs.read_text(encoding='utf-8')) if inputs.is_file() else {}
            if spec.get('directory') is not None:
                raise ValueError(_UNKNOWN)
            if 'frames.json' in files:
                frames = json.loads((root/'frames.json').read_text(encoding='utf-8'))['frames']
                expected = {row['name'] for row in frames}
            elif metrics.get('input_name') == 'Phone':
                if 'names' in spec:
                    excluded = set(spec.get('excluded', []))
                    expected = {s for i,s in enumerate(spec['names']) if i not in excluded}
                else:
                    # Original phone exports also retain the manually excluded JPEGs.
                    if metrics.get('received') != len(images):
                        raise ValueError(_UNKNOWN)
                    expected = {f'{i:08d}.jpg' for i in range(len(images))}
            else:
                raise ValueError(_UNKNOWN)
            if images != expected or any(not re.fullmatch(r'[0-9]{8}\.jpg', s) for s in images):
                raise ValueError(_UNKNOWN)
            known.update('images/'+s for s in images)
    except (ValueError, TypeError, KeyError, AttributeError):
        raise ValueError(_UNKNOWN) from None
    if owned - known:
        raise ValueError(_UNKNOWN)
    return stamp, len(files), size, len(images)


class Storage:
    def __init__(self,roots,output,save_roots=None,history=None):
        self.roots=[p.expanduser().resolve(strict=True) for p in roots]
        if any(not p.is_dir() for p in self.roots):raise ValueError('Each input root must be a directory')
        self.output=output.expanduser().resolve()
        self.output.mkdir(mode=0o700,parents=True,exist_ok=True)

        self.outputs=[self.output]
        for path in save_roots or ():
            folder=path.expanduser().resolve(strict=True)
            if not folder.is_dir() or not os.access(folder,os.W_OK|os.X_OK|os.R_OK):
                raise ValueError(f'Not a writable save location: {folder}')
            if folder not in self.outputs:self.outputs.append(folder)
        self.history=history
        self._delete_key=secrets.token_bytes(32)
        self._write_lock=Lock()

    def resolve(self, value):
        p=_host_path(value)
        if not p.is_absolute():p=self.roots[0]/p
        p=p.resolve(strict=True)
        if not any(p.is_relative_to(r) for r in self.roots):raise ValueError('Outside configured input roots')
        return p

    def browse(self, value):
        if not value:
            return dict(path='',parent=None,count=0,entries=[dict(name=str(r),path=str(r),kind='root') for r in self.roots])
        p=self.resolve(value)
        if not p.is_dir():raise ValueError('Choose a directory')
        entries=[];count=0
        for f in sorted(p.iterdir(),key=lambda x:x.name.casefold()):
            if f.name.startswith('.'):continue
            if f.is_symlink():
                try:self.resolve(f)
                except (ValueError,OSError,RuntimeError):continue
            if f.is_dir():kind='dir'
            elif f.suffix.lower() in MOVIES:kind='video'
            elif f.suffix.lower() in IMAGES:
                count+=1
                continue
            else:continue
            entries.append(dict(name=f.name,path=str(f),kind=kind))
        return dict(path=str(p),parent='' if p in self.roots else str(p.parent),
                    entries=entries,count=count)

    def source(self, value):
        if not value:raise ValueError('Choose an input folder or video')
        p=self.resolve(value)
        if p.is_dir():
            for f in p.iterdir():
                if f.suffix.lower() in IMAGES and f.is_symlink():self.resolve(f)
        elif p.suffix.lower() not in MOVIES:raise ValueError('Unsupported video format')
        return p

    @staticmethod
    def is_result(folder):
        return (folder/'metrics.json').is_file() and (result_cache(folder)/'trajectory.npz').is_file()

    def directory(self,value,*,write=False):
        # Omitted on legacy requests. Never fall back when a chosen path is invalid.
        if value is None:value=str(self.output)
        if not isinstance(value,str) or not value.strip():raise ValueError('Invalid save location')
        try:
            p=_host_path(value)
            if not p.is_absolute():p=self.output/p
            folder=p.resolve(strict=True)
        except (OSError,ValueError,RuntimeError):
            raise ValueError('Invalid save location') from None
        base=next((r for r in self.outputs if folder.is_relative_to(r)),None)
        if base is None or not folder.is_dir():raise ValueError('Invalid save location')
        current=folder
        while current!=base:
            if current.name.startswith('.'):raise ValueError('Invalid save location')
            if self.is_result(current):raise ValueError('Inside existing result')
            current=current.parent
        if write and not os.access(folder,os.W_OK|os.X_OK):
            raise ValueError('Read-only save location')
        return folder

    def target(self,directory,name):
        target=safe_child(self.directory(directory,write=True),name)
        if target.exists():raise ValueError('Choose a new output name')
        return target

    def browse_output(self,value):
        if not value:
            return dict(path='',parent=None,entries=[
                dict(name=str(r),path=str(r),kind='root') for r in self.outputs])
        folder=self.directory(value)
        # Skip image files before sorting or looking for reconstruction metadata.
        with os.scandir(folder) as children:
            entries=[dict(name=f.name,path=f.path,kind='dir') for f in children
                     if not f.name.startswith('.') and f.is_dir(follow_symlinks=False)
                     and not self.is_result(Path(f.path))]
        entries.sort(key=lambda e:e['name'].casefold())
        return dict(path=str(folder),parent='' if folder in self.outputs else str(folder.parent),
                    writable=os.access(folder,os.W_OK|os.X_OK),entries=entries)

    def mkdir_output(self,directory,name):
        folder=self.target(directory,name)
        folder.mkdir(mode=0o700)
        return self.browse_output(str(folder))

    def recent(self,limit=100):
        if not self.history:return []
        try:
            items=json.loads(self.history.read_text(encoding='utf-8'))
            if isinstance(items,list):return [s for s in items[:limit] if isinstance(s,str)]
        except (ValueError,OSError):
            pass
        return []

    def remember(self,root):
        # Index exact exports only. Never crawl the user's photo trees on startup.
        if not self.history or root.parent==self.output:return
        with self._write_lock:
            recent=self.recent(limit=None)
            if recent and recent[0]==str(root):return
            self._write_history([str(root)]+[s for s in recent if s!=str(root)])

    def _write_history(self,paths):
        tmp=None
        try:
            self.history.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=self.history.parent,
                                             delete=False) as stream:
                tmp=Path(stream.name)
                json.dump(paths,stream,ensure_ascii=False)
            tmp.replace(self.history)
        except OSError:
            logging.exception('Could not update export history %s',self.history)
        finally:
            if tmp is not None:tmp.unlink(missing_ok=True)

    def result(self,directory,name):
        root=safe_child(self.directory(directory),name)
        if (root.parent!=self.output and str(root) not in self.recent(limit=None)) or not self.is_result(root):
            raise ValueError('Unknown result')
        return root

    def _results(self,limit):
        paths=list(self.output.iterdir())
        for value in self.recent(limit):
            try:
                p=Path(value)
                paths.append(safe_child(self.directory(str(p.parent)),p.name))
            except (ValueError,OSError,RuntimeError):
                continue  # Removed path or no longer authorized by the server.
        for f in dict.fromkeys(paths):
            try:
                info=f.lstat()
                if (not f.name.startswith('.') and stat.S_ISDIR(info.st_mode)
                        and not _linked(info) and self.is_result(f)):
                    yield f, int(info.st_mtime)
            except OSError:
                continue

    def saved(self,limit=100):
        items=[]
        for f,modified in self._results(limit):
            try:
                items.append(dict(name=f.name,directory=str(f.parent),
                                  gs=(result_cache(f)/'gs/onlinegs.ply').is_file(),time=modified))
            except OSError:
                continue
        return sorted(items,key=lambda x:-x['time'])[:limit]

    def input_dependencies(self):
        """Original folders referenced by saved results, including older CLI exports."""
        paths=set()
        for root,_ in self._results(limit=None):
            try:
                inputs=result_cache(root)/'inputs.json'
                if inputs.is_file():
                    if _linked(inputs.parent.lstat()) or _linked(inputs.lstat()):continue
                    directory=json.loads(inputs.read_text(encoding='utf-8')).get('directory')
                    if isinstance(directory,str) and directory:
                        path=self.roots[0]/directory
                        paths.add(Path(os.path.abspath(path)))
                        if any(path.is_relative_to(base) for base in self.roots):
                            paths.add(path.resolve())
                elif not (root/'images').is_dir():
                    # Legacy CLI results only stored the input's basename.
                    metrics=root/'metrics.json'
                    if _linked(metrics.lstat()):continue
                    name=json.loads(metrics.read_text(encoding='utf-8')).get('input_name')
                    if name and Path(name).name==name and name not in ('.','..'):
                        for base in self.roots:
                            candidate=base if base.name==name else base/name
                            if candidate!=root:
                                paths.add(candidate)
            except (OSError, ValueError, TypeError, AttributeError, RuntimeError):
                continue
        return paths

    def check_dependencies(self,paths,*,protected=()):
        """Never detach configured roots, live previews, or another result's sources."""
        keep=set(self.roots+self.outputs)
        if self.history:keep.add(self.history)
        keep.update(Path(p).resolve() for p in protected if p is not None)
        keep.update(self.input_dependencies())
        if any(p.is_relative_to(root) for root in paths for p in keep):
            raise ValueError('Result is still in use')

    def _deletion_plan(self,directory,name,protected):
        root=self.result(directory,name)
        if (directory is not None and str(root.parent)!=directory) or ':' in name:
            raise ValueError(_UNSAFE)
        self.check_dependencies([root],protected=protected)
        stamp,files,size,images=_owned_export(root)
        token=hashlib.blake2b(os.fsencode(root)+stamp.encode(),key=self._delete_key).hexdigest()
        return root,stamp,dict(name=name,directory=str(root.parent),path=str(root),token=token,
                               bytes=size,files=files,images=images)

    def preview_delete(self,directory,name,*,protected=()):
        """Bind confirmation to the exact result, including all of its current contents."""
        return self._deletion_plan(directory,name,protected)[2]

    def delete_result(self,directory,name,token,*,protected=()):
        with self._write_lock:
            root,stamp,report=self._deletion_plan(directory,name,protected)
            if not isinstance(token,str) or not token.isascii() or not secrets.compare_digest(report.pop('token'),token):
                raise ValueError(_CHANGED)
            delete_trees({root:stamp})
            if self.history and root.parent!=self.output:
                self._write_history([s for s in self.recent(limit=None) if s!=str(root)])
            return dict(report,deleted=True)
