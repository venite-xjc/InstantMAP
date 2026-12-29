"""Inventory and remove complete phone scenes, never browser-supplied paths.

All versions of a scene share the original JPEGs. A pickup belongs to its
parent even if reconstruction failed before the new lineage was published.
"""
from collections import defaultdict
from dataclasses import dataclass, field
from hashlib import blake2b
import json
import os
from pathlib import Path
import re
import secrets
import stat
from threading import Lock

from .storage import delete_trees, snapshot_tree


_ID = re.compile(r'[0-9]{8}T[0-9]{6}Z-[0-9a-f]{10}')
_VERSION = re.compile(r'(?:v10|resume)-[A-Za-z0-9_-]+')
_SYSTEM = {'.DS_Store', 'Thumbs.db'}
_FILES = set("""
    capture.json failure.json input.jsonl progress.jsonl corrections.jsonl background.jsonl
    gs_timing.json inputs.csv frames.csv events.csv trajectory.npz tracking.npz prefix.json
    corrections.json background.json prepare.log parent.json live_poses.json preview.json
""".split())
_MODEL = set("""
    worker.log standby.log model/trajectory.npz model/map.npz model/run.json model/rejected.json
    model/quality.json model/quality.done model/quality_final.json model/training_quality.npz
    model/wall_time.json model/published.json model/lineage.json model/planes/first.npz
    model/gs/onlinegs.ply model/gs/onlinegs.json model/sparse/0/cameras.bin
    model/sparse/0/images.bin model/sparse/0/points3D.bin
""".split())
_INVALID = (OSError, ValueError, TypeError, KeyError, RuntimeError)
_CHANGED = 'Capture changed. Review again.'


def _check(path, directory=True):
    info = path.lstat()
    check = stat.S_ISDIR if directory else stat.S_ISREG
    if (not check(info.st_mode) or
            getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError('Unsafe capture path')
    return info


def _json(path, *, optional=False):
    try:
        info = _check(path, False)
    except FileNotFoundError:
        if optional:
            return None
        raise
    if not 0 < info.st_size <= 262144:
        raise ValueError('Unexpected capture metadata size')
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_BINARY', 0)
    with os.fdopen(os.open(path, flags), 'rb') as stream:
        if not os.path.samestat(info, os.fstat(stream.fileno())):
            raise ValueError(_CHANGED)
        data = json.loads(stream.read(262145))
    if not isinstance(data, dict):
        raise ValueError('Invalid capture metadata')
    return data


def _ids(folder):
    try:
        _check(folder)
    except FileNotFoundError:
        return set()
    return {name for name in os.listdir(folder) if _ID.fullmatch(name)}


def _restored(state):
    try:
        _check(state/'service')
        pointer = _json(state/'service'/'last_offline.json', optional=True)
    except FileNotFoundError:
        return None
    if pointer is None:
        return None
    value = pointer.get('model')
    parts = value.replace('\\', '/').split('/') if isinstance(value, str) else []
    if (len(parts) != 4 or parts[0] != 'offline_runs' or parts[3] != 'model'
            or not _ID.fullmatch(parts[1]) or not _VERSION.fullmatch(parts[2])):
        raise ValueError('Invalid phone restore pointer')
    return parts[1]


def _version_dir(value):
    version, _, leaf = value.partition('/')
    return bool(_VERSION.fullmatch(version)) and leaf in (
        '', 'model', 'model/gs', 'model/planes', 'model/sparse', 'model/sparse/0')


@dataclass
class _Scene:
    name: str
    orphan: str = ''
    blocked: str = ''
    photos: dict = field(default_factory=dict)
    runs: Path | None = None
    versions: int = 0
    gs: bool = False
    time: int = 0

    def add_capture(self, path):
        self.photos[path] = 0
        try:
            self.time = max(self.time, int(_check(path).st_mtime))
            data = _json(path/'capture.json')
            if data.get('format') != 'instantnvs-phone-v1' or data.get('capture_id') != path.name:
                raise ValueError('Unknown archive')
            if data.get('state') == 'recording':
                failure = _json(path/'failure.json', optional=True)
                if failure is None:
                    self.blocked = self.blocked or 'incomplete'
                    return
                if failure.get('capture_id') != path.name:
                    raise ValueError('Invalid interrupted recording')
                data = failure
            elif data.get('state') not in ('saved', 'error'):
                raise ValueError('Invalid recording state')
            count = data.get('saved_images', data.get('received'))
            if type(count) is not int or count < 0:
                raise ValueError('Invalid image count')
            self.photos[path] = count
        except _INVALID:
            self.blocked = 'unsafe'

    def add_runs(self, path, owners):
        self.runs = path
        try:
            self.time = max(self.time, int(_check(path).st_mtime))
            versions = list(path.iterdir())
        except _INVALID:
            self.blocked = 'unsafe'
            return
        for version in versions:
            try:
                if version.name in _SYSTEM:
                    continue
                if not _VERSION.fullmatch(version.name):
                    self.blocked = 'unsafe'
                    continue
                _check(version)
                model = version/'model'
                if not os.path.lexists(model):
                    continue
                _check(model)
                self.versions += 1
                lineage = _json(model/'lineage.json', optional=True)
                if lineage is not None:
                    chain = lineage['captures']
                    if (not isinstance(chain, list) or not chain or chain[0] != self.name
                            or not all(isinstance(cid, str) and _ID.fullmatch(cid) for cid in chain)
                            or len(set(chain)) != len(chain)):
                        raise ValueError('Invalid capture lineage')
                    for pickup in chain[1:]:
                        owners[pickup].add(self.name)
                if os.path.lexists(model/'gs'):
                    _check(model/'gs')
                    self.gs |= (model/'gs'/'onlinegs.ply').is_file()
            except _INVALID:
                # Keep reading other versions, which may own more pickups.
                self.blocked = 'unsafe'

    def paths(self):
        return list(self.photos) + ([self.runs] if self.runs else [])

    def summary(self):
        return dict(kind='capture', name=self.name, directory=str(self.paths()[0].parent),
                    images=sum(self.photos.values()), versions=self.versions, gs=self.gs,
                    supplements=sum(p.parent.name == 'supplements' for p in self.photos),
                    time=self.time, blocked=self.blocked, orphan=self.orphan)


class CaptureStorage:
    """Call under the jobs write guard. Listing never traverses image folders."""
    def __init__(self, state):
        self.state = Path(state).resolve()
        self._lock = Lock()
        self._key = secrets.token_bytes(32)

    def _inventory(self, protected):
        root = self.state
        try:
            bases = _ids(root/'captures')
            runs = _ids(root/'offline_runs')
            extras = _ids(root/'supplements')
        except _INVALID as exc:
            raise ValueError('Capture deletion blocked: unsafe') from exc
        owners = defaultdict(set)
        scenes = {}
        for cid in sorted(bases | runs):
            item = scenes[cid] = _Scene(cid)
            if cid in bases:
                item.add_capture(root/'captures'/cid)
            else:
                item.orphan, item.blocked = 'model', 'unsafe'
            if cid in runs:
                item.add_runs(root/'offline_runs'/cid, owners)
        for cid in sorted(extras):
            path = root/'supplements'/cid
            unsafe = False
            try:
                _check(path)
                parent = _json(path/'parent.json', optional=True)
                if parent is not None:
                    owner = parent['capture']
                    if not _ID.fullmatch(owner):
                        raise ValueError('Invalid parent')
                    owners[cid].add(owner)
            except _INVALID:
                unsafe = True
            links = owners[cid]
            if len(links) > 1 or cid in scenes:
                for name in links | {cid}:
                    if name in scenes:
                        scenes[name].blocked = 'dependency'
                continue
            owner = next(iter(links), None)
            item = scenes.get(owner)
            if item is None:
                item = scenes[cid] = _Scene(cid, orphan='supplement')
            item.add_capture(path)
            if unsafe:
                item.blocked = 'unsafe'
        try:
            active = {_restored(root)}
        except _INVALID:
            # A damaged pointer cannot prove which scene is safe to delete.
            for item in scenes.values():
                item.blocked = 'unsafe'
            return scenes
        inputs = set()
        for value in protected:
            if isinstance(value, str) and _ID.fullmatch(value):
                active.add(value)
            elif value and Path(value).is_absolute():
                inputs.add(Path(value).resolve())
        for item in scenes.values():
            if any(p.name in active for p in item.paths()):
                item.blocked = 'current'
            elif any(dep.is_relative_to(p) for p in item.paths() for dep in inputs):
                item.blocked = 'dependency'
        return scenes

    def saved(self, *, protected=()):
        with self._lock:
            rows = [item.summary() for item in self._inventory(protected).values()]
        return sorted(rows, key=lambda row: (row['time'], row['name']), reverse=True)

    def _plan(self, name, protected):
        if not isinstance(name, str) or not _ID.fullmatch(name):
            raise ValueError('Unknown capture')
        item = self._inventory(protected).get(name)
        if item is None:
            raise ValueError('Unknown capture')
        if item.blocked:
            raise ValueError('Capture deletion blocked: ' + item.blocked)
        snapshots = {}
        count = size = 0
        try:
            for path in item.paths():
                runs = path == item.runs
                allowed = _version_dir if runs else lambda value: value == 'images'
                stamp, files, length = snapshot_tree(path, allowed_dir=allowed)
                count += len(files)
                files = {f for f in files if f.rsplit('/', 1)[-1] not in _SYSTEM}
                if runs:
                    for filename in files:
                        version, _, leaf = filename.partition('/')
                        if not _VERSION.fullmatch(version) or leaf not in _MODEL:
                            raise ValueError('Unrecognized model file')
                else:
                    images = files - _FILES
                    if ('capture.json' not in files or len(images) != item.photos[path] or
                            any(f'images/{i:08d}.jpg' not in images for i in range(len(images)))):
                        raise ValueError('Unexpected capture files')
                snapshots[path] = stamp
                size += length
        except _INVALID as exc:
            raise ValueError('Capture deletion blocked: unsafe') from exc
        signature = json.dumps([(str(p), s) for p, s in snapshots.items()]).encode()
        return dict(item.summary(), paths=list(map(str, snapshots)), files=count,
                    bytes=size, token=blake2b(signature, key=self._key).hexdigest()), snapshots

    def preview(self, name, *, protected=()):
        with self._lock:
            return self._plan(name, protected)[0]

    def delete(self, name, token, *, protected=()):
        with self._lock:
            plan, snapshots = self._plan(name, protected)
            if not isinstance(token, str) or not token.isascii() or not secrets.compare_digest(plan.pop('token'), token):
                raise ValueError(_CHANGED)
            try:
                delete_trees(snapshots)
            except ValueError as exc:
                raise ValueError(_CHANGED) from exc
            return dict(plan, deleted=True)
