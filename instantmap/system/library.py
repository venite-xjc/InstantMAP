"""Desktop history and short-lived confirmations for a single workbench."""
from dataclasses import dataclass
import json
from pathlib import Path
import platform
import secrets
from time import monotonic

from .capture_storage import CaptureStorage
from .storage import result_cache


@dataclass(frozen=True)
class Selection:
    kind: str
    name: str
    directory: str | None
    serial: int
    snapshot: str
    expires: float
    closes_preview: bool


class Library:
    def __init__(self, storage, state, relay=False):
        self.storage = storage
        self.state = state.resolve()
        self.captures = CaptureStorage(self.state)
        self.pending = {}
        self.relay = relay

    def locations(self):
        from ..zipdepth.assets import ZIP
        from ..instantpgsr.trainer import _lib
        system = 'WSL' if 'microsoft' in platform.release().lower() else platform.system()
        return dict(state=str(self.state), output=str(self.storage.output),
                    captures=str(self.state/'captures'), supplements=str(self.state/'supplements'),
                    models=str(self.state/'offline_runs'), service=str(self.state/'service'),
                    zipdepth=str(ZIP), pgsr=str(_lib()), system=system, relay=self.relay)

    @staticmethod
    def active(task):
        if task is None:
            return set()
        phone = getattr(task, 'phone', None)
        extra = getattr(task, 'extra', None)
        active = {getattr(getattr(p, 'archive', None), 'id', None)
                  for p in (phone, getattr(extra, 'phone', None))}
        active.update((getattr(phone, 'replay_capture', None), task.metrics.get('pickup_id'),
                       task.metrics.get('capture_id'), getattr(getattr(task, 'offline', None), 'output', None)))
        return active - {None}

    def dependencies(self, active, current, *, include_saved=True):
        protected = set(active)
        if include_saved:
            protected.update(self.storage.roots + self.storage.outputs)
            protected.update(self.storage.input_dependencies())
        if current:
            # A temporary preview may refer to a phone directory, too.
            protected.add(current)
            manifest = result_cache(current)/'inputs.json'
            if manifest.is_file() and not manifest.is_symlink():
                source = json.loads(manifest.read_text()).get('directory')
                if source:
                    protected.add(Path(source).resolve())
        return protected

    def history(self, kind, active, current):
        if kind == 'capture':
            return self.captures.saved(protected=self.dependencies(active, current))
        if kind == 'result':
            return self.storage.saved(limit=None)
        raise ValueError('Unknown history group')

    def preview(self, kind, name, directory, active, current):
        if kind == 'capture':
            return self.captures.preview(name, protected=self.dependencies(active, current))
        if kind != 'result' or not isinstance(directory, str):
            raise ValueError('Unknown result')
        root = self.storage.result(directory, name)
        if root == self.state or any(root.is_relative_to(self.state/key)
                                     for key in ('captures','supplements','offline_runs','service')):
            raise ValueError('Unsafe result path')
        protected = self.dependencies((), current if current != root else None, include_saved=False)
        protected.add(self.state)
        report = self.storage.preview_delete(directory, name, protected=protected)
        report['closes_preview'] = current == root
        return report

    def issue(self, report, kind, serial):
        now = monotonic()
        self.pending = {key: value for key, value in self.pending.items() if value.expires > now}
        if len(self.pending) >= 16:
            self.pending.pop(next(iter(self.pending)))
        ticket = secrets.token_urlsafe(24)
        self.pending[ticket] = Selection(kind, report['name'], report.get('directory'), serial,
                                         report.pop('token'), now + 300, report.get('closes_preview', False))
        return dict(report, kind=kind, ticket=ticket)

    def consume(self, ticket, serial):
        # Only the opaque ticket comes from the browser. Never accept a new target.
        item = self.pending.pop(ticket, None) if isinstance(ticket, str) else None
        if not item or item.serial != serial or item.expires <= monotonic():
            raise ValueError('Delete confirmation expired')
        return item

    def remove(self, item, active, current):
        if item.kind == 'capture':
            return self.captures.delete(item.name, item.snapshot, protected=self.dependencies(active, current))
        protected = self.dependencies((), None if item.closes_preview else current, include_saved=False)
        protected.add(self.state)
        return self.storage.delete_result(item.directory, item.name, item.snapshot, protected=protected)
