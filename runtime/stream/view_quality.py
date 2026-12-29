"""Per-camera phone scores and non-destructive capture filtering.

The preview uses tracker slots. An offline model and every subsequent pickup
use indices into the complete, append-only chain of archived JPEGs.
"""
import json
import logging
from math import isfinite
from time import monotonic
from typing import NamedTuple


class Report(NamedTuple):
    """One publication from the GPU thread to the WebSocket reader."""
    rows: tuple = ()
    pending: bool = False
    failed: bool = False


class TooFewViews(ValueError):
    """A selection the user can fix without restarting the capture."""
    def __init__(self, *, pickup=False):
        self.code = 'keep_three_each' if pickup else 'keep_three'
        super().__init__('Keep three base views and three additional photos' if pickup
                         else 'Keep at least three views')


def checked_ids(values, count):
    if (not isinstance(values, list) or len(values) > count or
            any(type(i) is not int or not 0 <= i < count for i in values) or
            len(values) != len(set(values))):
        raise ValueError('Invalid view IDs')
    return frozenset(values)


def exclusions(values, count, boundary=None):
    ids = checked_ids(values, count)
    if boundary is None:
        if count-len(ids) < 3:
            raise TooFewViews()
    else:
        old = sum(i < boundary for i in ids)
        if boundary-old < 3 or count-boundary-(len(ids)-old) < 3:
            raise TooFewViews(pickup=True)
    return ids


def filter_args(ids):
    return ['--exclude', json.dumps(sorted(ids), separators=(',', ':'))] if ids else []


def scores(rows, frames):
    """Never send unregistered, stale or non-finite values to the chart."""
    if not isinstance(rows, (list, tuple)):
        return []
    accepted = set(frames)
    result = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        frame, psnr, ssim = (row.get(k) for k in ('frame', 'psnr', 'ssim'))
        if (type(frame) is int and frame in accepted and
                all(type(v) in (int, float) and isfinite(v) for v in (psnr, ssim))):
            result.append(dict(frame=frame, psnr=psnr, ssim=ssim))
            accepted.remove(frame)
    return result


class Sampling:
    """A short subscription. The CUDA owner samples one bound view per tick."""
    def __init__(self):
        self.until = self.next = 0.
        self.values = {}
        self.failed = False
        self.newest = False

    def sample(self, trainer, slots=None):
        now = monotonic()
        if self.failed or now > self.until or now < self.next or trainer is None or not trainer.iter:
            return
        self.next = now + .1
        try:
            # During a pickup the same target slot is recycled for different
            # photographs. Read both the slot and its public ID on this thread.
            keys = trainer.sink.frame_ids
            if not keys:
                return
            frame = (lambda key: key) if slots is None else slots.__getitem__
            latest = keys[-1] if slots is None else next(reversed(slots))
            # Alternate recent views and the least recently sampled in-memory
            # camera, so a backlog of new poses cannot starve the early views.
            if frame(latest) not in self.values and not self.newest:
                key = latest
            else:
                key = min(keys, key=lambda i: self.values.get(frame(i), (0,))[0])
            self.newest = key == latest
            row = self.measure(trainer, key, int(frame(key)))
            if row:
                self.values[row['frame']] = (now, row)
        except Exception:
            self.failed = True
            logging.exception('Live scoring unavailable, continuing capture')

    @staticmethod
    def measure(trainer, key, frame):
        import torch
        from utils.image_utils import ImageMetrics
        with torch.no_grad():
            cam = trainer.sink.camera(key)
            image = trainer.render_for_error().render_byte_images([cam])[0]
            metrics = ImageMetrics(None)
            metrics.add([(image, cam.original_image)])
            report = metrics.per_view_scores()
            p = min(float(report['PSNR'][0]), 99.)
            s = float(report['SSIM'][0])
        if isfinite(p) and isfinite(s):
            return dict(frame=frame, psnr=round(p, 3), ssim=round(s, 5))


def can_edit(task, data, bound):
    if not task or task.stop.is_set() or not data.get('ready') or task.selection != data.get('variant'):
        return False
    variant = data['variant']
    if variant == 'offline':
        return bool(not bound and data.get('can_rerun') and task.offline and
                    len(task.offline.frame_ids) > 3 and
                    task.extra and task.offline.round == data.get('resume_round') and
                    not task.extra.rerun_options and not task.extra.pending and not task.extra.phone)
    if not bound or bound.finish.is_set() or data.get('state') != 'live':
        return False
    if variant == 'stream':
        return bound is task.phone and bound.incoming > 3 and bool(task.metrics.get('_source_ids'))
    if variant == 'pickup':
        return bool(task.extra and bound is task.extra.phone and
                    bound.archive.id == data.get('pickup_id') and data.get('resume_state') == 'capturing')
    return False


def request(task, msg, bound, *, remove=False, settings=None):
    """Run on the network loop. Never issue renderer calls from this thread."""
    if not task or task.stop.is_set():
        raise ValueError('No model')
    data = task.metrics
    variant = data.get('variant')
    number = data.get('resume_round', 0)
    if (type(msg.get('run_id')) is not int or msg['run_id'] != task.i or
            type(msg.get('round')) is not int or msg['round'] != number or
            not data.get('ready') or msg.get('variant') != variant or task.selection != variant or
            variant == 'pickup' and msg.get('pickup_id') != data.get('pickup_id')):
        raise ValueError('Capture or version changed')
    frames = data.get('frame_ids') or []
    editable = can_edit(task, data, bound)
    sampled = variant in ('stream', 'pickup')
    result = dict(run_id=task.i, round=number, variant=variant, can_exclude=editable,
                  pending=False, sampled=sampled)
    if sampled:
        phone = task.phone if variant == 'stream' else getattr(task.extra, 'phone', None)
        if variant == 'pickup':
            result['pickup_id'] = data['pickup_id']
            preview = task.extra.preview
            if not preview or preview.id != data['pickup_id']:
                raise ValueError('Pickup changed')
            history = preview.sampling
            prior = preview.excluded
        else:
            if phone is None:
                raise ValueError('No capture')
            history = phone.sampling
            prior = phone.excluded
        if editable:
            history.until = monotonic() + 5.
        sources = data.get('_source_ids') if variant == 'stream' else None
        if variant == 'pickup':
            mapping = {k:k for k in frames}
        else:
            sources = sources or []
            mapping = {k:sources[k] for k in frames if 0 <= k < len(sources) and type(sources[k]) is int}
        if editable:
            prior = bound.excluded
        result['scores'] = [history.values[k][1] for k in frames if k in history.values]
        result['excluded'] = [k for k in frames if mapping.get(k) in prior]
    else:
        model = task.offline if variant == 'offline' else task.extra.previous
        if not model or model.round != number - int(variant == 'previous'):
            raise ValueError('Model changed')
        report = model.quality
        result.update(scores=list(report.rows), pending=report.pending, failed=report.failed, excluded=[])
        prior = model.excluded
        mapping = {k:k for k in frames}
    if not remove:
        return result
    if not editable or not msg.get('frames'):
        raise ValueError('This model cannot be edited')
    keys = checked_ids(msg['frames'], 4096)
    if not keys.issubset(mapping):
        raise ValueError('Unknown camera')
    selected = {mapping[k] for k in keys}
    if len(selected) != len(keys) or selected.intersection(prior):
        raise ValueError('Camera already excluded')
    if sampled:
        boundary = bound.base if variant == 'pickup' else None
        count = (boundary or 0) + bound.incoming
        marked = exclusions(sorted(prior | selected), count, boundary)
        if boundary is not None and len(set(task.offline.frame_ids) - marked) < 3:
            raise TooFewViews(pickup=True)
        if bound.finish.is_set():
            raise ValueError('Capture ended')
        bound.excluded = marked
    else:
        marked = exclusions(sorted(prior | selected), model.info['offline_inputs'])
        if len(set(frames) - marked) < 3:
            raise TooFewViews()
        task.extra.request_rerun(settings, excluded=marked)
    result.update(deferred=sampled, excluded=[k for k in frames if mapping.get(k) in marked])
    return result
