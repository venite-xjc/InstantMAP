"""Turn registered-view evidence into bounded, actionable recapture suggestions.

The input photo number, tracker slot and displayed camera can differ. References
always belong to the currently visible model. No image is removed from disk.
"""
from bisect import bisect_left
from math import isfinite, log10
from statistics import median


def _runs(numbers):
    first = last = None
    for n in sorted(numbers):
        if last is None or n != last + 1:
            if first is not None:
                yield first, last
            first = n
        last = n
    if first is not None:
        yield first, last


def _nearest(keys, n):
    """Prefer the last good view before a gap when distances tie."""
    pos = bisect_left(keys, n)
    return min(keys[max(0, pos-1):pos+1], key=lambda k: abs(n-k), default=None)


def _patch(target):
    box = target.get('box', [])
    if (len(box) != 4 or not all(isfinite(v) for v in box) or
            not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)):
        return {}
    x, y = box[0]+box[2]-1, box[1]+box[3]-1
    if max(abs(x), abs(y)) < .3:
        direction = 'center'
    elif abs(x) > abs(y):
        direction = 'right' if x > 0 else 'left'
    else:
        direction = 'down' if y > 0 else 'up'
    return dict(box=box, direction=direction)


def _appearance(quality, registered):
    # Training-view scores locate defects, but cannot invalidate a pose.
    rows = {r['frame']: r for r in quality.get('per_view', [])
            if r['frame'] in registered and isfinite(r['psnr']) and isfinite(r['ssim'])}
    if not rows:
        return {}
    def cutoff(key, margin):
        vals = [r[key] for r in rows.values()]
        m = median(vals)
        return m - max(margin, 3.5 * median(abs(v-m) for v in vals))

    low_db, low_ssim = cutoff('psnr', 2.5), cutoff('ssim', .06)
    marked = {}
    for frame, row in rows.items():
        db, sim = row['psnr'], row['ssim']
        # Require both relative drops for a marginal view. Absolute floors
        # also catch uniformly poor sequences, even when MAD is near zero.
        if (db < 20 or sim < .55 or (db < 22 and sim < .70) or
                (len(rows) >= 6 and db < low_db and sim < low_ssim)):
            marked[frame] = dict(reason='photo', psnr=db, ssim=sim)
    for t in quality.get('targets', []):
        frame, db = t['frame'], t['psnr']
        if frame not in rows or not isfinite(db):
            continue
        row = rows[frame]
        area = _patch(t)
        if not area or (frame not in marked and not (db < 18 or
                (db < 23 and db < row['psnr']-4))):
            continue
        reason = t.get('issue', 'photo')
        marked[frame] = dict(reason=reason, psnr=row['psnr'], ssim=row['ssim'],
                             patch_psnr=db, **area)
    return marked


def _select(mapping, rejected, weak, *, recent=False, last_good=None):
    # For a missing interval, never direct the user to the nonexistent camera.
    # Once a usable view is found, the user can match its thumbnail on the phone.
    clean = sorted(mapping.keys() - weak.keys()) or sorted(mapping)
    candidates = []
    for start, end in _runs(rejected):
        anchor = _nearest(clean, (start+end)/2)
        if recent and last_good in mapping and last_good < start:
            anchor = last_good
        candidates.append(dict(first=start, last=end, frame=mapping.get(anchor), reason='gap'))
    candidates.sort(key=lambda x: (x['last']-x['first'], x['last']), reverse=True)
    groups = []
    for start, end in _runs(weak):
        # Choose the view with a marked region when available.
        key = min(range(start, end+1), key=lambda f: (
            'box' not in weak[f], weak[f].get('psnr', 100), abs(f-(start+end)/2)))
        groups.append(dict(first=start, last=end, frame=mapping[key], **weak[key]))
    groups.sort(key=lambda x: ('box' not in x, x.get('psnr', 100), x['first']-x['last']))
    if recent:
        candidates.extend(groups)
        candidates.sort(key=lambda x: x['last'], reverse=True)
    else:
        # Reserve space for both missed cameras and localized surface defects.
        candidates = candidates[:2] + groups[:3] + candidates[2:] + groups[3:]
    used, result = set(), []
    for item in candidates:
        if item['frame'] in used:
            continue
        used.add(item['frame'])
        result.append(item)
        if len(result) == 5:
            break
    return result


def _geometry(review, mapping):
    weak = {}
    for row in review.get('weak_views', []):
        if row['frame'] in mapping:
            weak[row['frame']] = {k: row[k] for k in ('reason','points','grid','median_px','reproj_px','inliers') if k in row}
    return weak


def covered_intervals(frames, centers, directions):
    """Estimate gaps crossed on a later pass without inventing missing poses.

    Require a later camera inside the middle half of the segment, close to
    its axis, with a similar viewing direction. End gaps stay unresolved.
    """
    if centers is None or directions is None or len(frames)<3:
        return set()
    import numpy as np
    order = np.argsort(frames)
    keys = np.asarray(frames)[order]
    pos = np.asarray(centers)[order]
    look = np.asarray(directions)[order]
    closed = set()
    for i in np.flatnonzero(np.diff(keys)>1):
        axis = pos[i+1]-pos[i]
        length2 = axis @ axis
        if length2 < 1.e-12 or look[i] @ look[i+1] < .94:
            continue
        offset = pos[i+2:]-pos[i]
        t = (offset @ axis)/length2
        middle = (t>=.25) & (t<=.75)
        if not middle.any():
            continue
        error = offset[middle]-t[middle,None]*axis
        aligned = look[i+2:][middle] @ look[i:i+2].T
        if ((np.sum(error**2,axis=1) <= length2/16) & (aligned.min(axis=1)>.96)).any():
            closed.update(range(int(keys[i])+1,int(keys[i+1])))
    return closed


def offline(run, quality, frames, covered=()):
    mapping = {int(f): int(f) for f in frames}
    review = run.get('sfm_review') or {}
    rejected = set(review.get('rejected_ids', run.get('excluded_frame_ids', []))) - mapping.keys()
    if run.get('received', 0) > len(mapping):
        rejected.update(set(range(run['received'])) - mapping.keys())
    rejected.difference_update(run.get('manually_excluded', ()))
    weak = _geometry(review, mapping)
    for f, item in _appearance(quality, mapping).items():
        g = weak.get(f, {})
        weak[f] = {**item, **g}
    gaps = rejected.difference(covered)
    return dict(state='weak' if weak or gaps else 'ok', rejected=len(rejected),
                covered=len(rejected)-len(gaps), weak=len(weak), pending=0,
                items=_select(mapping, gaps, weak))


def tracking(review, frames, preview_errors=None):
    slots = review.get('source_ids')
    mapping = {int(slots[f] if slots is not None else f): int(f) for f in frames
               if slots is None or (0 <= f < len(slots) and slots[f] is not None)}
    rejected = set(review.get('rejected_ids', ())) - mapping.keys()
    weak = _geometry(review, mapping)
    flags = review.get('weak_count',len(weak))
    # The trainer already samples the RGB error of three cameras at a time.
    # Reuse those CPU scalars. Never request another render or block on CUDA.
    if preview_errors and len(preview_errors)>=6:
        rms = {source:preview_errors[slot] for source,slot in mapping.items()
               if slot in preview_errors and isfinite(preview_errors[slot])}
        if len(rms)>=6:
            # Avoid warning about the entire map during early, coarse training.
            floor=max(32., 1.7*median(rms.values()))
            for source,error in rms.items():
                if error > floor:
                    if source not in weak:
                        weak[source]=dict(reason='photo')
                        flags+=1
                    weak[source]['psnr']=round(20*log10(255./error),2)
                    weak[source]['sampled']=True
    last, seen = review.get('last_good'), review.get('last_seen')
    state = review['state']
    if weak and state=='ok':
        state='weak'
    items = _select(mapping, rejected, weak, recent=True, last_good=last)
    hint = None
    if state in ('lost','failed') or (state == 'weak' and last is None):
        f = seen if seen is not None else 0
        ref = mapping.get(last)
        hint = state if state != 'weak' else 'baseline'
        items = [dict(frame=ref, first=f, last=f, reason=hint)] + [
            i for i in items if i['frame'] != ref]
    elif state == 'weak' and seen is not None:
        hint = next((weak[f]['reason'] for f in range(seen,seen-3,-1) if f in weak), None)
    return dict(state=state, rejected=len(rejected), weak=flags,
                pending=review.get('pending',0), items=items[:5], hint=hint)


def failure(reference=None):
    return dict(state='failed', weak=0, rejected=0, pending=0,
                items=[dict(frame=reference, first=None, last=None, reason='failed')])


def publish(info):
    """Strip internal per-camera records before the WebSocket status broadcast."""
    stream = info.pop('tracking_review', None)
    preview_errors = info.pop('preview_errors', None)
    pickup = info.pop('pickup_review', None)
    offline_info = info.pop('offline_guidance', None)
    if info.get('offline_memory_error') or info.get('resume_memory_error'):
        info.pop('guidance', None)
        return
    variant = info.get('variant')
    frames = info.get('frame_ids') or []
    if info.get('resume_sfm_failed') or info.get('offline_sfm_failed'):
        guide = failure(frames[-1] if frames else None)
    elif pickup and (variant == 'pickup' or info.get('resume_state') == 'capturing'):
        guide = tracking(pickup, frames)
    elif variant in ('previous','offline'):
        guide = offline_info
    elif stream:
        guide = tracking(stream, frames, preview_errors)
    else:
        guide = None
    if guide is not None:
        info['guidance'] = guide
