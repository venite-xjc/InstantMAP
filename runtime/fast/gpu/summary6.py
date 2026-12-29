"""Aggregate per-scene v6 timings and held-out view scores.

python fast/gpu/summary6.py va vb vc --prefix v6
The ALL row averages runs with equal weight. Durations are seconds, including
the directly observed v6.total. Stages may overlap. Input and registration
counts are means per run, with separate sums across repeated trials.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median, pstdev

ROOT = Path(__file__).resolve().parents[2]
SCENES = 'bicycle bonsai counter flowers garden kitchen room stump treehill'.split()
METRICS = 'input registered points pairs edges min_obs track_len reproj validated_reproj'.split()
POSE = 'rot50 rot95 rot_max center50 center95 center_max center_rmse'.split()
GS = 'total sfm prep train overlap gaussians iterations psnr ssim test_views eval_seconds peak_gb'.split()


def read(path, scene, tag, trial):
    log = json.loads(path.read_text())
    v6 = log['v6']
    ref = log.get('reference') or {}
    row = dict(scene=scene, tag=tag, trial=trial)
    row.update((k, log.get(k)) for k in METRICS)
    row.update((k, v6.get(k)) for k in GS)
    row.update((k, ref.get(k)) for k in POSE)
    row.update(('stage_' + k, v) for k, v in log.get('times', {}).items())
    for k, v in v6.items():
        if k not in row and type(v) in (int, float):
            row[k] = v
    for k in ('input', 'registered', 'total'):
        if row[k] is None:
            raise ValueError(f'Missing {k} in {path}')
    for k, v in row.items():
        if k not in ('scene', 'tag') and v is not None and not math.isfinite(v):
            raise ValueError(f'Nonfinite {k} in {path}')
    return row


def aggregate(scene, rows, keys):
    times = sorted(r['total'] for r in rows)
    n = len(rows)
    out = dict(scene=scene, runs=n, sub2=sum(t < 2 for t in times),
               fastest=times[0], median=median(times), slowest=times[-1],
               p95=times[math.ceil(.95*n)-1], std=round(pstdev(times), 7),
               input_sum=sum(r['input'] for r in rows),
               registered_sum=sum(r['registered'] for r in rows),
               fully_registered=sum(r['input'] == r['registered'] for r in rows),
               scored=sum(r['psnr'] is not None and r['ssim'] is not None for r in rows),
               compared=sum(r['rot95'] is not None and r['center95'] is not None for r in rows))
    for key in keys:
        vals = [r[key] for r in rows if r.get(key) is not None]
        out[key] = round(mean(vals), 7) if vals else None
        if key in ('psnr', 'ssim'):
            out[key + '_std'] = round(pstdev(vals), 7) if vals else None
        if key in ('center_max', 'rot_max', 'peak_gb'):
            out['worst_' + key] = max(vals, default=None)
    return out


def write(path, rows):
    with path.open('w', newline='') as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tags', nargs='+')
    parser.add_argument('--prefix', default='v6')
    parser.add_argument('--scenes', nargs='+', default=SCENES)
    args = parser.parse_args()
    for names in (args.tags, args.scenes, [args.prefix]):
        if len(set(names)) != len(names) or any(
            s in ('', '.', '..') or Path(s).name != s for s in names
        ):
            parser.error('Use unique plain names')
    data = []
    for i, tag in enumerate(args.tags, 1):
        for scene in args.scenes:
            path = ROOT/'runs'/scene/tag/'timing.json'
            if not path.is_file():
                parser.error(f'Missing {path}. Use --scenes to select a subset.')
            data.append(read(path, scene, tag, i))
    keys = list(dict.fromkeys(k for r in data for k in r if k not in ('scene', 'tag', 'trial')))
    summary = [aggregate(s, [r for r in data if r['scene'] == s], keys) for s in args.scenes]
    summary.append(aggregate('ALL', data, keys))
    report = ROOT/'report'
    report.mkdir(exist_ok=True)
    write(report/f'{args.prefix}_runs.csv', data)
    write(report/f'{args.prefix}_summary.csv', summary)
    columns = 'scene runs sub2 total median slowest fully_registered scored psnr ssim rot95 center95'.split()
    print(*columns)
    for row in summary:
        print(*(row[k] if row[k] is not None else '-' for k in columns))
    for tag in args.tags:
        block = [r for r in data if r['tag'] == tag]
        print(tag, 'mean seconds', round(mean(r['total'] for r in block), 6),
              'registered/input', sum(r['registered'] for r in block), '/', sum(r['input'] for r in block))


if __name__ == '__main__':
    main()
