"""Rebuild the nine-scene table and optionally plot packed v10 viewer exports."""
import argparse
import csv
from math import radians, tan
from pathlib import Path
from statistics import mean
import json

from summarize_benchmark import DOCS, SCENES, load


def summarize():
    groups, _ = load(DOCS / 'mip360-raw.tar.gz')
    stats = {}
    for scene in SCENES:
        rows = groups['joint', scene, 'instantmap', 'ssd']
        avg = {k: mean(r[k] for r in rows) for k in ('sfm', 'gs', 'total', 'psnr', 'ssim')}
        stats[scene] = dict(inputs=rows[0]['inputs'], held=rows[0]['held'],
                            sfm_s=avg['sfm'], prep_s=avg['total'] - avg['sfm'] - avg['gs'],
                            gs_s=avg['gs'], total_s=avg['total'], psnr_db=avg['psnr'], ssim=avg['ssim'])
    summary = {k: (sum if k in ('inputs', 'held') else mean)(r[k] for r in stats.values())
               for k in stats[SCENES[0]]}
    with (DOCS / 'nvs-scenes.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['scene', *summary])
        for scene, row in stats.items():
            writer.writerow([scene, *row.values()])
    for s, row in [*stats.items(), ('All', summary)]:
        values = [f'{v:.3f}' if isinstance(v, float) else str(v) for v in row.values()]
        print('|', ' | '.join([s.title(), *values]), '|')
    return stats


def plot(folder, stats, font):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    # A packed viewer vertex is 3 x int16 XYZ, followed by 4 x uint8 RGBA.
    dtype = np.dtype([('xyz', '<i2', 3), ('rgba', 'u1', 4)])
    w, h, strip = 720, 502, 91
    canvas = Image.new('RGB', (3*w, 2*h + strip), '#08171f')
    ink = ImageDraw.Draw(canvas)
    title = ImageFont.truetype(font, 46)
    caption = ImageFont.truetype(font, 32)
    for col, scene in enumerate(('garden', 'bonsai', 'kitchen')):
        src = folder / scene
        view = json.loads((src / 'view.json').read_text())
        cams = np.asarray(view['cameras'])
        assert len(cams) == stats[scene]['inputs']
        eye = np.asarray(view['eye'])
        forward = view['target'] - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, view['up'])
        right /= np.linalg.norm(right)
        axes = np.stack([right, np.cross(forward, right), forward]).T
        focal = h / (2 * tan(radians(view['fov'] / 2)))

        def project(points):
            p = (points - eye) @ axes
            return p[:, :2] * focal / p[:, 2:] + [w/2, h/2], p[:, 2]

        x = col * w
        ink.text((x + 36, 48), scene.title(), '#f5fbff', title, anchor='lm')
        ink.text((x + w - 36, 48), f'{len(cams)} cameras', '#8acac8', caption, anchor='rm')
        for row, kind in enumerate(('sfm', 'gs')):
            cloud = np.fromfile(src / (kind + '.bin'), dtype)
            assert len(cloud) == view[kind]
            uv, z = project(cloud['xyz'] * view['scale'])
            # Draw the nearest sample at each pixel. Darken the sparse points
            # slightly so that nearby camera markers stay legible.
            i = np.argsort(-z)
            i = i[(z[i] > 0) & (uv[i] >= 0).all(1) & (uv[i] < [w-4, h-4]).all(1)]
            u, v = uv[i].astype(int).T
            rgb = cloud['rgba'][i, :3].astype(float)
            rgb = np.clip(rgb * (0.93 if row == 0 else 1.12) + 7, 0, 255)
            panel = np.full((h, w, 3), [7, 18, 26], dtype='u1')
            for a in range(3):
                for b in range(3):
                    panel[v+a, u+b] = rgb
            picture = Image.fromarray(panel)
            if row == 0:
                draw = ImageDraw.Draw(picture, 'RGBA')
                uv, depth = project(cams[:, :3])
                colors = np.array([[76, 255, 208], [105, 191, 255], [224, 155, 255]])
                # Keep gaps where the capture jumps between distant positions.
                gap = np.linalg.norm(np.diff(cams[:, :3], axis=0), axis=1)
                cutoff = 3 * np.median(gap)
                selected = []
                for j, (a, b) in enumerate(uv):
                    t = 2 * j / len(cams)
                    c = tuple(int(np.interp(t, [0, 1, 2], channel)) for channel in colors.T)
                    if j and gap[j-1] <= cutoff:
                        draw.line([tuple(uv[j-1]), (a, b)], c + (175,), 3)
                    draw.ellipse((a-3, b-3, a+3, b+3), c)
                    if j % (len(cams) // 15) or any(np.linalg.norm(uv[j] - p) < 65 for p in selected):
                        continue
                    selected.append(uv[j])
                    center, f, up = cams[j].reshape(3, 3)
                    size = depth[j] * 33 / focal
                    r = np.cross(f, up)
                    corners = [center + size * (f + 0.55*s*r + 0.36*q*up)
                               for s, q in ((-1,-1), (1,-1), (1,1), (-1,1))]
                    frame = [tuple(p) for p in project(np.array(corners))[0]]
                    draw.polygon(frame, c + (60,), c, 2)
                    for corner in frame:
                        draw.line([(a,b), corner], c + (185,), 2)
            canvas.paste(picture, (x, strip + row*h))
    for col in (1, 2):
        ink.line((col*w, 0, col*w, canvas.height), '#254451', 2)
    ink.line((0, strip+h, canvas.width, strip+h), '#254451', 2)
    canvas.save(DOCS / 'assets/showcase.jpg', quality=92, subsampling=0, optimize=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, help='v10 viewer directory with per-scene view.json, sfm.bin, gs.bin')
    parser.add_argument('--font', default='DejaVuSans-Bold.ttf')
    args = parser.parse_args()
    table = summarize()
    if args.assets:
        plot(args.assets, table, args.font)
