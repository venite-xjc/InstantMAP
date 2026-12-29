"""Regenerate both README figures from scene records, using the standard library."""
import csv
from collections import defaultdict
from math import log10
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape

DOCS = Path(__file__).resolve().parents[1] / 'docs'
SETS = ('Mip-NeRF 360','DTU','ETH3D','KITTI','7-Scenes')
# Keep each method's color consistent across both plots.
COLORS = {'InstantMAP':'#DF3746', 'VGGT-μ':'#C6AFB9', 'VGGT-Ω':'#92B2D0',
          'FastMap':'#DFBB8D', 'InstantSfM':'#B5A7CF',
          'GLOMAP':'#86B9C1', 'COLMAP':'#929FB4'}
HIGHLIGHT = '#C92837'
INK, TEXT, GRID = '#162C39', '#475D6D', '#DFE7EB'


def aggregate():
    rows = defaultdict(dict)
    with (DOCS/'sfm-benchmarks.csv').open(encoding='utf8') as file:
        for r in csv.DictReader(file):
            group = rows[r['dataset'],r['method']]
            assert r['scene'] not in group
            group[r['scene']] = r
    for dataset in SETS:
        expected = rows[dataset,'InstantMAP']
        for method in COLORS:
            group = rows[dataset,method]
            assert group and group.keys() == expected.keys()
            assert all(r['input']==expected[s]['input'] for s,r in group.items())
    values = {}
    for key, records in rows.items():
        images = sum(int(r['input']) for r in records.values())
        elapsed = sum(float(r['seconds']) for r in records.values())
        values[key] = dict(images=images, fps=images/elapsed, seconds=elapsed/len(records),
                           auc5=mean(float(r['auc5']) for r in records.values()))
    return values


def render(values, zh):
    def tr(en,cn):
        return cn if zh else en
    speed = {m: values[SETS[0],m] for m in COLORS}
    images = speed['InstantMAP']['images']
    ratio = speed['InstantMAP']['fps']/speed['COLMAP']['fps']
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="980" viewBox="0 0 1440 980" role="img" aria-labelledby="title">',
           '<title id="title">'+tr('SfM throughput, time per scene and camera pose accuracy','SfM 吞吐量、每景耗时与相机位姿精度')+'</title>',
           '<g font-family="Inter,Arial,PingFang SC,Microsoft YaHei,Noto Sans CJK SC,sans-serif" style="font-variant-numeric:tabular-nums">']

    def text(x,y,s,size=19,weight=500,color=INK,anchor='start'):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(s)}</text>')

    def box(x,y,w,h,fill,r=0):
        out.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h:.3f}" rx="{r}" fill="{fill}"/>')

    box(0,0,1440,980,'#FFFFFF')
    text(40,55,tr('SfM throughput','SfM 处理速度'),34,700)
    text(40,93,tr(f'Mip-NeRF 360   ·   {images:,} images   ·   FPS on a log scale',
                  f'Mip-NeRF 360   ·   {images:,} 张图像   ·   FPS 对数刻度'),22,500,TEXT)
    text(1400,60,f'{ratio:.0f}×',57,750,HIGHLIGHT,'end')
    text(1400,93,tr('speedup over the COLMAP pipeline','相对 COLMAP 全流程的加速比'),21,550,TEXT,'end')
    # Three orders of magnitude separate the endpoints. Each decade gets equal space.
    left = 232
    def length(fps):
        return 225 * log10(fps / 0.1)

    for tick in (0.1, 1, 10, 100, 300):
        x = left + length(tick)
        box(x,155,1.5,312,GRID)
        text(x,139,str(tick),19,500,TEXT,'middle')
    text(40,139,tr('Method','方法'),20,600,TEXT)
    text(1216,139,tr('Throughput ↑','吞吐量 ↑'),20,600,TEXT,'end')
    text(1400,139,tr('Time / scene ↓','每景耗时 ↓'),20,600,TEXT,'end')
    for i,m in enumerate(sorted(speed, key=lambda m: speed[m]['fps'], reverse=True)):
        y = 176+45*i
        top = m=='InstantMAP'
        color = HIGHLIGHT if top else TEXT
        text(40,y+8,m,24,700 if top else 500,color)
        fps = speed[m]['fps']
        box(left,y-10,length(fps),20,COLORS[m],4)
        text(1216,y+8,f'{fps:.2f} FPS',25 if top else 23,700 if top else 550,color,'end')
        text(1400,y+8,f"{speed[m]['seconds']:.3f} s",25 if top else 23,700 if top else 550,color,'end')
    out.append('<g transform="translate(0 40)">')
    box(40,455,1360,2,GRID)
    text(40,514,tr('Camera pose accuracy','相机位姿精度'),34,700)
    text(1400,514,'AUC@5°   ↑',24,650,TEXT,'end')
    for x,m in zip((40,276,471,662,847,1061,1266),COLORS):
        ours = m == 'InstantMAP'
        box(x,541,20,20,COLORS[m],4)
        text(x+30,559,m,22,700 if ours else 500,HIGHLIGHT if ours else TEXT)
    for tick in (0,25,50,75,100):
        y=846-tick*2.4
        box(80,y,1324,1.5,GRID)
        text(67,y+6,str(tick),18,500,TEXT,'end')
    for j,dataset in enumerate(SETS):
        mid=211+264*j
        for i,m in enumerate(COLORS):
            x=mid+(i-3)*35
            score=values[dataset,m]['auc5']
            h=score*2.4
            ours = m == 'InstantMAP'
            box(x-14,846-h,28,h,COLORS[m],2)
            text(x,838-h,f'{score:.1f}',16,700 if ours else 500,HIGHLIGHT if ours else TEXT,'middle')
        text(mid,883,dataset,23,600,INK,'middle')
    text(40,921,tr('A100 80 GB   ·   InstantMAP uses its own front end   ·   VGGT estimates poses only   ·   Other mappers use exhaustive GPU SIFT',
                   'A100 80 GB   ·   InstantMAP 使用自带前端   ·   VGGT 仅预测相机位姿   ·   其余四种方法使用 COLMAP GPU SIFT 全图对匹配'),20,500,TEXT)
    out.append('</g></g></svg>')
    name='benchmark.zh-CN.svg' if zh else 'benchmark.svg'
    (DOCS/'assets'/name).write_text('\n'.join(out)+'\n',encoding='utf8')


if __name__ == '__main__':
    data=aggregate()
    for language in (False,True):
        render(data,language)
