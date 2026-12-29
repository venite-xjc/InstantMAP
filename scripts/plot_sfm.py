"""Regenerate both README figures from scene records, using the standard library."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape

DOCS = Path(__file__).resolve().parents[1] / 'docs'
SETS = ('Mip-NeRF 360','DTU','ETH3D','KITTI','7-Scenes')
# Keep each method's color consistent across both plots.
COLORS = {'InstantMAP':'#008A76', 'VGGT-μ':'#CEA9B0', 'VGGT-Ω':'#92B2D0',
          'FastMap':'#DFBB8D', 'InstantSfM':'#B5A7CF',
          'GLOMAP':'#86B9C1', 'COLMAP':'#929FB4'}
HIGHLIGHT = '#006F60'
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
    return {k: {col: mean(float(r[col]) for r in records.values()) for col in ('seconds','auc5')}
            for k, records in rows.items()}


def render(values, zh):
    def tr(en,cn):
        return cn if zh else en
    time = {m: values[SETS[0],m]['seconds'] for m in COLORS}
    ratio = time['COLMAP']/time['InstantMAP']
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="940" viewBox="0 0 1440 940" role="img" aria-labelledby="title">',
           '<title id="title">'+tr('InstantMAP SfM pipeline times and pose accuracy','InstantMAP 的 SfM 整体耗时与相机位姿精度')+'</title>',
           '<g font-family="Inter,Arial,PingFang SC,Microsoft YaHei,Noto Sans CJK SC,sans-serif" style="font-variant-numeric:tabular-nums">']

    def text(x,y,s,size=19,weight=500,color=INK,anchor='start'):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(s)}</text>')

    def box(x,y,w,h,fill,r=0):
        out.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h:.3f}" rx="{r}" fill="{fill}"/>')

    box(0,0,1440,940,'#FFFFFF')
    text(40,55,tr('From images to camera poses','从图像到相机位姿'),34,700)
    text(40,93,tr('Mip-NeRF 360   ·   9 scenes   ·   Mean time per scene ↓',
                  'Mip-NeRF 360   ·   9 个场景   ·   平均耗时 ↓'),22,500,TEXT)
    text(1400,60,f'{ratio:.0f}×',57,750,HIGHLIGHT,'end')
    text(1400,93,tr('speedup over the COLMAP pipeline','相对 COLMAP 全流程的加速比'),21,550,TEXT,'end')
    box(223,120,2,308,GRID)
    for i,m in enumerate(COLORS):
        y = 136+46*i
        top = m=='InstantMAP'
        color = HIGHLIGHT if top else TEXT
        text(40,y+8,m,24,700 if top else 500,color)
        # Linear lengths, including for the sub-second result.
        w = 1040*time[m]/max(time.values())
        box(225,y-10,w,20,COLORS[m],min(4,w/2))
        text(243+w,y+8,f'{time[m]:.3f} s',26 if top else 23,700 if top else 550,color)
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
    out.append('</g></svg>')
    name='benchmark.zh-CN.svg' if zh else 'benchmark.svg'
    (DOCS/'assets'/name).write_text('\n'.join(out)+'\n',encoding='utf8')


if __name__ == '__main__':
    data=aggregate()
    for language in (False,True):
        render(data,language)
