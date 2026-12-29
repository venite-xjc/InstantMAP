"""Regenerate both README figures from scene records, using the standard library."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape

DOCS = Path(__file__).resolve().parents[1] / 'docs'
SETS = ('Mip-NeRF 360','DTU','ETH3D','KITTI','7-Scenes')
COLORS = {'InstantMAP':'#008876', 'VGGT-μ':'#DA6978', 'VGGT-Ω':'#3c83d0',
          'FastMap':'#de8e2b', 'InstantSfM':'#9564d8',
          'GLOMAP':'#51b4c1', 'COLMAP':'#646e8d'}
# Use opaque pastel fills so the grid stays behind the bars in the AUC panel.
POSE_COLORS = {'InstantMAP':COLORS['InstantMAP'], 'VGGT-μ':'#d6a6ae', 'VGGT-Ω':'#90b3d6',
               'FastMap':'#dfb885', 'InstantSfM':'#b8a5d6',
               'GLOMAP':'#8ebfc6', 'COLMAP':'#9da8bb'}
POSE_HIGHLIGHT = '#006f60'
INK, TEXT, GRID = '#102f39', '#486070', '#dbe6eb'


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
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="956" viewBox="0 0 1440 956" role="img" aria-labelledby="title">',
           '<title id="title">'+tr('InstantMAP SfM pipeline times and pose accuracy','InstantMAP 的 SfM 整体耗时与相机位姿精度')+'</title>',
           '<g font-family="Inter,Arial,PingFang SC,Microsoft YaHei,Noto Sans CJK SC,sans-serif" style="font-variant-numeric:tabular-nums">']

    def text(x,y,s,size=19,weight=500,color=INK,anchor='start'):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(s)}</text>')

    def box(x,y,w,h,fill,r=0):
        out.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h:.3f}" rx="{r}" fill="{fill}"/>')

    box(0,0,1440,956,'#f8fbfc',20)
    box(24,24,1392,440,'#102731',15)
    text(56,78,tr('From images to camera poses','从图像到相机位姿'),34,700,'white')
    text(56,112,tr('Mip-NeRF 360   /   9 scenes   /   mean seconds per scene ↓',
                   'Mip-NeRF 360   /   9 个场景   /   每个场景的平均耗时（秒）↓'),21,500,'#aec5cd')
    text(1374,85,f'{ratio:.0f}×',56,750,'#52edca','end')
    text(1374,114,tr('faster than the COLMAP pipeline','相对 COLMAP 全流程的加速比'),20,550,'#c3ddd9','end')
    for i,m in enumerate(COLORS):
        y = 156+46*i
        top = m=='InstantMAP'
        color = '#52edca' if top else '#e0ecf0'
        if top:
            box(43,y-20,1350,40,'#16433f',6)
        text(56,y+8,m,23,700 if top else 500,color)
        w = 985*time[m]/max(time.values())
        box(232,y-9,w,18,'#52edca' if top else COLORS[m],min(4,w/2))
        if top:
            text(255,y+7,tr('Under one second','不到一秒'),20,600,color)
        text(1374,y+8,f'{time[m]:.3f} s',23,700,color,'end')
    text(53,517,tr('Camera pose accuracy','相机位姿精度'),32,700)
    text(1378,517,'AUC @ 5°   ↑',23,650,TEXT,'end')
    for x,m in zip((57,284,471,662,847,1061,1246),COLORS):
        ours = m == 'InstantMAP'
        box(x,545,19,19,POSE_COLORS[m],4)
        text(x+30,562,m,22,700 if ours else 500,POSE_HIGHLIGHT if ours else TEXT)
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
            box(x-14,846-h,28,h,POSE_COLORS[m],2)
            text(x,838-h,f'{score:.1f}',15,700 if ours else 500,POSE_HIGHLIGHT if ours else TEXT,'middle')
        text(mid,883,dataset,23,600,INK,'middle')
    text(53,929,tr('A100 80 GB   ·   InstantMAP uses its own front end   ·   VGGT estimates poses only   ·   Other mappers use exhaustive GPU SIFT',
                   'A100 80 GB   ·   InstantMAP 使用自带前端   ·   VGGT 仅预测相机位姿   ·   其余四种方法使用 COLMAP GPU SIFT 全图对匹配'),19,500,TEXT)
    out.append('</g></svg>')
    name='benchmark.zh-CN.svg' if zh else 'benchmark.svg'
    (DOCS/'assets'/name).write_text('\n'.join(out)+'\n',encoding='utf8')


if __name__ == '__main__':
    data=aggregate()
    for language in (False,True):
        render(data,language)
