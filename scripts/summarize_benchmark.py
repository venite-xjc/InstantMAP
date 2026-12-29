"""Recompute the Mip360 report from the three archived trial logs. Stdlib only."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median
import tarfile

DOCS = Path(__file__).resolve().parents[1] / "docs"
SCENES = "bicycle bonsai counter flowers garden kitchen room stump treehill".split()
VERSIONS = ["v10", "v01", "instantmap"]
CASES = {
    "pure": (SCENES, VERSIONS, ["ssd"], 4),
    "joint": (SCENES, ["v10", "instantmap"], ["ssd"], 2),
    "Garden": (["garden"], ["instantmap"], ["ssd", "nas"], 3),
}


def load(source):
    """Check every trial and held-out frame name before reducing any data."""
    groups, cold, images, held = {}, {}, {}, {}
    for test, (scenes, versions, roots, rounds) in CASES.items():
        name = test + ".jsonl"
        if source.is_dir():
            data = (source / name).read_bytes()
        else:
            with tarfile.open(source, "r:gz") as archive:
                data = archive.extractfile(name).read()
        expected = {(s, v, r, t) for s in scenes for v in versions for r in roots
                    for t in range(1, rounds + 1)}
        expected.update(("garden", v, "ssd", 0) for v in versions)
        for line in data.splitlines():
            row = json.loads(line)
            if row['version'] in ('imap','rayomap'):  # Historical raw trials
                row['version'] = 'instantmap'
            s, v, r, t = (row[k] for k in ("scene", "version", "storage", "trial"))
            if (s, v, r, t) not in expected or row["joint"] != (test != "pure"):
                raise ValueError(f"Duplicate or unexpected {test} record: {s}, {v}, {r}, {t}")
            expected.remove((s, v, r, t))
            if t == 0:
                cold[test, v] = row
                continue
            key = (row["shape"], row["inputs"])
            if key != images.setdefault(s, key) or row["registered"] != row["inputs"]:
                raise ValueError(f"Inconsistent input or incomplete registration for {s}")
            if row["joint"]:
                names = sorted(row["test_names"])
                if names != held.setdefault(s, names) or len(set(names)) != row["held"]:
                    raise ValueError(f"Different held-out views for {s}")
            groups.setdefault((test, s, v, r), []).append(row)
        if expected:
            raise ValueError(f"Missing records in {name}: {sorted(expected)}")
    return groups, cold


def aggregate(groups):
    table = {}
    for (test, s, v, storage), rows in groups.items():
        base = rows[0]
        stats = dict(registered=base["registered"], inputs=base["inputs"],
                     registration_pct=100 * mean(r["registered"] / r["inputs"] for r in rows),
                     wall_median_s=median(r["wall"] for r in rows),
                     wall_mean_s=mean(r["wall"] for r in rows),
                     sfm_mean_s=mean(r["sfm"] for r in rows),
                     frontend_mean_s=mean(r["frontend"] for r in rows),
                     center_rmse_pct=mean(r["center_rmse"] for r in rows),
                     rotation_p95_deg=mean(r["rot95"] for r in rows),
                     reproj_px=mean(r["reproj"] for r in rows))
        if base["joint"]:
            stats.update(held=base["held"], total_mean_s=mean(r["total"] for r in rows),
                         psnr_db=mean(r["psnr"] for r in rows),
                         ssim=mean(r["ssim"] for r in rows))
        table[test, s, v, storage] = stats
    for test in ("pure", "joint"):
        for v in CASES[test][1]:
            values = [table[test, s, v, "ssd"] for s in SCENES]
            table[test, "ALL", v, "ssd"] = {
                k: (sum if k in {"inputs", "registered", "held"} else mean)(r[k] for r in values)
                for k in values[0]
            }
    return table


def write_csv(table, target):
    cols = list(dict.fromkeys(k for stats in table.values() for k in stats))
    with target.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, ["test", "scene", "version", "storage", "rounds"] + cols, lineterminator="\n")
        writer.writeheader()
        for (test, s, v, storage), stats in sorted(table.items()):
            writer.writerow(dict(test=test, scene=s, version=v, storage=storage,
                                 rounds=CASES[test][3], **stats))


def report(table, cold, groups):
    def get(test, s, v, key):
        return table[test, s, v, "ssd"][key]

    def values(test, s, key, places=3, versions=("v10", "instantmap"), scale=1):
        return " / ".join(f"{get(test,s,v,key)*scale:.{places}f}" for v in versions)

    def relative(v):
        new = get("pure", "ALL", "instantmap", "wall_median_s")
        return f"{(new/get('pure','ALL',v,'wall_median_s')-1)*100:+.2f}%"

    def extremes(test, version):
        return max((r for s in SCENES for r in groups[test, s, version, "ssd"]),
                   key=lambda r: r["wall"])

    longest = extremes("pure", "instantmap")
    long_joint = extremes("joint", "v10")
    timing = "wall_median_s"
    warm = " / ".join(f"{cold['pure',v]['wall']:.3f}" for v in VERSIONS)
    joint_warm = " / ".join(f"{cold['joint',v]['sfm']:.3f}" for v in ("v10", "instantmap"))
    pure_rows, joint_rows = [], []
    for scene in SCENES + ["ALL"]:
        title = scene.title() if scene != "ALL" else "**九景汇总**"
        n = get("pure", scene, "instantmap", "inputs")
        t = " | ".join(f"{1000*get('pure', scene, v, timing):.1f}" for v in VERSIONS)
        errs = " | ".join(values("pure", scene, k, 4) for k in
                          ("center_rmse_pct", "rotation_p95_deg", "reproj_px"))
        pure_rows.append(f"| {title} | {n}/{n} | {t} | {errs} |")
        count = get("joint", scene, "instantmap", "held")
        scores = " | ".join(values("joint", scene, k, 5 if k == "ssim" else 3)
                            for k in ("sfm_mean_s", "total_mean_s", "psnr_db", "ssim"))
        joint_rows.append(f"| {title} | {count} | {scores} |")
    garden = []
    for disk in ("ssd", "nas"):
        rows = sorted(groups["Garden", "garden", "instantmap", disk], key=lambda r: r["trial"])
        obs = " | ".join(f"{r['sfm']:.3f}" for r in rows)
        garden.append(f"| {disk.upper()} | {obs} | {mean(r['sfm'] for r in rows):.3f} |")
    overhead = " / ".join(f"{1000*(get('pure','ALL',v,'wall_mean_s')-get('pure','ALL',v,'sfm_mean_s')):.1f}"
                          for v in VERSIONS)
    return f"""# Mip-NeRF 360 同卡复测

**Garden 的纯 SfM 热态耗时约 {get('pure','garden','instantmap',timing):.2f} 秒。** 原版 v10 为 {get('pure','garden','v10',timing):.2f} 秒。按各场景耗时中位数等权平均，新版相对 v10 变化 {relative('v10')}，相对逐次释放缓存的旧接口变化 {relative('v01')}。所有版本每轮均注册全部 1,940 张图，注册率 100%。计入长尾后，新版算术平均耗时高于原版。

## 纯 SfM

每个版本各跑四轮。时间取外层 `wall` 的场景中位数，含读图、特征、匹配、求解并返回带颜色的稀疏模型。精度取四轮均值，**误差栏按 v10 / 新版排列**。旧接口与新版使用同一套求解代码，旧接口每次释放工作区，新版通过 `session()` 复用工作区，每次重新提取特征。

| 场景 | 注册/输入 | v10 ms | 旧接口 ms | 新版 ms | 中心 RMSE % | 旋转 P95 ° | 重投影 px |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(pure_rows)}

- 按 v10、旧接口、新版的顺序，各版 36 次热态调用的算术均值为 **{values('pure','ALL','wall_mean_s',1,VERSIONS,1000)} ms**。所有轮次均保留。新版最慢的一次是 {longest['scene'].title()} 第 {longest['trial']} 轮，共 {longest['wall']:.3f} 秒，其中读图、SIFT 和匹配前端占 {longest['frontend']:.3f} 秒。日志无法进一步确定该次延迟的来源。
- 三者外层耗时与内部计时的平均差为 {overhead} ms。差额还含目录枚举、包装与清理，无法把它全归给显存释放。旧接口也运行在常驻进程，隔离的是缓存策略，未复现旧网页逐任务启动进程的全部开销。
- 参考相机仅用于事后评分。相机中心经 Sim(3) 对齐，RMSE 按参考轨迹 RMS 半径归一化。旋转取场景内相机误差的第 95 百分位，重投影先按点平均其像素误差，再对所有点取平均。Treehill 的中心误差在两版中均较大。

## SfM 与 InstantGS 联跑

所有图片参与 SfM，每八张留一张用于 GS 评分。已逐项核对两版和两轮的留出文件名。按场景取两轮均值，再对九景等权平均。**斜线两侧按 v10 / 新版排列**。

| 场景 | 留出张数 | SfM 秒 | 联跑总计秒 | PSNR dB | SSIM |
|---|---:|---:|---:|---:|---:|
{chr(10).join(joint_rows)}

联跑使用 1,000 步训练和 5 步位姿精化。总计采用内部 `total`，含图像准备，位姿优化与训练部分重叠，评分和保存另计。v10 的 {long_joint['scene'].title()} 第 {long_joint['trial']} 轮总计 {long_joint['total']:.3f} 秒，已计入均值。每版仅两轮，不能由此认定联跑稳定提速或画质有显著变化。

## Garden 的启动和读盘耗时

首次验收 的 5.44 秒来自一次全图训练任务中的 SfM 阶段。此次纯 SfM 的 v10、旧接口、新版进程在 SSD 上首次调用 Garden，分别用了 {warm} 秒。联跑时 v10 / 新版首次调用的 SfM 阶段为 {joint_warm} 秒。首次调用前已经加载模块，联跑还执行过 GPU 初始化，文件系统缓存没有强制清空。仅凭这些数字无法把上次的 5.44 秒精确分解为启动、存储和 GPU 竞争。

下表为单独的 Garden 交替读盘实验。新版工作进程先在 SSD 预热一次（SfM {cold["Garden","instantmap"]["sfm"]:.3f} 秒），再从两种路径读取相同照片。记录的是联跑中的 SfM 秒数。

| 路径 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 均值 |
|---|---:|---:|---:|---:|
{chr(10).join(garden)}

后两轮可能与其他测试短暂重叠。热缓存下两条路径接近，无法推断 NAS 冷读代价，也没有证据把上次延迟完全归因于 NAS。

## 数据来源与复算

单卡、同一组图片、按版本串行交替运行，室外按原宽高的 1/4，室内按 1/2。各进程用 Garden 预热一次。预热记录为 `trial=0`，单列在上文，其余试验无剔除。计时不含进程启动、提前缩放和复制素材、验证、导出或网页传输。

[完整分场景数据](mip360.csv) 含各版算术均值及旧接口精度。`v10`、`v01`、`instantmap` 分别为原版、旧接口、新版。`ALL` 行按场景等权，张数按单轮合计。原始记录见 [JSONL 压缩包](mip360-raw.tar.gz)。在工程根目录执行 `python3 scripts/summarize_benchmark.py` 可离线复算，或向脚本传入包含三个同名日志的目录。

## 用自己的数据测评

在安装好的工程根目录执行以下命令。照片文件名需与参考模型一致。参考模型只在评分时读取。

```bash
source scripts/env.sh
bin/instantmap sfm -i /data/benchmark/garden/images -o workspace/garden
python runtime/fast/evaluate.py workspace/garden /data/benchmark/garden/sparse/0
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=DOCS / "mip360-raw.tar.gz")
    args = parser.parse_args()
    groups, cold = load(args.source)
    table = aggregate(groups)
    markdown = report(table, cold, groups)
    write_csv(table, DOCS / "mip360.csv")
    (DOCS / "BENCHMARK.md").write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
