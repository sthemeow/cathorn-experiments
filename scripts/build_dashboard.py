from catalog_order import ordered
from pathlib import Path
import csv, json, shutil, gzip, base64, sys
import numpy as np

sys.path.insert(0, "stereo")
from evaluate import frames

dest = Path("dashboard")
root = Path("stereo")
runs = root / "runs"
methods = ["原图", "掩码填灰", "SeeClear"]
seeds = [42, 43, 44]
metrics = [
    ["深度达标率", "%", True],
    ["平均绝对误差", "mm", False],
    ["视差错误率", "%", False],
    ["平均视差误差", "px", False],
]
samples = []
table = []
for i, (key, scene, ims, z, d, valid, fb) in enumerate(
    frames(root / "labdata/frames.jsonl")
):
    pairs = []
    preds = []
    for j, folder in enumerate(["base", "control"] + ["treated"] * 3):
        run = runs / ("seed" + str(seeds[max(0, j - 2)]))
        p = np.load(run / folder / (key + ".npy"))
        preds.append(p)
        pair = []
        for side in ["left", "right"]:
            file = (
                root / "labdata" / f"{key}_{side}.png"
                if j == 0
                else run / ("gray" if j == 1 else "edited") / key / (side + ".png")
            )
            name = f"v{i}-{j}-{side}.png"
            shutil.copyfile(file, dest / name)
            pair.append(name)
        pairs.append(pair)
        m = valid & ims["mask"]
        err = np.abs(fb / p[m].astype(float) - z[m]) * 1000
        diff = np.abs(p[m] - d[m])
        table.append(
            [100 * np.mean(err <= 10), err.mean(), 100 * np.mean(diff > 3), diff.mean()]
        )
    arrays = np.array([z, *preds, ims["mask"]], dtype="<f4")
    b = base64.b64encode(gzip.compress(arrays.tobytes(), compresslevel=4)).decode()
    (dest / f"v{i}.json").write_text(json.dumps(b))
    samples.append(
        dict(
            id=key,
            name=f"视角 0{i + 1}",
            pairs=pairs,
            blob=f"v{i}.json",
            w=z.shape[1],
            h=z.shape[0],
            fb=fb,
        )
    )
t = np.array(table).reshape(4, 5, 4)


def rows(names, values):
    return [dict(name=n, values=v.tolist()) for n, v in zip(names, values)]


t1 = t.mean(0)
print(t1)
common = dict(
    project="Computer Vision",
    date="2026-12-17",
    scope="LabUtopia · lab_001 / Mitsuba",
    metrics=metrics,
)
a = dict(
    **common,
    id="CV-001",
    kind="双目测距",
    title="透明器皿的双目测距",
    summary="已知玻璃轮廓时的测距对照",
    description=f"深度达标率差（填灰减 SeeClear）为 {t1[1, 0] - t1[2:, 0].mean():+.2f} 个百分点。仅限已知轮廓。",
    rows=rows(methods, [t1[0], t1[1], t1[2:].mean(0)]),
    viewer="stereo",
    samples=samples,
    seeds=seeds,
    notes="固定 FoundationStereo ViT-Small（32 次迭代），两种处理共用左右真值掩码。填灰使用 RGB 127，SeeClear 分别处理两眼。焦距 650 px，基线 55 mm。视差错误率指绝对误差超过 3 px 或预测无效的比例。先对每帧有效玻璃像素统计，再对视角和种子等权平均。",
)
b = dict(
    **common,
    id="CV-001-S",
    kind="稳定性分析",
    title="SeeClear 的随机种子敏感性",
    summary=f"三个种子的平均视差错误率相差 {np.ptp(t1[2:, 2]):.2f} 个百分点",
    description="对 CV-001 的同一批输入重新分组。只有三个种子，无法据此推断跨场景稳定性。",
    rows=rows(["Seed " + str(x) for x in seeds], t1[2:]),
    metric=2,
    series=dict(
        title="各视角的视差错误率",
        unit="%",
        labels=[v["name"] for v in samples],
        lines=(t[:, 2:, 2].T).tolist(),
    ),
    notes="复用 CV-001 的四对立体图。每行对应一次 SeeClear 随机种子，模型、相机和样本完全相同。视差误差超过 3 px 或无效即计错。深度达标阈值为 10 mm。",
)
(dest / "catalog.json").write_text(json.dumps(ordered([a, b]), ensure_ascii=False, indent=2))
