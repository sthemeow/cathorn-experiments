from catalog_order import ordered
from pathlib import Path
import json, shutil, csv, base64, gzip
import numpy as np
from PIL import Image

s = Path("stereo")
a = s / "auto12"
d = Path("dashboard")
c = [e for e in json.loads((d / "catalog.json").read_text()) if e["id"] != "CV-002"]
for e in c:
    e["kind"] = "真值辅助 · " + e["kind"].split(" · ")[-1]
    e["scope"] = "真值掩码输入 · lab_001 · 仅供对照"


def read(name):
    shutil.copy(a / name, d / name)
    return list(csv.DictReader((a / name).open()))


m = read("masks.csv")
t = read("depths.csv")
assert len(m) == 48 and len(t) == 120
arms = ["base", "gray", "see", "gt_gray", "gt_see"]


def rows(keys):
    return [
        dict(
            name=n,
            values=[
                float(
                    np.mean(
                        [
                            float(r[field])
                            for r in t
                            if r["id"] in keys
                            and r["arm"] == arm
                            and r["region"] == area
                        ]
                    )
                )
                for field, area in [
                    ("acc10", "glass"),
                    ("mae", "glass"),
                    ("bad3", "glass"),
                    ("epe", "glass"),
                    ("mae", "background"),
                ]
            ],
        )
        for arm, n in zip(
            arms, ["原图", "自动填灰", "自动 SeeClear", "真值填灰", "真值 SeeClear"]
        )
    ]


def b64(file):
    return "data:image/png;base64," + base64.b64encode(file.read_bytes()).decode()


samples = []
for folder in ("labdata", "extra"):
    for line in (s / folder / "frames.jsonl").read_text().splitlines():
        rec = json.loads(line)
        key = rec["id"]
        k = len(samples)
        pairs = []
        masks = []
        gt = s / folder
        for j, recipe in enumerate(["rgb", "gray", "edited42"]):
            pair = []
            for eye in ["left", "right"]:
                f = (
                    a / "rgb" / f"{key}_{eye}.png"
                    if j == 0
                    else a / recipe / key / (eye + ".png")
                )
                name = f"r{k}-{j}-{eye}.png"
                if j == 0 and k < 4:
                    name = f"v{k}-0-{eye}.png"
                if (
                    j
                    and f.read_bytes()
                    == (d / pairs[0][int(eye == "right")]).read_bytes()
                ):
                    name = pairs[0][int(eye == "right")]
                else:
                    shutil.copy(f, d / name)
                pair.append(name)
            pairs.append(pair)
        for eye, field in [("left", "mask"), ("right", "mask_right")]:
            masks.append(
                dict(
                    imgs=[
                        b64(a / f"{key}_{eye}_{model}.png") for model in ("t4t", "pred")
                    ]
                    + [b64(gt / rec[field])],
                    scores=[r for r in m if r["id"] == key and r["eye"] == eye],
                )
            )
        z = np.load(gt / rec["depth"])
        mask = np.array(Image.open(gt / rec["mask"])) > 0
        data = np.stack(
            [z]
            + [
                np.load(a / f / (key + ".npy"))
                for f in ["base", "control", "treated42"]
            ]
            + [mask]
        ).astype("<f4")
        blob = f"r{k}.json"
        (d / blob).write_text(
            json.dumps(
                base64.b64encode(
                    gzip.compress(data.tobytes(), compresslevel=4)
                ).decode()
            )
        )
        samples.append(
            dict(
                name=["001", "003 A", "003 B"][k // 4] + " · 0" + str(k % 4 + 1),
                id=key,
                pairs=pairs,
                blob=blob,
                fb=rec["fx"] * rec["baseline_m"],
                masks=masks,
                detail=rows([key]),
            )
        )
groups = []
for k, name in enumerate(["001 · 原台面", "003 A · 浅色", "003 B · 深色"]):
    subset = [v["id"] for v in samples[k * 4 : k * 4 + 4]]
    groups.append(
        dict(
            name=name,
            rows=rows(subset),
            iou=np.mean(
                [
                    float(r["iou"])
                    for r in m
                    if r["id"] in subset and r["model"] == "pred"
                ]
            ),
        )
    )
mainrows = rows([o["id"] for o in samples])[:3]
winner = max(mainrows, key=lambda r: r["values"][0])
e = dict(
    id="CV-002",
    kind="RGB 自动分割",
    project="Computer Vision",
    date="2026-12-17",
    scope="LabUtopia · Mitsuba　/　2 张实验台 · 3 种布置 · 12 对图　/　种子 42",
    viewer="stereo",
    samples=samples,
    seeds=[42],
    groups=groups,
    title="自动识别玻璃后，测距改善了吗？",
    summary=f"仅输入左右图，{winner['name']} 的达标率最高",
    description="玻璃表面深度误差 ≤ 10 mm 的比例为 "
    + "、".join(f"{r['name']} {r['values'][0]:.2f}%" for r in mainrows)
    + "。未检出的图像仍计入评分。",
    notes="两眼独立使用 Trans4Trans Tiny，再由 SAM 3 用掩码提示细化。空掩码保留原图。三组均使用 FoundationStereo ViT-Small，真值只用于评分。另列真值辅助对照，推理时额外提供两眼真值轮廓。深度达标率以 10 mm 为限，视差错误率以超过 3 px 为限。每帧等权，背景单列。使用同一种子，只能描述这 12 对图。",
    metrics=c[0]["metrics"][:4] + [["背景平均绝对误差", "mm", False]],
    rows=rows([o["id"] for o in samples])[:3],
)
(d / "catalog.json").write_text(json.dumps(ordered([e, *c]), ensure_ascii=False, indent=1))
