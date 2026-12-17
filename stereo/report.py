"""Build an offline HTML report of a completed experiment without external assets."""

import argparse
import base64
import csv
from html import escape
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate import frames, raster


def embedded(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return (
        '<img alt="实验图像" src="data:image/png;base64,'
        + base64.b64encode(buf.getvalue()).decode()
        + '">'
    )


def build(manifest, root):
    cfg = json.loads((root / "inputs.json").read_text())
    summary = json.loads((root / "see_vs_base/summary.json").read_text())
    control = json.loads((root / "gray_vs_base/summary.json").read_text())
    t = summary["transparent"]
    html = [
        """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>双目实验 | LabUtopia</title>
<style>
body{margin:4% auto;max-width:1120px;padding:0 20px;font:16px/1.65 system-ui;color:#192e39;background:#fafaf8}
header{color:#096666;font-weight:bold;letter-spacing:2px}h1{line-height:1.25}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:9px 4px;text-align:right;border-bottom:1px solid #cbd8d7}
th:first-child,td:first-child{text-align:left}th{color:#006663}
div{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:12px}
img{width:100%;display:block;margin-top:5px}figure{margin:0;font-weight:600}
small{overflow-wrap:anywhere;color:#556773}summary{cursor:pointer;padding:12px 0;font-weight:600}
details{margin:18px 0;border-top:1px solid #b2c7c8}article{overflow-x:auto}
</style><header>LABUTOPIA　/　FOUNDATIONSTEREO</header>
<h1>透明器皿的双目匹配误差</h1>"""
    ]
    html.append(
        f"<p>{t['scenes']} 个场景 · {cfg['frames']} 对图像 · SeeClear 种子 {cfg['seed']} · 仿真真值掩码</p>"
    )
    html.append(
        "<p>每行表示视差绝对误差大于 3 px 或预测无效的像素比例，越低越好。变化为 SeeClear 减原图。先按帧平均，再按场景平均。</p>"
    )
    html.append(
        "<article><table><tr><th>区域</th><th>原图</th><th>填灰</th><th>SeeClear</th><th>变化（百分点）</th></tr>"
    )
    for region, name in [
        ("transparent", "透明"),
        ("background", "背景"),
        ("all", "全图"),
    ]:
        if region not in summary:
            continue
        b = summary[region]["bad3"]
        g = control[region]["bad3"]["test"]
        html.append(
            f"<tr><td>{name}</td><td>{b['base']:.2%}</td><td>{g:.2%}</td><td>{b['test']:.2%}</td><td>{100 * b['delta']:+.2f}</td></tr>"
        )
    html.append(
        "</table></article><p>左右图独立生成，匹配器和推理参数固定。填灰组用于判断掩码轮廓本身能带来多少变化。单场景多视角只能用作流程验证。</p>"
    )
    html.append(
        "<h2>逐帧检查</h2><p>下排为左图视差绝对误差。浅灰为正确，橙色起点为 3 px，深红为 15 px 及以上，紫色为无效预测，暗灰为不参与评测的区域。</p>"
    )
    with (root / "see_vs_base/frames.csv").open() as f:
        rows = {r["id"]: r for r in csv.DictReader(f) if r["region"] == "transparent"}
    for i, (key, scene, ims, _, d, valid, _) in enumerate(frames(manifest)):
        row = rows.get(key)
        change = (
            f"{float(row['base_bad3']):.2%} → {float(row['test_bad3']):.2%}"
            if row
            else "无透明区"
        )
        html.append(
            f"<details {'open' if i == 0 else ''}><summary>{escape(scene)} / {key}　{change}</summary><div>"
        )
        for name, pic in [
            ("左图", ims["left"]),
            ("SeeClear 左图", raster(root / "edited" / key / "left.png", "RGB")),
            ("SeeClear 右图", raster(root / "edited" / key / "right.png", "RGB")),
        ]:
            html.append(f"<figure>{name}{embedded(pic)}</figure>")
        for folder, name in [
            ("base", "原图"),
            ("control", "填灰"),
            ("treated", "SeeClear"),
        ]:
            p = np.load(root / folder / (key + ".npy"))
            e = np.nan_to_num(np.abs(p - d), nan=15)
            colors = np.stack(
                [
                    np.interp(e, [0, 3, 15], c)
                    for c in [(235, 255, 130), (241, 160, 12), (240, 53, 35)]
                ],
                axis=-1,
            ).astype("uint8")
            colors[(p <= 0) | ~np.isfinite(p)] = [160, 60, 220]
            colors[~valid] = [49, 62, 70]
            html.append(f"<figure>{name}误差{embedded(colors)}</figure>")
        html.append("</div></details>")
    html.append("<small>输入 SHA-256　" + cfg["sha256"] + "</small></html>")
    (root / "report.html").write_text("".join(html), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    build(args.manifest, args.out)
