"""Combine repeated runs, keeping each seed visible and checking matched inputs."""

import argparse
import csv
import json
from pathlib import Path
import statistics

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+", type=Path)
p.add_argument("--out", required=True, type=Path)
args = p.parse_args()
rows = []
inputs = set()
seeds = set()
for path in args.runs:
    cfg = json.loads((path / "inputs.json").read_text())
    inputs.add((cfg["sha256"], json.dumps(cfg["scripts"], sort_keys=True)))
    if len(inputs) > 1 or cfg["seed"] in seeds:
        raise ValueError("Use unique seeds with identical code and data")
    seeds.add(cfg["seed"])
    for pair, arm, role in [
        ("see_vs_base", "raw", "base"),
        ("gray_vs_base", "gray", "test"),
        ("see_vs_base", "see", "test"),
    ]:
        data = json.loads((path / pair / "summary.json").read_text())
        for region, metrics in data.items():
            row = dict(seed=cfg["seed"], arm=arm, region=region)
            for m in ["bad3", "invalid", "epe_px", "absrel", "rmse_m"]:
                row[m] = metrics[m][role] if metrics[m] else None
            rows.append(row)
with args.out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for region in sorted({r["region"] for r in rows}):
    for arm in ("raw", "gray", "see"):
        vals = [r["bad3"] for r in rows if r["arm"] == arm and r["region"] == region]
        print(
            region,
            arm,
            f"{statistics.mean(vals):.3%}",
            [round(x * 100, 3) for x in vals],
        )
