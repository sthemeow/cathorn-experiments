"""Strict paired disparity evaluation on rectified, equal-principal-point cameras."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from PIL import Image


def raster(path, mode):
    with Image.open(path) as im:
        return np.array(im.convert(mode))


def frames(path, digest=None):
    seen = set()
    raw = path.read_bytes()
    if digest is not None:
        digest.update(raw)
    for line in raw.decode().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        key = r["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", key) or key in seen:
            raise ValueError(f"duplicate or unsafe id: {key}")
        seen.add(key)
        if not str(r["scene"]).strip():
            raise ValueError(f"{key}: missing scene")
        files = {
            k: path.parent / r[k]
            for k in ("left", "right", "mask", "mask_right", "depth")
        }
        if digest is not None:
            for f in files.values():
                digest.update(hashlib.sha256(f.read_bytes()).digest())
        z = np.load(files["depth"], allow_pickle=False).astype(float)
        if z.ndim != 2:
            raise ValueError(f"{key}: depth must be HxW")
        images = {}
        for k in ("left", "right", "mask", "mask_right"):
            a = raster(files[k], "L" if "mask" in k else "RGB")
            if a.shape[:2] != z.shape:
                raise ValueError(f"{key}: {k} shape mismatch")
            if "mask" in k:
                if not np.isin(a, [0, 1, 255]).all():
                    raise ValueError(f"{key}: {k} not binary")
                a = a > 0
            images[k] = a
        fx, b = float(r["fx"]), float(r["baseline_m"])
        if not np.isfinite([fx, b]).all() or min(fx, b) <= 0:
            raise ValueError(f"{key}: invalid calibration")
        d = np.divide(fx * b, z, out=np.zeros_like(z), where=(z > 0) & np.isfinite(z))
        valid = (d > 0) & (d <= np.arange(z.shape[1]))
        if not valid.any():
            raise ValueError(f"{key}: no valid in-view truth")
        yield key, str(r["scene"]), images, z, d, valid, fx * b
    if not seen:
        raise ValueError("empty manifest")


def prepare(path, out=None):
    digest = hashlib.sha256()
    count = pixels = 0
    for key, _, images, _, _, valid, _ in frames(path, digest):
        count += 1
        pixels += int((images["mask"] & valid).sum())
        if out is None:
            continue
        dst = out / "gray" / key
        dst.mkdir(parents=True, exist_ok=True)
        for side, mask in [("left", "mask"), ("right", "mask_right")]:
            a = images[side].copy()
            a[images[mask]] = 127
            Image.fromarray(a).save(dst / f"{side}.png")
    if pixels == 0:
        raise ValueError("no in-view transparent ground truth")
    return dict(frames=count, transparent_pixels=pixels, sha256=digest.hexdigest())


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["scene"], []).append(row)
    result = dict(
        scenes=len(groups), frames=len(rows), pixels=sum(r["n"] for r in rows)
    )
    for metric in ("bad3", "invalid", "epe_px", "absrel", "rmse_m"):
        pairs = []
        for group in groups.values():
            vals = [
                [r["base_" + metric], r["test_" + metric]]
                for r in group
                if r["base_" + metric] is not None
            ]
            if vals:
                pairs.append(np.mean(vals, axis=0))
        if not pairs:
            result[metric] = None
            continue
        a, b = np.array(pairs).T
        diff = b - a
        item = dict(
            base=float(a.mean()),
            test=float(b.mean()),
            delta=float(diff.mean()),
            scenes=len(a),
            improved_scenes=int((diff < 0).sum()),
        )
        if len(a) > 1:
            rng = np.random.default_rng(42)
            draws = [
                rng.choice(diff, size=(100, len(a))).mean(axis=1) for _ in range(50)
            ]
            item["ci95"] = np.quantile(np.concatenate(draws), [0.025, 0.975]).tolist()
        result[metric] = item
    return result


def compare(path, base, test, out):
    rows = []
    for key, scene, images, z, d, valid, fb in frames(path):
        preds = [
            np.load(p / f"{key}.npy", allow_pickle=False).astype(float)
            for p in (base, test)
        ]
        if any(p.shape != z.shape for p in preds):
            raise ValueError(f"{key}: disparity shape mismatch")
        ok = [np.isfinite(p) & (p > 0) for p in preds]
        mask = images["mask"]
        for region, roi in [
            ("transparent", valid & mask),
            ("background", valid & ~mask),
            ("all", valid),
        ]:
            if not roi.any():
                continue
            common = roi & ok[0] & ok[1]
            row = dict(
                id=key,
                scene=scene,
                region=region,
                n=int(roi.sum()),
                paired=int(common.sum()),
            )
            for prefix, p, v in zip(("base_", "test_"), preds, ok):
                row[prefix + "bad3"] = float(((~v) | (np.abs(p - d) > 3))[roi].mean())
                row[prefix + "invalid"] = float((~v)[roi].mean())
                err = fb / p[common] - z[common]
                row[prefix + "epe_px"] = (
                    float(np.abs(p[common] - d[common]).mean()) if err.size else None
                )
                row[prefix + "absrel"] = (
                    float(np.mean(np.abs(err) / z[common])) if err.size else None
                )
                row[prefix + "rmse_m"] = (
                    float(np.sqrt(np.mean(err**2))) if err.size else None
                )
            rows.append(row)
    results = {
        k: summarize([r for r in rows if r["region"] == k])
        for k in sorted({r["region"] for r in rows})
    }
    if "transparent" not in results:
        raise ValueError("no valid transparent pixels")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "frames.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print(out, "transparent bad3", results["transparent"]["bad3"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("manifest", "base", "test", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    compare(**vars(parser.parse_args()))
