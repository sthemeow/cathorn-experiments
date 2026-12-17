"""Post-inference scoring. Never use these labels for automatic mask production."""

from pathlib import Path
from evaluate import frames, raster
import csv, json, numpy as np

root = Path("auto12")


def csvsave(name, rows):
    with (root / name).open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def score():
    masks = []
    depths = []
    for path, control in [("labdata", "runs/seed42"), ("extra", "runs/oracle8")]:
        control = Path(control)
        for key, sc, im, z, d, valid, fb in frames(Path(path) / "frames.jsonl"):
            for eye, field in [("left", "mask"), ("right", "mask_right")]:
                assert np.array_equal(
                    im[eye], raster(root / "rgb" / f"{key}_{eye}.png", "RGB")
                )
                gt = im[field]
                for model in ["t4t", "pred"]:
                    pred = raster(root / f"{key}_{eye}_{model}.png", "L") > 0
                    tp = int((pred & gt).sum())
                    n = int(pred.sum())
                    m = int(gt.sum())
                    masks.append(
                        dict(
                            id=key,
                            scene=sc,
                            eye=eye,
                            model=model,
                            gt=m,
                            detected=n,
                            tp=tp,
                            fp=n - tp,
                            fn=m - tp,
                            iou=100 * tp / (m + n - tp),
                            recall=100 * tp / m,
                            precision=100 * tp / n if n else None,
                        )
                    )
            for arm, dir in [
                ("base", root / "base"),
                ("gray", root / "control"),
                ("see", root / "treated42"),
                ("gt_gray", control / "control"),
                ("gt_see", control / "treated"),
            ]:
                pfile = dir / (key + ".npy")
                if not pfile.is_file():
                    raise FileNotFoundError(pfile)
                p = np.load(pfile).astype(float)
                assert np.isfinite(p).all() and (p > 0).all()
                if arm == "base":
                    assert np.allclose(
                        np.load(control / "base" / (key + ".npy")), p, atol=1e-3
                    )
                for region, r in [
                    ("glass", valid & im["mask"]),
                    ("background", valid & ~im["mask"]),
                ]:
                    e = np.abs(fb / p[r] - z[r]) * 1000
                    dd = np.abs(p[r] - d[r])
                    depths.append(
                        dict(
                            id=key,
                            scene=sc,
                            arm=arm,
                            region=region,
                            n=int(r.sum()),
                            acc10=100 * np.mean(e <= 10),
                            mae=e.mean(),
                            bad3=100 * np.mean(dd > 3),
                            epe=dd.mean(),
                            rmse=np.sqrt((e**2).mean()),
                        )
                    )
    csvsave("masks.csv", masks)
    if depths:
        csvsave("depths.csv", depths)
    for sc in ["all"] + sorted(set(r["scene"] for r in masks)):
        print(sc)
        for model in ["t4t", "pred"]:
            rs = [r for r in masks if r["model"] == model and sc in ["all", r["scene"]]]
            print(
                model,
                "empty",
                sum(r["detected"] == 0 for r in rs),
                "IoU/recall",
                np.round(
                    np.mean([[r[k] for k in ("iou", "recall")] for r in rs], 0), 3
                ),
            )
        for arm in ["base", "gray", "see", "gt_gray", "gt_see"]:
            rs = [
                r
                for r in depths
                if r["arm"] == arm
                and sc in ["all", r["scene"]]
                and r["region"] == "glass"
            ]
            if rs:
                print(
                    arm,
                    len(rs),
                    np.round(
                        np.mean(
                            [
                                [r[k] for k in ("acc10", "mae", "bad3", "epe")]
                                for r in rs
                            ],
                            0,
                        ),
                        3,
                    ),
                )
    return masks, depths


if __name__ == "__main__":
    score()
