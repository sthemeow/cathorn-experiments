"""RGB-only prediction phase. No annotation manifest or GT needed."""

import sys, json, subprocess
from pathlib import Path
import numpy as np
from PIL import Image

root = Path(sys.argv[1])
rows = []
for l in sorted((root / "rgb").glob("*_left.png")):
    key = l.stem[:-5]
    rec = dict(id=key)
    for side, m in [("left", "mask"), ("right", "mask_right")]:
        stem = key + "_" + side
        rec[side] = "rgb/" + stem + ".png"
        rec[m] = stem + "_pred.png"
        im = np.array(Image.open(root / rec[side]).convert("RGB"))
        mask = np.array(Image.open(root / rec[m])) > 0
        im[mask] = 127
        dest = root / "gray" / key
        dest.mkdir(exist_ok=True, parents=True)
        Image.fromarray(im).save(dest / (side + ".png"))
    rows.append(rec)
assert len(rows) > 0
manifest = root / "predict.jsonl"
manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))


def run(net, dst, *args):
    subprocess.run(
        [
            f".{net}/venv/bin/python",
            (net + "_auto.py" if net == "see" else net + ".py"),
            "--manifest",
            manifest,
            "--out",
            root / dst,
            *args,
        ],
        check=True,
    )


run("fs", "base")
run("fs", "control", "--edited", root / "gray")
for seed in sys.argv[2:] or ["42"]:
    run("see", "edited" + seed, "--seed", seed)
    run("fs", "treated" + seed, "--edited", root / ("edited" + seed))
