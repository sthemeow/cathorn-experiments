"""Check default LabUtopia stereo port outputs. Run with the .lab venv."""

import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

root = Path(sys.argv[1])
rows = [json.loads(line) for line in (root / "frames.jsonl").read_text().splitlines()]
assert rows and len({row["id"] for row in rows}) == len(rows)
for row in rows:
    z = np.load(root / row["depth"])
    assert z.ndim == 2 and z.dtype == np.float32
    for side in ["left", "right"]:
        rgb = np.asarray(Image.open(root / row[side]))
        assert rgb.shape == (*z.shape, 3) and rgb.std() > 1
    masks = [np.asarray(Image.open(root / row[k])) for k in ["mask", "mask_right"]]
    for m in masks:
        assert m.shape == z.shape and set(np.unique(m)) == {0, 255}
    y, x = np.where(masks[0])
    depth = z[y, x]
    assert np.isfinite(depth).all() and depth.min() > 0
    xr = np.rint(x - row["fx"] * row["baseline_m"] / depth).astype(int)
    ok = (xr >= 0) & (xr < z.shape[1])
    fraction = np.count_nonzero(masks[1][y[ok], xr[ok]]) / len(x)
    print(
        f"{row['id']} {len(x)} pixels, {depth.min():.4f}–{depth.max():.4f} m, {fraction:.3%}"
    )
    assert fraction > 0.98, "Check camera alignment and field of view for default scene"
