"""Check rectification on visible glass using only GT. Does not filter scoring pixels."""

import argparse
from pathlib import Path
import numpy as np
from evaluate import frames


def check(manifest):
    count = 0
    for key, _, images, z, d, valid, _ in frames(manifest):
        y, x = np.nonzero(valid & images["mask"])
        if not len(x):
            print(key, "no in-view transparent GT")
            continue
        xr = np.rint(x - d[y, x]).astype(int)
        overlap = images["mask_right"][y, xr].mean()
        count += len(x)
        print(
            f"{key}  n={len(x)}  z={z[y, x].min():.3f}..{z[y, x].max():.3f} m  "
            f"right-mask hit={overlap:.2%}"
        )
    if not count:
        raise ValueError("No transparent pixels for this experiment")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    check(p.parse_args().manifest)
