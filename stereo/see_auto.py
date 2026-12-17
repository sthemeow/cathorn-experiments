"""SeeClear opacification using independent single-image calls per stereo pair."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent / ".see/src"


def edit(api, runtime, options, rgb, mask, dest, seed):
    with Image.open(rgb) as im:
        src = np.asarray(im.convert("RGB"))
    with Image.open(mask) as im:
        m = np.asarray(im.convert("L"))
    if m.shape != src.shape[:2] or not np.isin(m, (0, 1, 255)).all():
        raise ValueError(f"Expected registered binary mask for {rgb}, got {mask}")
    fg = m > 0
    if not fg.any():
        Image.fromarray(src).save(dest)
        return dict(mask_px=0, changed_inside=0, changed_outside=0)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp)
        Image.fromarray(src).save(work / "input.png")
        Image.fromarray(fg.astype(np.uint8) * 255).save(work / "prompt.png")
        args = api.build_arg_parser().parse_args(
            options
            + [
                "--image",
                str(work / "input.png"),
                "--mask",
                str(work / "prompt.png"),
                "--work_dir",
                tmp,
                "--seeds",
                str(seed),
            ]
        )
        api.run_opacification(args, runtime=runtime)
        result = work / "opaque_0/blend/demo_result.png"
        with Image.open(result) as im:
            out = np.asarray(im.convert("RGB"))
        if out.shape != src.shape:
            raise ValueError(f"Size mismatch in {rgb}")
        changed = np.any(src != out, axis=2)
        result.replace(dest)
    if not changed.any():
        print(f"WARNING: unchanged image {rgb}", file=sys.stderr)
    return dict(
        mask_px=int(fg.sum()),
        changed_inside=int((fg & changed).sum()),
        changed_outside=int((~fg & changed).sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest, root = args.manifest.resolve(), args.out.resolve()
    records = [json.loads(s) for s in manifest.read_text().splitlines() if s.strip()]
    if not records:
        parser.error("Empty manifest")
    seen = set()
    for row in records:
        folder = (root / str(row["id"])).resolve()
        if root not in folder.parents or folder in seen:
            parser.error(f"Invalid or duplicate id {row['id']}")
        seen.add(folder)
        for key in ("left", "right", "mask", "mask_right"):
            path = manifest.parent / row[key]
            if not path.is_file():
                raise FileNotFoundError(path)
    # The upstream CLIP configuration uses a path relative to the repo root.
    os.chdir(REPO)
    sys.path[:0] = [str(REPO), str(REPO / "src/taming-transformers")]
    from scripts import infer_opacification as api

    options = [
        "--config",
        "configs/opacification_inference.yaml",
        "--opacification_ckpt",
        "pretrained_models/seeclear_opacification.ckpt",
        "--mask_refiner_path",
        "pretrained_models/mask_refiner.pth",
        "--unipc_steps",
        "10",
        "--prep_mode",
        "fast",
    ]
    # LPIPS is only used by the training loss. Avoid loading its VGG weights.
    from omegaconf import OmegaConf

    model_args = api.build_arg_parser().parse_args(options)
    cfg = OmegaConf.load(model_args.config)
    cfg.model.params.lpips_weight = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        model_args.config = str(Path(tmp) / "inference.yaml")
        OmegaConf.save(cfg, model_args.config)
        runtime = api.OpacificationRuntime.from_args(model_args)
    for row in records:
        folder = root / str(row["id"])
        folder.mkdir(parents=True, exist_ok=True)
        stats = dict(id=row["id"], seed=args.seed)
        for view, key in (("left", "mask"), ("right", "mask_right")):
            stats[view] = edit(
                api,
                runtime,
                options,
                manifest.parent / row[view],
                manifest.parent / row[key],
                folder / f"{view}.png",
                args.seed,
            )
        (folder / "see.json").write_text(json.dumps(stats, indent=2) + "\n")
        print(stats, flush=True)


if __name__ == "__main__":
    main()
