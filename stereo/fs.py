"""批量预测左图原始分辨率的像素视差。"""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

BASE = Path(__file__).resolve().parent / ".fs"
sys.path.insert(0, str(BASE / "FoundationStereo"))
os.environ.setdefault("XDG_CACHE_HOME", str(BASE / "xdg"))
os.environ.setdefault("TORCH_HOME", str(BASE / "torch"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--edited", type=Path)
    args = parser.parse_args()

    import numpy as np
    import torch
    from PIL import Image
    from omegaconf import OmegaConf
    from core.foundation_stereo import FoundationStereo
    from core.utils.utils import InputPadder

    weights = BASE / "weights/11-33-40"
    cfg = OmegaConf.load(weights / "cfg.yaml")
    model = FoundationStereo(cfg)
    checkpoint = torch.load(
        weights / "model_best_bp2.pth", map_location="cpu", weights_only=False
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    model.cuda().eval()
    args.out.mkdir(parents=True, exist_ok=True)
    with args.manifest.open() as manifest, torch.inference_mode():
        for line in manifest:
            if not line.strip():
                continue
            row = json.loads(line)
            frame = str(row["id"])
            if not frame or frame in {".", ".."} or Path(frame).name != frame:
                raise ValueError(f"Invalid frame id {frame!r}")
            images = []
            for side in ("left", "right"):
                path = (
                    args.edited / frame / f"{side}.png"
                    if args.edited
                    else args.manifest.parent / row[side]
                )
                with Image.open(path) as image:
                    rgb = np.array(image.convert("RGB"))
                images.append(
                    torch.from_numpy(rgb).permute(2, 0, 1)[None].cuda().float()
                )
            left, right = images
            if left.shape != right.shape:
                raise ValueError(f"Image shape mismatch for {frame}")
            padder = InputPadder(left.shape, divis_by=32, force_square=False)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                pred = model.forward(
                    *padder.pad(left, right), iters=cfg.valid_iters, test_mode=True
                )
            disp = padder.unpad(pred.float())[0, 0].cpu().numpy()
            with NamedTemporaryFile(dir=args.out, suffix=".npy", delete=False) as tmp:
                np.save(tmp, disp)
            os.replace(tmp.name, args.out / f"{frame}.npy")
            print(f"{frame} {disp.shape}", flush=True)


if __name__ == "__main__":
    main()
