"""Only read paired RGB files. Save per-eye T4T masks and SeeClear SAM3 refinement."""

from pathlib import Path
import os, sys, json
import numpy as np
import cv2, torch
from PIL import Image
from torchvision import transforms

R = Path(__file__).resolve().parent
src = R / ".see/src"
vendor = src / "third_party"
sys.path[:0] = list(
    map(str, [src / "demo/mmcv_stub", vendor / "trans4trans", vendor / "sam3", vendor])
)
from segmentron.config import cfg
from segmentron.models.model_zoo import MODEL_REGISTRY


@torch.inference_mode()
def detect(files, out):
    cfg.update_from_file(
        str(vendor / "trans4trans/configs/trans10kv2/pvt_tiny_FPT.yaml")
    )
    cfg.PHASE = "test"
    cfg.ROOT_PATH = str(vendor)
    cfg.check_and_freeze()
    net = MODEL_REGISTRY.get(cfg.MODEL.MODEL_NAME)()
    net.load_state_dict(
        torch.load(R / ".seg/trans.pth", map_location="cpu", weights_only=True)[
            "state_dict"
        ],
        strict=True,
    )
    net.eval().cuda()
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(cfg.DATASET.MEAN, cfg.DATASET.STD)]
    )
    for path in files:
        im = Image.open(path).convert("RGB")
        pred = (
            net(transform(im.resize((512, 512)))[None].cuda())[0]
            .argmax(1)[0]
            .cpu()
            .numpy()
        )
        ds = out / "components" / path.stem
        ds.mkdir(parents=True)
        union = np.zeros_like(pred, dtype="uint8")
        for label in np.unique(pred):
            if label == 0:
                continue
            n, labels, stats, _ = cv2.connectedComponentsWithStats(
                (pred == label).astype("uint8"), 8
            )
            for j in range(1, n):
                if stats[j, cv2.CC_STAT_AREA] < 1000:
                    continue
                a = (labels == j).astype("uint8") * 255
                Image.fromarray(a).save(ds / f"{label}_{j}.png")
                union |= a
        Image.fromarray(union).resize(im.size, Image.Resampling.NEAREST).save(
            out / (path.stem + "_t4t.png")
        )
        print(path.name, np.unique(pred), np.count_nonzero(union), flush=True)


@torch.inference_mode()
def refine(files, out):
    os.environ["SEECLEAR_SAM3_CKPT"] = str(R / ".seg/sam3.pt")
    from sam3_mask_refine_single import load_sam3_predictor, process_mask_refine

    # Use CPU connected components as the host lacks the Triton compiler.
    import sam3.perflib.connected_components as cc

    def components(t):
        ls = []
        areas = []
        for a in t.cpu().numpy().reshape(-1, *t.shape[-2:]):
            n, l, st, _ = cv2.connectedComponentsWithStats(a, connectivity=8)
            area = st[:, cv2.CC_STAT_AREA].copy()
            area[0] = 0
            ls.append(l)
            areas.append(area[l])
        return tuple(
            torch.from_numpy(np.stack(b)).reshape(t.shape).to(t.device)
            for b in (ls, areas)
        )

    cc.connected_components = components
    predictor = load_sam3_predictor("cuda")
    size = (predictor.model.image_size // predictor.model.backbone_stride) * 4
    for path in files:
        im = np.array(Image.open(path).convert("RGB"))
        a = np.zeros(im.shape[:2], dtype="uint8")
        predictor.set_image(im)
        for mask in sorted((out / "components" / path.stem).glob("*.png")):
            refined = process_mask_refine(predictor, im, mask, size)
            if refined is not None:
                a |= refined
        Image.fromarray(a).save(out / (path.stem + "_pred.png"))
        print(path.stem, np.count_nonzero(a), flush=True)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    files = sorted((out / "rgb").glob("*.png"))
    assert files and len(files) % 2 == 0
    assert all("_mask" not in f.name and Image.open(f).mode == "RGB" for f in files)
    if "refine" not in sys.argv:
        detect(files, out)
    if "detect" not in sys.argv:
        refine(files, out)
