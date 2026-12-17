"""Static native Isaac Sim 5.1 capture on the LabUtopia lab_001 USD stage."""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def capture(app, usd, out):
    import omni.usd
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom, UsdShade, Sdf, Usd
    from isaacsim.core.utils.stage import open_stage, is_stage_loading

    if not open_stage(str(usd.resolve())):
        raise RuntimeError(str(usd))
    app.update()
    while is_stage_loading():
        app.update()
    stage = omni.usd.get_context().get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    if (
        UsdGeom.GetStageMetersPerUnit(stage) != 1
        or UsdGeom.GetStageUpAxis(stage) != "Z"
    ):
        raise ValueError("expected lab_001 in metres, Z up")
    target = "/World/beaker1"
    beaker = stage.GetPrimAtPath(target)
    box = (
        UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        .ComputeWorldBound(beaker)
        .ComputeAlignedRange()
    )
    mid = box.GetMidpoint()
    attr = beaker.GetAttribute("xformOp:translate")
    attr.Set(attr.Get() + Gf.Vec3d(-mid[0], -mid[1], 0.781 - box.GetMin()[2]))
    # USD camera looks down -Z, with +X to its right. No toe-in or motion.
    width, height, baseline = 640, 480, 0.05
    sensors = []
    for side, x in [("left", -baseline / 2), ("right", baseline / 2)]:
        path = "/World/Stereo_" + side
        camera = UsdGeom.Camera.Define(stage, path)
        camera.CreateFocalLengthAttr(24.0)
        camera.CreateHorizontalApertureAttr(24.0)
        camera.CreateVerticalApertureAttr(18.0)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
        camera.AddTranslateOp().Set(Gf.Vec3d(x, -0.48, 1.02))
        camera.AddRotateXOp().Set(70.0)
        rp = rep.create.render_product(path, (width, height))
        sensors.append((side, rp))

    def render(name):
        annotators = {}
        for side, rp in sensors:
            ann = rep.AnnotatorRegistry.get_annotator(name)
            ann.attach([rp])
            annotators[side] = ann
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=8, delta_time=0.0, pause_timeline=True)
        data = {k: a.get_data() for k, a in annotators.items()}
        for side, rp in sensors:
            annotators[side].detach([rp])
        return data

    out.mkdir(parents=True, exist_ok=False)
    for side, a in render("rgb").items():
        im = np.asarray(a)[..., :3]
        if im.shape != (height, width, 3) or im.std() < 1:
            raise RuntimeError("empty RGB")
        Image.fromarray(im).save(out / (side + ".png"))

    # Second pass: force the glass opaque for front-surface z and visible labels.
    mat = UsdShade.Material.Define(stage, "/World/StereoOpaque")
    shader = UsdShade.Shader.Define(stage, "/World/StereoOpaque/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(beaker).Bind(
        mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants
    )
    z = np.asarray(render("distance_to_image_plane")["left"], dtype=np.float32).reshape(
        height, width
    )
    np.save(out / "z.npy", z)
    for side, seg in render("instance_id_segmentation").items():
        ids = [
            int(i)
            for i, p in seg["info"]["idToLabels"].items()
            if str(p) == target or str(p).startswith(target + "/")
        ]
        mask = np.isin(seg["data"].reshape(height, width), ids)
        if not mask.any():
            raise RuntimeError("no beaker instance, inspect idToLabels")
        if side == "left" and not 0.25 < float(np.median(z[mask])) < 0.7:
            raise RuntimeError("check opaque depth pass")
        Image.fromarray(mask.astype("uint8") * 255).save(
            out / ("mask_" + side + ".png")
        )
    row = dict(
        id="isaac001",
        scene="lab_001_isaac",
        left="left.png",
        right="right.png",
        depth="z.npy",
        mask="mask_left.png",
        mask_right="mask_right.png",
        fx=width,
        baseline_m=baseline,
        renderer="Isaac Sim 5.1",
    )
    (out / "frames.jsonl").write_text(json.dumps(row) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--usd", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.usd.stat().st_size < 1000000:
        p.error("fetch lab_001.usd via git lfs first")
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "renderer": "PathTracing"})
    try:
        capture(app, args.usd, args.out)
    finally:
        app.close()
