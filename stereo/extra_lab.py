"""Two static placements on the actual LabUtopia lab_003 work surface."""

import argparse
import json
from pathlib import Path
import hashlib
import numpy as np
import lab
from lab import Usd, UsdGeom, UsdShade, mi, T, unit, diffuse

DEST = Path(__file__).resolve().parent / "extra"
SHA = "f18a82c8ffc1cea513fe5ac7c1cd32cf5f2dd3aef8d74eb941432e827fb76d09"
LAYOUTS = [
    {"beaker_5": (-0.137, -0.013), "conical_bottle04": (0.087, 0.054)},
    {
        "conical_bottle01": (-0.167, -0.068),
        "beaker_4": (0.148, -0.014),
        "conical_bottle03": (-0.003, 0.084),
        "beaker_2": (0.006, -0.097),
    },
]


def scene(k, seed):
    usd = DEST / "lab_003.usd"
    assert hashlib.sha256(usd.read_bytes()).hexdigest() == SHA
    s = Usd.Stage.Open(str(usd), load=Usd.Stage.LoadNone)
    assert UsdGeom.GetStageMetersPerUnit(s) == 1 and UsdGeom.GetStageUpAxis(s) == "Z"
    m = UsdGeom.Mesh(s.GetPrimAtPath("/World/table/surface/mesh"))
    v = np.array(m.GetPointsAttr().Get())
    assert len(v) == 8 and set(m.GetFaceVertexCountsAttr().Get()) == {4}
    # Reconstruct exact axis-aligned box with flat faces (avoid smoothing the edges).
    V = (np.c_[v, np.ones(len(v))] @ np.asarray(m.ComputeLocalToWorldTransform(0)))[
        :, :3
    ]
    lo, hi = V.min(0), V.max(0)
    assert np.all(np.isclose(V, lo) | np.isclose(V, hi))
    z = hi[2]
    items = dict(
        type="scene",
        sky=dict(type="constant", radiance=[0.41, 0.22][k]),
        integrator=dict(type="path", max_depth=20, rr_depth=8),
    )
    items["bench"] = dict(
        type="cube",
        to_world=T().translate((hi + lo) / 2).scale((hi - lo) / 2),
        bsdf=diffuse([[0.61, 0.60, 0.55], [0.055, 0.08, 0.11]][k]),
    )
    assert 0.705 < z < 0.72
    for i, (pos, scale, power) in enumerate(
        [
            ([0.38 - k * 0.7, -0.33, 1.61], [0.2, 0.3, 1], 5),
            ([-0.69 + k * 1.38, -0.27, 1.35], [0.048, 0.29, 1], 7),
        ]
    ):
        items[f"light{i}"] = dict(
            type="rectangle",
            emitter=dict(type="area", radiance=power),
            to_world=T()
            .look_at(origin=pos, target=[0, 0, 0.82], up=[0, 1, 0])
            .scale(scale),
        )
    rng = np.random.default_rng(seed)
    color = np.array([[0.79, 0.64, 0.49], [0.07, 0.26, 0.36]][k])
    texture = np.full((180, 480, 3), color, dtype="f")
    if k:
        texture[:, ::10] = [0.5, 0.58, 0.65]
        texture[::10, :] = [0.5, 0.58, 0.65]
    else:
        for i in range(0, 480, 22):
            texture[:, i : i + int(rng.integers(3, 12))] *= rng.uniform(0.35, 0.8)
    items["wall"] = dict(
        type="rectangle",
        to_world=T()
        .translate([0, 0.45, z + 0.5])
        .rotate([1, 0, 0], 90)
        .scale([1.24, 0.5, 1]),
        bsdf=dict(
            type="diffuse",
            reflectance=dict(type="bitmap", bitmap=mi.Bitmap(texture), raw=True),
        ),
    )
    if k:
        for i in range(-6, 7):
            items["line" + str(i)] = dict(
                type="rectangle",
                to_world=T()
                .translate([0, 0.07 * i, z + 0.00002])
                .scale([0.66, 0.0009, 1]),
                bsdf=diffuse([0.35, 0.43, 0.4]),
            )
    lab.OBJECTS = list(LAYOUTS[k])
    for name, (x, y) in LAYOUTS[k].items():
        prim = s.GetPrimAtPath("/World/" + name + "/mesh")
        assert (
            "Glass"
            in UsdShade.MaterialBindingAPI(prim)
            .ComputeBoundMaterial()[0]
            .GetPrim()
            .GetName()
        )
        items[name], _ = lab.load_mesh(
            prim, dict(type="dielectric", int_ior=1.5), [x, y, z + 0.0002]
        )
    return mi.load_dict(items), z


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--spp", type=int, default=96)
    a = p.parse_args()
    a.width, a.height, a.fx, a.baseline = 640, 384, 650, 0.055
    a.out.mkdir(exist_ok=True, parents=True)
    rows = []
    for k, letter in enumerate("ab"):
        seed = 841 + k * 100
        sc, z = scene(k, seed)
        for i, deg in enumerate([[-32, -13, 7, 26], [-29, -9, 14, 33]][k]):
            key = f"lab003{letter}_{i:04d}"
            ang = np.radians(deg)
            r = [0.582, 0.705][k]
            center = np.array(
                [r * np.sin(ang), -r * np.cos(ang), z + [0.276, 0.345][k]]
            )
            forward = unit(np.array([0.0, 0.0, z + 0.105]) - center)
            right = unit(np.cross(forward, [0, 0, 1]))
            row = dict(
                id=key,
                scene="lab_003_mitsuba_" + letter,
                fx=a.fx,
                baseline_m=a.baseline,
                width=a.width,
                height=a.height,
                spp=a.spp,
                seed=seed,
                center_m=center.tolist(),
                forward=forward.tolist(),
            )
            for j, (side, label) in enumerate(
                [("left", "mask"), ("right", "mask_right")]
            ):
                origin = center + (j - 0.5) * right * a.baseline
                rgb, mask, d = lab.capture(
                    sc, origin, forward, right, a, seed + 2 * i + j
                )
                for field, im in [(side, rgb), (label, mask)]:
                    row[field] = key + "_" + field + ".png"
                    im.save(a.out / row[field])
                if j == 0:
                    row["depth"] = key + "_depth.npy"
                    np.save(a.out / row["depth"], d)
            rows.append(json.dumps(row))
            print(key, flush=True)
    (a.out / "frames.jsonl").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
