"""Static LabUtopia USD port. See LAB.md for provenance and limitations."""
import argparse
import hashlib
import json
from pathlib import Path

import mitsuba as mi
import drjit as dr
import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdShade

mi.set_variant("llvm_ad_rgb")
T = mi.ScalarTransform4f
USD = Path(__file__).resolve().parent / ".lab/lab_001.usd"
SHA = "26212d40a78cd28f2bc3a38b2e06f05875b3096501c7d6dd5ccbe9a6e9019983"
OBJECTS = ["conical_bottle02", "graduated_cylinder_03", "conical_bottle03"]


def diffuse(color):
    return dict(type="diffuse", reflectance=dict(type="rgb", value=color))


def load_mesh(prim, bsdf, position=None):
    mesh = UsdGeom.Mesh(prim)
    points = np.array(mesh.GetPointsAttr().Get())
    vertices = (np.c_[points, np.ones(len(points))] @
                np.asarray(mesh.ComputeLocalToWorldTransform(0)))[:, :3]
    if position is not None:
        # Move asset from storage onto the bench, preserving scale and orientation.
        center = (vertices.min(0) + vertices.max(0)) / 2
        center[2] = vertices[:, 2].min()
        vertices += np.asarray(position) - center
    if not np.all(np.array(mesh.GetFaceVertexCountsAttr().Get()) == 3):
        raise ValueError("Expected triangular USD mesh")
    faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    props = mi.Properties()
    props["bsdf"] = mi.load_dict(bsdf)
    shape = mi.Mesh(prim.GetParent().GetName(), len(vertices), len(faces), props,
                    has_vertex_normals=True)
    params = mi.traverse(shape)
    params["vertex_positions"] = vertices.astype(np.float32).ravel()
    params["faces"] = faces.astype(np.uint32).ravel()
    params.update()
    shape.recompute_vertex_normals()
    return shape, vertices[:, 2].max()


def build_scene(seed):
    if hashlib.sha256(USD.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected LabUtopia scene hash")
    stage = Usd.Stage.Open(str(USD), load=Usd.Stage.LoadNone)
    if UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("Expected metres and Z-up")
    items = dict(type="scene", integrator=dict(type="path", max_depth=20, rr_depth=8),
                 sky=dict(type="constant", radiance=0.42))
    for key, pos, size, brightness in [
            ("ceiling", [.2, -.25, 1.7], [.45, .16, 1], 4),
            ("strip", [.65, .4, 1.25], [.06, .38, 1], 6)]:
        items[key] = dict(type="rectangle", emitter=dict(type="area", radiance=brightness),
                          to_world=T().look_at(origin=pos, target=[.25, 0, .86],
                                               up=[0, 1, 0]).scale(size))
    table = stage.GetPrimAtPath("/World/table")
    top = 0.
    for i, prim in enumerate(p for p in Usd.PrimRange(table) if p.IsA(UsdGeom.Mesh)):
        items[f"table{i}"], z = load_mesh(prim, diffuse([.05, .09, .14]))
        top = max(top, z)
    if not .77 < top < .78:
        raise ValueError("Unexpected bench height")
    # Textured work mat and upright chart give stereo cues behind the vessels.
    rng = np.random.default_rng(seed)
    for key, transform in [
            ("mat", T().translate([.25, 0, top+.0001]).scale([.76, .76, 1])),
            ("chart", T().translate([.25, .47, top+.4]).rotate([1, 0, 0], 90)
             .scale([.9, .4, 1]))]:
        palette = np.array([[.07,.17,.22],[.21,.42,.42],[.51,.61,.61],
                            [.7,.63,.46],[.67,.74,.72]], np.float32)
        texture = palette[rng.integers(0, len(palette), (48, 84))]
        items[key] = dict(type="rectangle", to_world=transform,
                          bsdf=dict(type="diffuse", reflectance=dict(
                              type="bitmap", bitmap=mi.Bitmap(texture), raw=True)))
    for name, (x, y) in zip(OBJECTS, positions):
        prim = stage.GetPrimAtPath(f"/World/{name}/mesh")
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        if "Glass" not in material.GetPrim().GetName():
            raise ValueError(f"Unexpected USD material for {name}")
        items[name], _ = load_mesh(prim, dict(type="dielectric", int_ior=1.5),
                                   [x, y, top+.0002])
    return mi.load_dict(items)


def unit(v):
    return v / np.linalg.norm(v)


def capture(scene, origin, forward, right, args, seed):
    w, h = args.width, args.height
    sensor = mi.load_dict(dict(
        type="perspective", fov_axis="x",
        fov=float(np.degrees(2*np.arctan(w/(2*args.fx)))),
        to_world=T().look_at(origin=origin, target=origin+forward, up=[0,0,1]),
        film=dict(type="hdrfilm", width=w, height=h, rfilter=dict(type="box"))))
    linear = np.asarray(mi.render(scene, sensor=sensor, spp=args.spp, seed=seed))
    rgb = Image.fromarray(np.uint8(255*np.clip(linear, 0, 1)**(1/2.2)))
    # Pixel-centre rays in Mitsuba's actual camera convention. The dot product
    # recovers optical-axis distance, independent of near-plane offset.
    y, x = np.mgrid[:h, :w]
    uv = mi.Point2f(((x.ravel()+.5)/w).astype("f"), ((y.ravel()+.5)/h).astype("f"))
    rays, _ = sensor.sample_ray(0, .5, uv, mi.Point2f(.5))
    if np.dot(np.asarray(rays.d)[:, w-1], right) < 0:
        raise ValueError("Unexpected image orientation")
    hit = scene.ray_intersect(rays)
    mask = np.zeros(w*h, dtype=np.uint8)
    for shape in scene.shapes():
        if shape.id() in OBJECTS:
            mask[np.asarray(hit.shape == shape)]=OBJECTS.index(shape.id())+1
    if mask.sum() < 100:
        raise ValueError(f"Missing glass geometry {[s.id() for s in scene.shapes()]}")
    z = np.asarray(dr.dot(hit.p-mi.Point3f(origin), mi.Vector3f(forward)))
    depth = np.where(np.asarray(hit.is_valid()), z, np.nan).reshape(h, w).astype("f")
    return rgb, Image.fromarray(mask.reshape(h,w).astype("uint8")), depth


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--frames", type=int, default=4)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--fx", type=float, default=650)
    p.add_argument("--baseline", type=float, default=.055)
    p.add_argument("--spp", type=int, default=96)
    p.add_argument("--seed", type=int, default=137)
    a = p.parse_args()
    if min(a.frames, a.width, a.height, a.fx, a.baseline, a.spp) <= 0:
        p.error("Frame count, resolution, fx, baseline and spp must be positive")
    a.out.mkdir(parents=True, exist_ok=True)
    global positions
    rand=np.random.default_rng(a.seed)
    assert not (a.out/"frames.jsonl").exists()
    import os,time
    spacings=list(map(float,os.environ.get('SPACINGS','30 55 80 105').split()))
    for i in range(96):
        distance=float(rand.uniform(.36,1.02));mm=80;angle=int(rand.integers(-42,43))
        positions=rand.permutation([[.12,rand.uniform(-.09,.09)],[.27,rand.uniform(-.09,.09)],[.42,rand.uniform(-.09,.09)]]).tolist()
        start=time.perf_counter()
        scene=build_scene(a.seed+i)
        key=f"random{i:02}"
        a.fx=500.
        a.baseline=mm/1000
        theta=np.radians(angle)
        forward=unit(np.array([-.63*np.sin(theta),.63*np.cos(theta),-.225]))
        center=np.array([.27,0,.895])-distance*forward
        right = unit(np.cross(forward, [0,0,1]))
        row = dict(id=key, scene="lab_001_mitsuba", fx=a.fx, baseline_m=a.baseline,
                   width=a.width, height=a.height, spp=a.spp, seed=a.seed+i,positions=positions,range_m=distance,
                   center_m=center.tolist(), forward=forward.tolist())
        for j, (side, label) in enumerate([("left","mask"), ("right","mask_right")]):
            origin = center + (j-.5)*right*a.baseline
            rgb, mask, depth = capture(scene, origin, forward, right, a, a.seed+i*2+j)
            for field, image in [(side, rgb), (label, mask)]:
                row[field] = f"{key}_{field}.png"
                image.save(a.out/row[field])
            if j==0:
                row["depth"] = f"{key}_depth.npy"
                np.save(a.out/row["depth"], depth)
        row.update(angle=angle,render_s=time.perf_counter()-start)
        with (a.out/'frames.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(key, flush=True)



if __name__ == "__main__":
    main()
