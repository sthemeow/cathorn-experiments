"""Run the three arms serially so models never have to share GPU memory."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from evaluate import prepare, compare, frames, raster
from report import build

ROOT = Path(__file__).resolve().parent


def run(manifest, out, seed, resume):
    manifest, out = manifest.resolve(), out.resolve()
    out.mkdir(parents=True, exist_ok=resume)
    meta = out / "inputs.json"
    scripts = {
        s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest()
        for s in ("fs.py", "see.py", "evaluate.py", "run.py")
    }
    cfg = dict(manifest=str(manifest), seed=seed, scripts=scripts, **prepare(manifest))
    if not meta.exists() and any(out.iterdir()):
        raise ValueError("cannot resume a directory without inputs.json")
    if meta.exists() and json.loads(meta.read_text()) != cfg:
        raise ValueError(
            "input data, scripts or seed changed, use a fresh output directory"
        )
    meta.write_text(json.dumps(cfg, indent=2))

    prepare(manifest, out)
    keys = [
        json.loads(line)["id"]
        for line in manifest.read_text().splitlines()
        if line.strip()
    ]

    def step(name, env, script, dst, *options):
        cmd = [
            str(ROOT / env / "venv/bin/python"),
            str(ROOT / script),
            "--manifest",
            str(manifest),
            "--out",
            str(out / dst),
            *map(str, options),
        ]
        marker = out / (name + ".done")
        files = (
            [
                out / dst / key / view
                for key in keys
                for view in ("left.png", "right.png", "see.json")
            ]
            if name == "edit"
            else [out / dst / (key + ".npy") for key in keys]
        )
        if resume and marker.exists() and json.loads(marker.read_text())["cmd"] == cmd:
            if all(p.is_file() and p.stat().st_size for p in files):
                return
        marker.unlink(missing_ok=True)
        if name == "edit":
            (out / "treated.done").unlink(missing_ok=True)
        print("Running", name, flush=True)
        start = time.monotonic()
        subprocess.run(cmd, cwd=ROOT, check=True)
        marker.write_text(json.dumps(dict(cmd=cmd, seconds=time.monotonic() - start)))

    step("base", ".fs", "fs.py", "base")
    step("control", ".fs", "fs.py", "control", "--edited", out / "gray")
    compare(manifest, out / "base", out / "control", out / "gray_vs_base")
    step("edit", ".see", "see.py", "edited", "--seed", seed)
    for key, _, ims, *_ in frames(manifest):
        for side in ("left", "right"):
            if (
                raster(out / "edited" / key / (side + ".png"), "RGB").shape
                != ims[side].shape
            ):
                raise ValueError("edited image size mismatch: " + key)
    step("treated", ".fs", "fs.py", "treated", "--edited", out / "edited")
    compare(manifest, out / "base", out / "treated", out / "see_vs_base")
    compare(manifest, out / "control", out / "treated", out / "see_vs_gray")
    build(manifest, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    run(**vars(p.parse_args()))
