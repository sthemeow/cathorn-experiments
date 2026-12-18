"""Assemble a static site from the checked-out UI and a private data directory."""

from pathlib import Path
import json, sys, subprocess, shutil, hashlib

root = Path(__file__).resolve().parents[1]
data = Path(sys.argv[1]).resolve()
dest = Path(sys.argv[2]).resolve()
catalog = json.loads((data / "catalog.json").read_text())
if not catalog or len(set(e["id"] for e in catalog)) != len(catalog):
    raise ValueError("Empty catalog or duplicate experiment id")
assets = {"catalog.json"}
for e in catalog:
    if e.get("viewer") == "sweep":
        records = json.loads((data / "sweep/data.json").read_text())
        groups = {r["id"].split("_")[0] for r in records}
        if len(records) != 168 or len(groups) != 42:
            raise ValueError("Incomplete sweep")
        assets.update("sweep/" + g + ".json" for g in groups)
        assets.update("sweep/" + n for n in ("data.json","batch.json","depths.csv","masks.csv","performance.csv","segmentation.csv"))
    if e.get("viewer") == "grid":
        assets.update(f"grid/grid_{i:04}.json" for i in range(16))
        assets.update("grid/" + n for n in ("data.json","depths.csv","masks.csv"))
    if e.get("viewer") == "rimgrid":
        assets.update(f"rimgrid/p{i}.json" for i in range(21))
        assets.update("rimgrid/" + n for n in ("data.json","pairs.csv","objects.csv"))
    if e.get("viewer") == "size":
        assets.update(f"size/v{i}.json" for i in range(12))
        assets.add("size/performance.csv")
        assets.update("size/" + n for n in ("size.json","pairs.csv","objects.csv","summary.csv","by_spacing.csv","by_name.csv"))
    for row in e["rows"]:
        if len(e["metrics"]) != len(row["values"]):
            raise ValueError("Metric count mismatch")
    if "surface" in e:
        assets.update({"cup/summary.csv", "cup/per_run.csv"})
        for group in e["surface"].values():
            for run in group["rows"]:
                if not run["map"].startswith("data:image/png;base64,"):
                    raise ValueError("Expected inline PNG depth map")
    if e.get("viewer") == "rim":
        paths = {e["folder"] + "/" + name for name in ("runs.csv", "scenes.csv")}
        for run in e["runs"]:
            scene = e["scenes"][run["scene"]]
            for name in (scene["input_left"], scene["input_right"], run["overlay"]):
                if name:
                    paths.add(e["folder"] + "/" + name)
        if paths != set(e["assets"]):
            raise ValueError("Inconsistent rim review files")
        assets.update(paths)
    for sample in e.get("samples", []):
        if e.get("viewer") == "stereo":
            assets.add(sample["blob"])
            for pair in sample["pairs"]:
                assets.update(pair)
        else:
            assets.add(sample["image"])
for name in ("depths.csv", "masks.csv"):
    if (data / name).is_file():
        assets.add(name)
for a in assets:
    src = (data / a).resolve()
    if (
        not src.is_relative_to(data)
        or not src.is_file()
        or Path(a).is_absolute()
        or ".." in Path(a).parts
        or src.suffix.lower() not in {".png", ".jpg", ".webp", ".json", ".csv"}
    ):
        raise ValueError("Invalid or missing data file: " + a)
rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
dest.mkdir(parents=True, exist_ok=False)
shutil.copyfile(root / "dashboard/index.html", dest / "index.html")
for a in sorted(assets):
    (dest / a).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(data / a, dest / a)
pages = {"index.html"}
if "sweep/data.json" in assets:
    pages.add("sweep/index.html")
    shutil.copyfile(root / "dashboard/sweep/index.html",dest / "sweep/index.html")
if "grid/data.json" in assets:
    pages.add("grid/index.html")
    shutil.copyfile(root / "dashboard/grid/index.html",dest / "grid/index.html")
if "rimgrid/data.json" in assets:
    pages.add("rimgrid/index.html")
    shutil.copyfile(root / "dashboard/rimgrid/index.html", dest / "rimgrid/index.html")
if "size/size.json" in assets:
    pages.add("size/index.html")
    shutil.copyfile(root / "dashboard/size/index.html", dest / "size/index.html")
files = {
    a: hashlib.sha256((dest / a).read_bytes()).hexdigest()
    for a in sorted(assets | pages)
}
(dest / "release.json").write_text(
    json.dumps({"commit": rev, "sha256": files}, indent=2)
)
print(rev, len(files), "files")
