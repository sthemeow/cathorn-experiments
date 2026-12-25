"""Assemble a static site from the checked-out UI and a private data directory."""

from pathlib import Path
from catalog_order import ordered
import json, sys, subprocess, shutil, hashlib

root = Path(__file__).resolve().parents[1]
data = Path(sys.argv[1]).resolve()
dest = Path(sys.argv[2]).resolve()
catalog = json.loads((data / "catalog.json").read_text())
if not catalog or len(set(e["id"] for e in catalog)) != len(catalog):
    raise ValueError("Empty catalog or duplicate experiment id")
if catalog != ordered(catalog):
    raise ValueError("Catalog must use descending experiment numbers, main before branches")
assets = {"catalog.json"}
for e in catalog:
    if e.get("viewer") == "servo":
        import csv, io, math
        servo_all = json.loads((data / "servo/data.json").read_text())
        if e["id"] not in servo_all:
            raise ValueError("Missing servo experiment payload: " + e["id"])
        sv = servo_all[e["id"]]
        req_keys = (
            "conclusion", "summary_detail", "limits", "timing",
            "metrics", "summary_rows", "kpis", "architecture",
            "steps", "io_spec", "physics_table", "figures",
            "regime_table", "csv_files", "record_headers", "records",
        )
        if not all(sv.get(k) for k in req_keys):
            raise ValueError("Incomplete servo method, conclusion or detailed records: " + e["id"])
        for srow in sv["summary_rows"]:
            if len(srow["values"]) != len(sv["metrics"]) or not all(math.isfinite(float(v)) for v in srow["values"]):
                raise ValueError("Invalid servo summary metric row: " + e["id"])
        assets.add("servo/data.json")
        for fig in sv["figures"]:
            if not fig.get("src", "").startswith("data:image/jpeg;base64,"):
                raise ValueError("Expected inline base64 JPEG figure in servo/data.json")
        for sc in sv.get("sensor_scenes", []):
            for vw in sc["views"]:
                if not vw.get("src", "").startswith("data:image/jpeg;base64,"):
                    raise ValueError("Expected inline base64 JPEG sensor view in servo/data.json")
        csv_names = {cf["filename"] for cf in sv["csv_files"]}
        for et in sv.get("extra_tables", []):
            if et.get("csv") and et["csv"] not in csv_names:
                raise ValueError("Missing extra_table CSV in csv_files: " + et["csv"])
        for cf in sv["csv_files"]:
            crows = list(csv.DictReader(io.StringIO(cf["content"])))
            if len(crows) != cf["expected_rows"]:
                raise ValueError(f"Row count mismatch in {cf['filename']}: {len(crows)} != {cf['expected_rows']}")
    if e.get("viewer") == "lab":
        import csv, io, math
        if e["id"] == "CV-006":
            assets.add("sweep/pair72.json")
        lab = json.loads((data / "sweep/batch.json").read_text())[e["id"]]
        if not all(lab.get(k) for k in ("steps","notes","conclusion","limits","timing","labels","csv")):
            raise ValueError("Missing method, interpretation, timing or detailed data")
        studies = list(csv.DictReader(io.StringIO(lab["csv"])))
        fields = ("id","method","eye")
        if len({tuple(x.get(h) for h in fields) for x in studies}) != len(studies):
            raise ValueError("Duplicate result")
        if set(x["method"] for x in studies) != set(lab["labels"]):
            raise ValueError("Method mismatch")
        by_id = {}
        for x in studies:
            if not all(math.isfinite(float(v)) for h,v in x.items() if h not in fields and v):
                raise ValueError("Non-finite metric")
            if not x.get("seconds_pair") or not (x.get("acc") or x.get("iou")):
                raise ValueError("Missing timing or result")
            by_id.setdefault(x["id"], []).append(x)
        if len(by_id) != 168:
            raise ValueError("Incomplete four-angle experiment")
        for group in {k.split("_")[0] for k in by_id}:
            src = json.loads((data / "sweep" / (group+".json")).read_text())
            if len(src)!=4:
                raise ValueError("Incomplete images")
            for k, view in src.items():
                masks = view[e["id"]]
                required = {m for m in lab["labels"] if m not in ("mixed","pair") or group=="s15b1050"}
                if {x["method"] for x in by_id[k]} != required:
                    raise ValueError("Missing method")
                for m in required:
                    eyes = {x.get("eye") for x in by_id[k] if x["method"]==m}
                    if eyes!=({"L","R"} if e["id"]=="CV-006" else {None}):
                        raise ValueError("Missing eye")
                    for suffix in ("E" if m=="raw" else "LR" if e["id"]=="CV-006" else "LRE"):
                        source = m
                        if m == "guard" and e["id"] == "CV-006":
                            row = next(x for x in by_id[k] if x["method"] == m and x["eye"] == suffix)
                            source = {"0": "dinotext", "1": "sam3_text_union"}[row["fallback"]]
                        if not masks[source+suffix].startswith("data:image/"):
                            raise ValueError("Missing preview")
    if e.get("viewer") == "real":
        import csv, io, statistics
        real = json.loads((data / "real/data.json").read_text())
        assets.add("real/data.json")
        last = [x for x in csv.DictReader(io.StringIO(real["csv"])) if x["step"] == "8" and x["mask"] != "reference"]
        t = real["seq"]["g35/all"]["fuse8"]
        errors = [float(x["error_mm"]) if x["error_mm"] else float("inf") for x in last]
        if len(last) != t["n"] or abs(statistics.median(errors) - t["med"]) > 0.02 or len(real["replay"]) != 20:
            raise ValueError("Real-photo summary does not match trials")
    if e.get("viewer") == "stress":
        import csv, io
        stress = json.loads((data / "stress/data.json").read_text())
        assets.add("stress/data.json")
        trials = list(csv.DictReader(io.StringIO(stress["csv"])))
        if len({(x["scene"], x["method"]) for x in trials}) != 800 or len(trials) != 800:
            raise ValueError("Incomplete stress trials")
        for m, t in stress["table"]["all"].items():
            if t["ok"] != sum(int(x["grasp"]) for x in trials if x["method"] == m):
                raise ValueError("Stress summary does not match trials: " + m)
    if e.get("viewer") == "robot":
        import csv, io
        robot = json.loads((data / "robot/data.json").read_text())
        assets.add("robot/data.json")
        trials = list(csv.DictReader(io.StringIO(robot["csv"])))
        if len({(x["condition"], x["scene"], x["method"]) for x in trials}) != len(trials):
            raise ValueError("Duplicate robot trial")
        if len(trials) != sum(t["n"] for t in robot["table"] + robot["noise"]) or not robot["steps"]:
            raise ValueError("Incomplete robot trials")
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
        assets.update(f"rimgrid/p{i}.json" for i in range(7))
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
if (root / "dashboard/summary.html").is_file():
    pages.add("summary.html")
    shutil.copyfile(root / "dashboard/summary.html", dest / "summary.html")
if any(e.get("viewer") == "servo" for e in catalog):
    pages.add("servo.html")
    shutil.copyfile(root / "dashboard/servo.html", dest / "servo.html")
if any(e.get("viewer") == "real" for e in catalog):
    pages.add("real.html")
    shutil.copyfile(root / "dashboard/real.html", dest / "real.html")
if any(e.get("viewer") == "stress" for e in catalog):
    pages.add("stress.html")
    shutil.copyfile(root / "dashboard/stress.html", dest / "stress.html")
if any(e.get("viewer") == "robot" for e in catalog):
    pages.add("robot.html")
    shutil.copyfile(root / "dashboard/robot.html", dest / "robot.html")
if any(e.get("viewer") == "lab" for e in catalog):
    pages.add("lab.html")
    shutil.copyfile(root / "dashboard/lab.html", dest / "lab.html")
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
if len(files) > 500:
    raise ValueError(f"{len(files)} files: the Raft Artifact copy holds at most 500, pages included")
print(rev, len(files), "files")
