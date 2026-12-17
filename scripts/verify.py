"""Compare a served site to a local release assembled from main."""

import hashlib, json, sys, urllib.request
from pathlib import Path

local = json.loads((Path(sys.argv[1]) / "release.json").read_text())


def get(path):
    with urllib.request.urlopen(sys.argv[2].rstrip("/") + "/" + path, timeout=20) as r:
        return r.read()


if json.loads(get("release.json")) != local:
    sys.exit("Wrong release manifest")
for name, sha in local["sha256"].items():
    if hashlib.sha256(get(name)).hexdigest() != sha:
        sys.exit("Content mismatch: " + name)
print("Verified", local["commit"], len(local["sha256"]))
