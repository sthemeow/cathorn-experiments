from pathlib import Path
import re, sys, shutil
from PIL import Image

dest = Path(sys.argv[2]) / "rgb"
dest.mkdir(parents=True, exist_ok=True)
for l in sorted(Path(sys.argv[1]).glob("*_left.png")):
    key = l.stem[:-5]
    assert re.fullmatch("[A-Za-z0-9]+_[0-9]+", key)
    for side in ["left", "right"]:
        p = l.with_name(key + "_" + side + ".png")
        with Image.open(p) as im:
            assert im.mode == "RGB"
        shutil.copyfile(p, dest / p.name)
print(len(list(dest.glob("*.png"))), "RGB files")
