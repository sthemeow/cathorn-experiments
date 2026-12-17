import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from evaluate import compare, prepare, raster


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = r = Path(tmp.name)
        self.path = r / "frames.jsonl"
        self.row = dict(
            id="a",
            scene="lab1",
            left="l.png",
            right="r.png",
            mask="m.png",
            mask_right="mr.png",
            depth="z.npy",
            fx=100,
            baseline_m=0.05,
        )
        self.path.write_text(json.dumps(self.row) + "\n")
        z = np.ones((8, 32))
        np.save(r / "z.npy", z)
        for name, x in [("l", 10), ("r", 5)]:
            Image.new("RGB", (32, 8), "white").save(r / (name + ".png"))
            mask = np.zeros_like(z, dtype=np.uint8)
            mask[:, x : x + 8] = 255
            Image.fromarray(mask).save(r / ("m.png" if name == "l" else "mr.png"))
        for name in ["base", "test"]:
            (r / name).mkdir()
        np.save(r / "base/a.npy", z * 10)
        np.save(r / "test/a.npy", z * 5)

    def score(self):
        r = self.root
        return compare(self.path, r / "base", r / "test", r / "report")

    def test_geometry(self):
        self.assertEqual(prepare(self.path, self.root)["transparent_pixels"], 64)
        gray = raster(self.root / "gray/a/right.png", "RGB")
        self.assertEqual(gray[0, 5, 0], 127)
        self.assertEqual(gray[0, 13, 0], 255)
        s = self.score()
        self.assertEqual(s["all"]["pixels"], 8 * 27)
        self.assertEqual(s["transparent"]["bad3"]["delta"], -1)
        self.assertEqual(s["transparent"]["absrel"]["base"], 0.5)
        self.assertEqual(s["transparent"]["rmse_m"]["test"], 0)

    def test_invalid(self):
        np.save(self.root / "test/a.npy", np.full((8, 32), np.nan))
        s = self.score()["transparent"]
        self.assertEqual(s["bad3"]["test"], 1)
        self.assertIsNone(s["epe_px"])

    def test_duplicate(self):
        self.path.write_text(self.path.read_text() * 2)
        with self.assertRaises(ValueError):
            self.score()

    def test_missing(self):
        (self.root / "test/a.npy").unlink()
        with self.assertRaises(FileNotFoundError):
            self.score()

    def test_scene_weighting(self):
        with self.path.open("a") as f:
            for k in ("b", "c"):
                f.write(json.dumps(dict(self.row, id=k, scene="lab2")) + "\n")
                for arm in ["base", "test"]:
                    np.save(self.root / arm / (k + ".npy"), np.ones((8, 32)) * 5)
        s = self.score()["transparent"]["bad3"]
        self.assertEqual(s["delta"], -0.5)
        self.assertEqual(s["ci95"], [-1.0, 0.0])

    def test_pipeline_and_resume(self):
        from unittest.mock import patch
        import shutil
        from run import run

        def mock_infer(cmd, **kwargs):
            dst = Path(cmd[cmd.index("--out") + 1])
            if cmd[1].endswith("see.py"):
                shutil.copytree(dst.parent / "gray", dst)
                (dst / "a/see.json").write_text("{}")
            else:
                shutil.copytree(
                    self.root / ("test" if dst.name == "treated" else "base"), dst
                )

        out = self.root / "run"
        with patch("run.subprocess.run", side_effect=mock_infer) as infer:
            run(self.path, out, 42, False)
            self.assertEqual(infer.call_count, 4)
            self.assertIn("100.00%", (out / "report.html").read_text())
            run(self.path, out, 42, True)
            self.assertEqual(infer.call_count, 4)
            with self.assertRaises(ValueError):
                run(self.path, out, 43, True)
            self.path.write_text(self.path.read_text() + "\n")
            with self.assertRaises(ValueError):
                run(self.path, out, 42, True)
