"""Run with python -m unittest eval.test_t2i (no checkpoints required)."""
import csv
import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from data.shapes import ShapeSpec, detect, parse_caption, render
from data.tokenizer import UnifiedTokenizer
from eval import eval_t2i as e
from eval import t2i_analysis
from eval.t2i_analysis import check_rows, paired_changes
from eval.t2i_calibration import examples


class EvaluationTests(unittest.TestCase):
    def test_axes_and_prompts(self):
        self.assertEqual(e.CFG_SCALES, [1.0, 3.0, 5.0, 7.5])
        self.assertEqual(e.TEMPS, [0.5, 0.8, 1.0, 1.2])
        caps = e.prompts("a green triangle on the right", 24)
        self.assertEqual(len(set(map(parse_caption, caps))), 24)
        self.assertEqual(caps[0], "a green triangle on the right")
        for cap in caps:
            c, s, p = parse_caption(cap)
            img = render(ShapeSpec(c, s, p, 18 if p == "left" else 46, 32, 10))
            self.assertEqual(detect(img), (c, s, p))

    def test_unsupported_captions(self):
        for cap in ("a circle", "a blue circle and a red square on the left"):
            with self.assertRaises(ValueError):
                e.prompts(cap, 1)
        with self.assertRaises(ValueError):
            e.prompts("a red circle on the left", 25)

    def test_error_types(self):
        target = ("red", "circle", "left")
        self.assertEqual(e.classify(None, target), ("undetected", (False, False, False)))
        self.assertEqual(e.classify(target, target), ("correct", (True, True, True)))
        self.assertEqual(e.classify(("yellow", "circle", "right"), target),
                         ("color+pos", (False, True, False)))

    def test_distance(self):
        x = np.random.default_rng(123).integers(0, 256, size=(8, 4, 4, 3), dtype=np.uint8)
        truth = np.mean([np.abs(a.astype(float) - b).mean() for a, b in combinations(x, 2)]) / 255
        self.assertAlmostEqual(e.pair_mae(x), truth)
        self.assertIsNone(e.pair_mae(x[:1]))
        self.assertEqual(e.pair_mae([x[0], x[0]]), 0)
        self.assertEqual(e.pair_mae([np.zeros_like(x[0]), np.full_like(x[0], 255)]), 1)

    def test_calibration_truth(self):
        specs = list(examples(20261216))
        self.assertEqual(len(specs), 288)
        for spec in specs:
            self.assertEqual(detect(render(spec)), (spec.color, spec.shape, spec.pos))

    def test_audit_rejects_missing_duplicate_and_bad_rates(self):
        row = dict(temperature=.5, cfg=1., prompt_id=0, caption="abc", seed=42,
                   sample=0, outcome="correct", color_ok=1, shape_ok=1, pos_ok=1)
        summary = e.summarize([row], [])
        info = dict(captions=["abc"], seeds=[42], temperatures=[.5], cfg_scales=[1.],
                    n_per_cell=1, metrics={"T=0.5,cfg=1.0": summary})
        self.assertEqual(len(check_rows(info, [row])), 1)
        for rows in ([], [row, row], [dict(row, seed=43)], [dict(row, pos_ok=0)]):
            with self.assertRaises(ValueError):
                check_rows(info, rows)

    def test_paired_design_and_denominator(self):
        args = SimpleNamespace(seeds=[7, 11], n_per_cell=2, save_samples=False)
        caps = e.prompts("a red circle on the left", 1)
        models = (None, None, UnifiedTokenizer(512), "cpu")
        # Encode a random marker so a missing reset is visible in the pixel hash.
        def fake(*a, **kw):
            img = render(ShapeSpec("red", "circle", "left", 16, 32, 10)).copy()
            img[0, 0] = torch.randint(235, 256, (3,)).numpy()
            return np.stack([img, np.full_like(img, 255)])

        with patch.object(e, "gen_images", side_effect=fake):
            _, a, summary = e.evaluate_cell(args, models, caps, .5, 1., None)
            _, b, _ = e.evaluate_cell(args, models, caps, 1.2, 7.5, None)
        self.assertEqual([x["pixel_sha256"] for x in a], [x["pixel_sha256"] for x in b])
        self.assertNotEqual(a[0]["pixel_sha256"], a[2]["pixel_sha256"])
        self.assertEqual(summary["n"], 4)
        for k in ("accuracy", "undetected", *e.ATTRS):
            self.assertEqual(summary[k], .5)

    def test_paired_changes_ignore_row_order(self):
        a = [dict(prompt_id=0, seed=42, sample=j, outcome=label)
             for j, label in enumerate(["correct", "shape", "shape", "color"])]
        b = [dict(a[j], outcome="correct" if j else "pos") for j in reversed(range(4))]
        groups = {(.5, 1.): a, (.5, 7.5): b, (1.2, 1.): a, (1.2, 7.5): b}
        delta = list(paired_changes(groups, dict(temperatures=[.5, 1.2], cfg_scales=[1., 7.5])))
        self.assertEqual((delta[0]["improved"], delta[0]["worsened"]), (3, 1))
        self.assertEqual([d["change_pp"] for d in delta], [50, 50, 0, 0])

    def test_cli_one_draw_and_audit(self):
        """Exercise the 16 cells, file formats and a damaged prediction without a real GPU."""
        models = (None, None, UnifiedTokenizer(512))
        image = render(ShapeSpec("red", "circle", "left", 16, 32, 10))
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            folder = Path(temp)
            dummy = folder / "mock.pt"
            dummy.write_bytes(b"placeholder")
            argv = ["eval.eval_t2i", "--vq", str(dummy), "--lm", str(dummy), "--out", temp,
                    "--n_per_cell", "1", "--n_captions", "1", "--save_samples"]
            with (patch("sys.argv", argv), patch.object(e, "load_all", return_value=models),
                  patch.object(e, "device", return_value="cpu"), patch.object(e, "seed_all"),
                  patch.object(e, "deterministic_inference"),
                  patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}),
                  patch.object(e, "gen_images", return_value=image[None])):
                e.main()
            with patch("sys.argv", ["eval.t2i_analysis", "--out", temp]):
                t2i_analysis.main()
            info = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(info["lm_sha256"], hashlib.sha256(dummy.read_bytes()).hexdigest())
            self.assertEqual(len(info["accuracy"]), 16)
            self.assertEqual(set(info["accuracy"].values()), {1.0})
            self.assertTrue(all(m["diversity"] is None for m in info["metrics"].values()))
            self.assertEqual(len(list((folder / "samples").glob("*.png"))), 16)
            for filename in ("grid.png", "heatmap.png", "conditions.csv", "table.md"):
                self.assertGreater((folder / filename).stat().st_size, 0)
            with (folder / "samples.csv").open(encoding="utf-8", newline="") as f:
                row = next(csv.DictReader(f))
            with self.assertRaisesRegex(ValueError, "Attribute mismatch"):
                t2i_analysis.audit_samples(folder, [dict(row, color_pred="green")])
            with self.assertRaisesRegex(ValueError, "Image checksum mismatch"):
                t2i_analysis.audit_samples(folder, [dict(row, pixel_sha256="0"*64)])


if __name__ == "__main__":
    unittest.main()
