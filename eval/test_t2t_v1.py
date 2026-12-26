"""CPU-only tests. No shared dataset, weights or network required."""
import argparse
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from configs.config import TrainConfig
from data.tokenizer import UnifiedTokenizer
from eval.eval_t2t import audit_prompts, checked_log, evaluate_v1
from eval.t2t_control import paired
from eval.v1 import digest
from team_batches import TeamBatcher


class Ticket20(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tok = UnifiedTokenizer(512)
        self.prompts = ["A red cat"]
        self.row = {"captions": ["A blue circle."], "edit": {"instruction": "Make it red."}}
        self.ds = SimpleNamespace(root=self.root, fixed=lambda _: self.prompts,
                                  scenes=lambda split: [self.row] if split == "train" else [])
        (self.root / "text").mkdir()
        for src in ("roc", "tiny"):
            (self.root / "text" / f"{src}-train.jsonl").write_text(
                json.dumps({"text": "A little dog sat outside."}), encoding="utf8")

    def test_prompt_not_seen(self):
        audit = audit_prompts(self.ds, self.tok)
        self.assertEqual(audit["stories"], {"roc": 1, "tiny": 1})
        self.assertEqual(audit["matches"], 0)

    def test_normalized_substring(self):
        (self.root / "text" / "tiny-train.jsonl").write_text(
            json.dumps({"text": "Mia found a RÉD cat in the garden."}), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "tiny"):
            audit_prompts(self.ds, self.tok)

    def test_prompt_in_caption_or_edit(self):
        for p in ("Blue circle", "make it red"):
            self.prompts[:] = [p]
            with self.assertRaisesRegex(ValueError, "training data"):
                audit_prompts(self.ds, self.tok)

    def test_invalid_prompts(self):
        for ps in ([], [""], ["Hi", "hi"], ["Hi🌱"]):
            self.prompts[:] = ps
            with self.assertRaises(ValueError):
                audit_prompts(self.ds, self.tok)

    def test_log(self):
        p = self.root / "log.json"
        start = dict(step=0, val_text_loss=5., val_image_loss=6., t2t=5.)
        end = dict(start, step=250)
        p.write_text(json.dumps([start, end]))
        self.assertEqual(checked_log(p)[-1], end)
        for rows in ([end], [start, start], [start, dict(end, t2t=float("nan"))]):
            p.write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                checked_log(p)

    def test_do_not_overwrite(self):
        with self.assertRaises(FileExistsError):
            evaluate_v1(argparse.Namespace(out=self.root))

    def test_log_matches_training_schedule(self):
        for name in ("vq.pt", "lm.pt"):
            (self.root / name).write_bytes(b"not a real model")
        (self.root / "lm_config.json").write_text(json.dumps({
            "vq_sha256": digest(self.root / "vq.pt"), "train": {"steps": 500, "eval_every": 250}
        }))
        log = self.root / "lm_log.json"
        log.write_text(json.dumps([dict(step=i, val_text_loss=2., val_image_loss=3., t2t=2.)
                                   for i in [0, 500]]))
        args = argparse.Namespace(out=self.root / "new", vq=self.root / "vq.pt",
                                  lm=self.root / "lm.pt", log=log, dataset=self.root)
        with self.assertRaisesRegex(ValueError, "Missing validation steps"):
            evaluate_v1(args)
        self.assertFalse(args.out.exists())

    def test_same_text_order(self):
        scene = dict(image="a", captions=["circle"], edit=dict(result="b", instruction="Make blue"))
        data = {"train": ([scene], {"a": [0], "b": [1]})}

        def make():
            rng = random.Random(42)
            ds = SimpleNamespace(example=lambda *a, **kw: {"text": str(rng.random())})
            return TeamBatcher(ds, data, "train", self.tok, TrainConfig(), "cpu", 42)

        mixed, control = make(), make()
        for _ in range(10):
            tasks = mixed.sample_tasks(64)
            n = control.sample_tasks(64).count("t2t")
            selected = [(k, mixed.example(k)) for k in tasks]
            self.assertEqual([x for k, x in selected if k == "t2t"],
                             [control.example("t2t") for _ in range(n)])

    def test_token_weighted_gap(self):
        a = np.array([[6., 2.], [2., 8.]])
        b = np.array([[4., 2.], [3., 8.]])
        self.assertAlmostEqual(paired(a, b)["gap"], .1)
        self.assertEqual(paired(a, b)["lower_mixed"], 1)
        with self.assertRaises(ValueError):
            paired(a, b[::-1])


if __name__ == "__main__":
    unittest.main()
