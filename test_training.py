"""Run python -m unittest -v test_training without model weights or dataset."""
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from configs.config import TrainConfig
from data import sequences as S
from data.tokenizer import UnifiedTokenizer
from team_batches import TASKS, TeamBatcher, normalize, prepare
from train_lm import validation


class Stub:
    def __init__(self, root=None):
        self.root = root

    def scenes(self, split):
        assert split in ("train", "validation")
        for i in range(3):
            yield dict(image=str(i), captions=[f"red {i}"], edit=dict(
                instruction="change to green", result=f"edit{i}"))

    def _image(self, split, name):
        return np.zeros((64, 64, 3), dtype=np.uint8)

    def example(self, task, split, max_text_len):
        assert split == "validation"
        return dict(text="He’s here.")


class Tests(unittest.TestCase):
    def setUp(self):
        self.tok = UnifiedTokenizer(512)
        self.ds = Stub()
        rows = list(self.ds.scenes("validation"))
        codes = {n: [i] * 64 for i, n in enumerate(["0", "1", "2", "edit0", "edit1", "edit2"])}
        self.data = {"validation": (rows, codes)}

    def batcher(self, cfg=None):
        return TeamBatcher(self.ds, self.data, "validation", self.tok, cfg or TrainConfig(), "cpu", 45)

    def test_text(self):
        self.assertEqual(normalize("“Café”—it’s…"), "\"Cafe\"-it's...")

    def test_mix_and_order_do_not_change_validation(self):
        a, b = self.batcher(), self.batcher(TrainConfig(task_mix={k:1 for k in TASKS}))
        b.sample_tasks(10)
        x = {k: a.batch([k]*5) for k in TASKS}
        for k in reversed(TASKS):
            for expected, actual in zip(x[k], b.batch([k]*5)):
                self.assertTrue(torch.equal(expected, actual))

    def test_target_regions_and_null(self):
        b = self.batcher(TrainConfig(cfg_drop_prob=1.0))
        for task in TASKS:
            ids, labels = b.example(task)
            self.assertEqual(len(ids), len(labels))
            self.assertEqual(labels[:2], [S.IGNORE]*2)
            self.assertEqual(sum(t >= self.tok.img_offset for t in labels),
                             64 if task in ("t2i", "i2i") else 0)
            if task == "t2i":
                self.assertEqual(ids[2], self.tok.null)
            if task == "i2i":
                self.assertTrue(all(x == S.IGNORE for x in labels[:-65]))
                self.assertGreaterEqual(labels[-2], self.tok.img_offset+3)

    def test_uniform_logits(self):
        class Uniform(torch.nn.Module):
            def forward(_, ids):
                return torch.zeros(*ids.shape, self.tok.vocab_size), None
        b = self.batcher()
        values = validation(Uniform(), self.tok, [b.batch([k]) for k in TASKS], TASKS)
        for v in values.values():
            self.assertAlmostEqual(v, math.log(self.tok.vocab_size), places=4)

    def test_full_validation(self):
        from eval.eval_training import fixed, score

        class Uniform(torch.nn.Module):
            def forward(_, ids):
                return torch.zeros(*ids.shape, self.tok.vocab_size), None

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "text").mkdir()
            for source in ("roc", "tiny"):
                (root / "text" / f"{source}-validation.jsonl").write_text('{"text":"hello"}')
            groups = fixed(Stub(root), self.tok, self.data)
            metrics, arrays = score(Uniform(), self.tok, groups, "cpu")
            self.assertEqual([len(arrays[k]) for k in TASKS], [2, 3, 3, 3])
            for v in metrics.values():
                self.assertAlmostEqual(v, math.log(self.tok.vocab_size), places=4)

    def test_cache_depends_on_manifest_and_vq(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ds = Stub(root)
            m = root / "SHA256SUMS"
            m.write_bytes(b"a")
            with patch("team_batches.encode_images", return_value=[[1]*64]*6) as f:
                def test(key):
                    return prepare(ds, SimpleNamespace(tokens_per_image=64, quantizer=SimpleNamespace(K=512)), "cpu", root, key)
                self.assertEqual(len(test("vq1")["train"][1]), 6)
                test("vq1")
                self.assertEqual(f.call_count, 2)
                test("vq2")
                m.write_bytes(b"b")
                test("vq2")
                self.assertEqual(f.call_count, 6)


if __name__ == "__main__":
    unittest.main()
