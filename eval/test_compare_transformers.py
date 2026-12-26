"""Small CPU tests for ticket 13. No dataset or checkpoint required."""
import contextlib
import io
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

import train_lm
from common import build_lm
from configs.config import LMConfig, VQConfig
from eval.compare_transformers import decode, diagnostics, select_examples


class Examples(unittest.TestCase):
    def test_fixed_validation_only(self):
        class Stub:
            def scenes(self, split, edits_only):
                assert split == "validation" and edits_only
                for n in (1, 1, 3, 2, 3, 2):
                    yield {"object_count": n, "id": n}

            def get(self, key, masks):
                assert masks
                return key

        self.assertEqual(select_examples(Stub(), 1), [1, 3, 2])
        with self.assertRaises(ValueError):
            select_examples(Stub(), 3)

    def test_edit_mask_and_caption(self):
        source = np.zeros((2, 2, 3), dtype=np.uint8)
        target = source.copy()
        target[0] = 200
        row = dict(image=source, target=target, masks={"a": np.array([[1, 1], [0, 0]])},
                   id="a", edit=dict(target_id="a", instruction="recolor"),
                   captions=["correct"], object_count=1)
        edited = target.copy()
        edited[0] = 198
        edited[1] = 4
        result = diagnostics(row, edited, "correct")
        self.assertEqual((result["inside"], result["outside"], result["before"]), (2, 4, 200))
        self.assertEqual((result["exact"], result["improved"]), (1, 1))
        self.assertEqual(diagnostics(row, source, "wrong")["improved"], 0)

    def test_non_default_model(self):
        cfg = LMConfig(lm_hidden_dim=192, lm_n_blocks=3, lm_inter_dim=512)
        model, tok = build_lm(VQConfig(), cfg)
        logits, _ = model(torch.tensor([[tok.bos, tok.t2t]]))
        self.assertEqual(tuple(logits.shape), (1, 2, tok.vocab_size))
        self.assertEqual(decode(tok, tok.encode_text("Hi") + [tok.eos, tok.pad]), "Hi")

    def test_invalid_arguments(self):
        for arg, value in [("--blocks", "0"), ("--hidden_dim", "248"), ("--inter_dim", "-5")]:
            with self.subTest(arg=arg), patch.object(sys, "argv", ["train_lm.py", arg, value]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
                    train_lm.main()
                self.assertEqual(e.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
