"""Fast tests for paired multi-object generation. No weights or GPU required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from data.tokenizer import UnifiedTokenizer
from eval.t2i_v1 import batches, draw, score, summarize, write_csv, CFG, TEMPS
from eval.t2i_v1_summary import collect, summarize as aggregate


class TestV1(unittest.TestCase):
    def test_unequal_object_counts(self):
        row = dict(id="example", objects=[dict(color="red", shape="circle", position="left")])
        red = ("red", "circle", "left")
        with patch("eval.t2i_v1.detect_generated", side_effect=[[], [red, red], [red]]):
            scores = [score(row, None) for _ in range(3)]
        self.assertEqual([r["exact"] for r in scores], [0, 0, 1])
        self.assertEqual([r["color"] for r in scores], [0, 0.5, 1])
        self.assertEqual([r["missing"] for r in scores], [1, 0, 0])
        self.assertEqual([r["extra"] for r in scores], [0, 1, 0])
        self.assertEqual([x["objects"] for x in summarize(scores)], [0, 1])

    def test_random_streams_and_variable_lengths(self):
        class Model:
            def generate(self, x, length, **kwargs):
                return torch.randint(106, 618, (len(x), length))

        class VQ:
            tokens_per_image = 64

            def decode(self, codes):
                return codes.float().view(-1, 1, 8, 8) / 256 - 1

        rows = [dict(captions=[c]) for c in ("a", "bbb", "c", "d", "e")]
        tok = UnifiedTokenizer(512)
        parts = list(batches(rows, tok, 2))
        self.assertEqual([len(group) for _, _, group in parts], [2, 2, 1])
        nets = (VQ(), Model(), tok, "cpu")
        a = draw(rows, parts, nets, 42, 0.5, 1)
        b = draw(rows, parts, nets, 42, 1.2, 7.5)
        c = draw(rows, parts, nets, 123, 0.5, 1)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        self.assertFalse(np.array_equal(a[0], a[3]))

    def test_pairing_and_aggregation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folders = [Path(tmp) / s for s in ("one", "two")]
            for i, p in enumerate(folders):
                p.mkdir()
                meta = dict(split="validation", seeds=[7], batch_size=4,
                            hashes=dict(lm=str(i), vq="v", dataset="d"),
                            prompts=[dict(id="a", expected=[1])])
                (p / "inputs.json").write_text(json.dumps(meta))
                for ti, t in enumerate(TEMPS):
                    for ci, c in enumerate(CFG):
                        r = dict(id="a", seed=7, temperature=t, cfg=c, objects=1, exact=i,
                                 count=1, color=i, shape=1, position=1, missing=0, extra=0, empty=0)
                        write_csv(p / f"scores_{ti}_{ci}.csv", [r])
            _, counts, values = collect(folders)
            result = aggregate(counts, values)
            self.assertEqual(len(result), 32)
            self.assertEqual(result[0]["exact"], 0.5)
            self.assertEqual(result[0]["wrong_attributes"], 0.5)
            with self.assertRaises(ValueError):
                collect([folders[0]] * 2)
            meta["seeds"] = [9]
            (folders[1] / "inputs.json").write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                collect(folders)


if __name__ == "__main__":
    unittest.main()
