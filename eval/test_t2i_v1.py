"""Fast tests for paired multi-object generation. No weights or GPU required."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from data import sequences as S
from data.tokenizer import UnifiedTokenizer
from eval.eval_t2i import arguments
from eval.t2i_v1 import (CFG, TEMPS, batches, draw, draw_fixed, fixed_inputs,
                         score, summarize, write_csv)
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

    def test_fixed_dataset(self):
        prompts = [dict(id=i, standard=text, unseen="Place " + text, seed=20261216)
                   for i, text in (("b", "a triangle"), ("a", "a black circle at the top"))]
        ds = Mock()
        ds.fixed.return_value = prompts
        ds.get.side_effect = lambda i: dict(id=i, captions=["other"])
        rows, seeds = fixed_inputs(ds, "standard", None)
        ds.fixed.assert_called_with("t2i")
        self.assertEqual(seeds, [20261216])
        self.assertEqual([r["id"] for r in rows], ["b", "a"])
        self.assertEqual([r["captions"] for r in rows], [[p["standard"]] for p in prompts])
        rows, _ = fixed_inputs(ds, "unseen", seeds)
        self.assertEqual([r["captions"] for r in rows], [[p["unseen"]] for p in prompts])
        for wrong in ([42], [20261216, 42]):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "requires seed"):
                fixed_inputs(ds, "standard", wrong)
        for bad in ([], [prompts[0]] * 2, [prompts[0], dict(prompts[1], seed=1)]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ds.fixed.return_value = bad
                fixed_inputs(ds, "standard", None)

    def test_fixed_resets_for_every_scene_and_condition(self):
        tok = UnifiedTokenizer(512)
        caps = ["a black circle at the top", "a triangle", "a black circle at the top"]
        rows = [dict(captions=[c]) for c in caps]
        vq, model = object(), object()
        events = []
        def generate(*args, **kwargs):
            events.append((args, kwargs))
            return [len(events)]
        with patch("eval.t2i_v1.seed_all", side_effect=events.append), \
             patch("eval.t2i_v1.gen_images", side_effect=generate):
            for t, c in ((0.5, 3.0), (1.2, 7.5)):
                events.clear()
                images = draw_fixed(rows, (vq, model, tok, "cpu"), 20261216, t, c)
                self.assertEqual(images, [2, 4, 6])
                for i, cap in enumerate(caps):
                    self.assertEqual(events[2*i], 20261216)
                    args, kwargs = events[2*i+1]
                    self.assertEqual(args, (model, tok, vq, S.t2i_prompt(tok, cap), 1, "cpu"))
                    self.assertEqual(kwargs, dict(temperature=t, cfg_scale=c,
                                                  uncond_ids=S.t2i_prompt(tok, None)))

    def test_cli_split_guards(self):
        cases = (["--split", "test"], ["--test_caption", "standard"],
                 ["--dataset", "d", "--test_caption", "unseen"], ["--seeds", "42", "42"])
        for flags in cases:
            with self.subTest(flags=flags), patch("sys.argv", ["run", *flags]), \
                 redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                arguments()
        with patch("sys.argv", ["run"]):
            self.assertEqual(arguments().seeds, [42])
        with patch("sys.argv", ["run", "--dataset", "d", "--split", "test"]):
            self.assertIsNone(arguments().seeds)
        with patch("sys.argv", ["run", "--dataset", "d", "--split", "test", "--test_caption", "unseen"]):
            self.assertEqual(arguments().test_caption, "unseen")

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
            for key, value in (("rng", "per_prompt"), ("caption_set", "unseen")):
                (folders[1] / "inputs.json").write_text(json.dumps(dict(meta, **{key: value})))
                with self.assertRaises(ValueError):
                    collect(folders)
            meta["seeds"] = [9]
            (folders[1] / "inputs.json").write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                collect(folders)


if __name__ == "__main__":
    unittest.main()
