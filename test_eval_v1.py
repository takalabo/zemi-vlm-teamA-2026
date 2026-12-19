import random
import unittest

import numpy as np

from data.shapes import generate_v1
from data.shapes_v1 import SEED, attrs
from eval import v1_metrics as M


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        row, files = generate_v1(random.Random(SEED), 3)
        self.row = dict(
            row,
            image=np.array(files[row["image"]]),
            target=np.array(files[row["edit"]["result"]]),
            masks={o["id"]: np.array(files[o["mask"]]) for o in row["objects"]},
        )
        self.expected = list(map(attrs, row["objects"]))

    def test_reconstruction(self):
        a = self.row["image"]
        self.assertEqual(M.quality(a, a)["edge_f1"], 1)
        self.assertEqual(M.quality(a, a)["mse"], 0)
        self.assertGreater(M.quality(a, self.row["target"])["mse"], 0)
        self.assertEqual(M.codebook([0, 0, 1, 1], 4)["usage"], 0.5)
        self.assertAlmostEqual(M.codebook([0, 1], 4)["perplexity"], 2)

    def test_text(self):
        self.assertTrue(M.text_quality("It is over.", True)["sentence_eos"])
        self.assertFalse(M.text_quality("It is over.", False)["natural_eos"])
        self.assertEqual(M.text_quality("a b c a b c", True)["repeated_trigrams"], 1)

    def test_captions(self):
        for text in self.row["captions"]:
            self.assertTrue(M.attributes(self.expected, M.parse(text))["exact"])
        a = ("red", "circle", "left")
        b = ("blue", "square", "right")
        for p in [
            [],
            [a, a],
            [a, b, b],
            [("red", "circle", "right"), ("blue", "square", "left")],
        ]:
            self.assertFalse(M.attributes([a, b], p)["exact"])
        self.assertEqual(
            M.attributes([a, b], [a, ("green", "square", "right")])["color"], 0.5
        )
        self.assertEqual(M.attributes([a, b], [a, a, a, b])["position"], 0.5)
        self.assertTrue(M.attributes([a, a], [a, a])["exact"])

    def test_pixels(self):
        a = self.row["image"]
        noisy = np.clip(a.astype(float) + 4, 0, 255).astype("uint8")
        self.assertTrue(M.attributes(self.expected, M.detect_generated(noisy))["exact"])
        self.assertFalse(M.detect_generated(np.full_like(a, 255)))

    def test_mask_preservation(self):
        r = self.row
        self.assertTrue(M.edit_score(r, r["target"])["joint"])
        self.assertFalse(M.edit_score(r, r["image"])["edit"])
        corrupted = r["target"].copy()
        corrupted[(r["image"] == 255).all(-1)] = 0
        self.assertTrue(M.edit_score(r, corrupted)["edit"])
        self.assertFalse(M.edit_score(r, corrupted)["keep"])
        other = next(i for i in r["masks"] if i != r["edit"]["target_id"])
        corrupted = r["target"].copy()
        corrupted[r["masks"][other] > 0] = 255
        self.assertFalse(M.edit_score(r, corrupted)["joint"])


if __name__ == "__main__":
    unittest.main()
