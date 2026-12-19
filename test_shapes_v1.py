"""Offline regression tests. No shared ZIP or model weights needed."""

import random
import unittest
from collections import Counter

import numpy as np

from data import shapes
from data.shapes_v1 import HOLD, POS, SEED, attrs, create, position


class TestShapesV1(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(
            [position(x, y) for y in (21, 22, 43) for x in (21, 42, 43)], POS
        )
        self.assertEqual(position(22, 42), "center")

    def test_baseline(self):
        spec = shapes.ShapeSpec("red", "square", "left", 18, 32, 10)
        self.assertEqual(shapes.detect(shapes.render(spec)), ("red", "square", "left"))

    def test_seed_and_clean_edits(self):
        rng = random.Random(SEED)
        for count in (1, 2, 3):
            for _ in range(12):
                state = rng.getstate()
                row, files = shapes.generate_v1(rng, count)
                repeat = random.Random()
                repeat.setstate(state)
                duplicate, copies = shapes.generate_v1(repeat, count)
                self.assertEqual(row, duplicate)
                image = np.asarray(files[row["image"]])
                np.testing.assert_array_equal(image, copies[row["image"]])
                self.assertEqual(len(set(row["captions"])), 3)
                expected = Counter(map(attrs, row["objects"]))
                self.assertFalse(HOLD & expected.keys())
                self.assertEqual(shapes.detect(image, version="v1"), expected)
                edit = row["edit"]
                target = row["objects"][edit["target_id"] - 1]
                result = np.asarray(files[edit["result"]])
                changed = np.any(image != result, axis=2)
                np.testing.assert_array_equal(
                    changed, np.asarray(files[target["mask"]]) > 0
                )
                expected[attrs(target)] -= 1
                expected[edit["new_color"], target["shape"], target["position"]] += 1
                self.assertFalse(HOLD & expected.keys())
                self.assertEqual(shapes.detect(result, version="v1"), +expected)

    def test_holdout(self):
        rng = random.Random(SEED)
        for key in sorted(HOLD):
            row, files = create(rng, "sample", 3, False, key, set())
            self.assertIsNone(row["edit"])
            found = shapes.detect(files[row["image"]], version="v1")
            self.assertEqual(found[key], 1)
            self.assertEqual(found.keys() & HOLD, {key})

    def test_invalid(self):
        with self.assertRaises(ValueError):
            shapes.generate_v1(random.Random(SEED), 4)
        with self.assertRaises(ValueError):
            shapes.detect(np.zeros((64, 64, 3), dtype=np.uint8), version="v1")


if __name__ == "__main__":
    unittest.main()
