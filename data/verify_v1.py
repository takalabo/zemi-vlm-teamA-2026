"""Full offline audit of v1 images, masks, instructions and split isolation."""

import argparse
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image, ImageChops

from dataset_reader_v1 import TeamData

from .shapes import detect
from .shapes_v1 import (
    HOLD,
    MAX_SIZE,
    MIN_SIZE,
    RGB,
    SEED,
    attrs,
    captions,
    phrase,
    tile,
)


def verify(root):
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification")
    settings = json.loads((root / "settings.json").read_bytes())
    assert settings["seed"] == SEED and set(map(tuple, settings["holdout"])) == HOLD
    held = Counter()
    selected = []
    prompts = []
    edits_seen = []

    seen = set()
    fixed = json.loads((root / "evaluation.json").read_text())
    # Pin all IDs, order, prompts and seeds independently of the generator.
    digest = hashlib.sha256(json.dumps(fixed, sort_keys=True).encode()).hexdigest()
    assert digest == "c7a1b27819ee2aacf2ca14c66e1b4a2a791e261439c6782bc1ea5750079f3ea2"
    assert len(set(fixed["vq_i2t"])) == 100
    assert len(fixed["i2i"]) == 30
    assert len(fixed["held_out"]) == 15
    for split, count, edits in [
        ("train", 50000, 30000),
        ("validation", 500, 300),
        ("test", 100, 30),
    ]:
        groups = Counter()
        edited = Counter()
        with (
            zipfile.ZipFile(root / (split + ".zip")) as z,
            (root / (split + ".jsonl")).open(encoding="utf8") as lines,
        ):

            def read(path, mode):
                im = Image.open(io.BytesIO(z.read(path)))
                assert im.mode == mode and im.size == (64, 64)
                im.load()
                if mode == "RGB":
                    key = hashlib.sha256(im.tobytes()).digest()
                    assert key not in seen
                    seen.add(key)
                return im

            for i, line in enumerate(lines, 1):
                rec = json.loads(line)
                name = rec["id"]
                assert name == f"{split}-{i:05}"
                objects = rec["objects"]
                k = len(objects)
                assert 1 <= k <= 3, name
                groups[k] += 1
                assert k == rec["object_count"] and rec["captions"] == captions(objects)
                assert len(set(rec["captions"])) == 3
                img = read(rec["image"], "RGB")
                expected = Counter(map(attrs, objects))
                assert detect(img, version="v1") == expected, name
                if split == "validation" and groups[k] <= [0, 30, 50, 20][k]:
                    selected.append(name)
                if split == "test":
                    std = rec["captions"][0]
                    prompts.append(
                        {
                            "id": name,
                            "seed": SEED,
                            "standard": std,
                            "unseen": "Place " + std.lower(),
                        }
                    )
                    if name in fixed["held_out"]:
                        key = sorted(HOLD)[(i - 1) % 3]
                        assert expected[key] == 1 and len(HOLD & expected.keys()) == 1
                        held[key] += 1
                    if rec["edit"]:
                        edits_seen.append(name)
                assert bool(HOLD & expected.keys()) == (name in fixed["held_out"])
                masks = []
                rebuilt = Image.new("RGB", (64, 64), "white")
                occupied = Image.new("L", (64, 64))

                for j, o in enumerate(objects, 1):
                    assert o["id"] == j
                    assert MIN_SIZE <= o["size"] <= MAX_SIZE
                    assert -15 <= o["angle"] <= 15
                    if o["shape"] == "circle":
                        assert o["angle"] == 0
                    if o["shape"] == "rectangle":
                        assert 0.6 * o["size"] <= o["short_side"] <= 0.75 * o["size"]
                    m = read(o["mask"], "L")
                    masks.append(m)
                    assert not ImageChops.multiply(m, occupied).getbbox()
                    occupied = ImageChops.lighter(occupied, m)
                    left, top, right, bottom = m.getbbox()
                    assert ((left + right) // 2, (top + bottom) // 2) == (
                        o["x"],
                        o["y"],
                    )
                    assert m.crop(m.getbbox()) == tile(
                        o["shape"], o["size"], o["angle"], o.get("short_side")
                    )
                    rebuilt.paste(RGB[o["color"]], mask=m)
                assert rebuilt.tobytes() == img.tobytes()
                e = rec["edit"]
                if split == "test":
                    assert bool(e) == (name in fixed["i2i"])
                if e:
                    edited[k] += 1
                    assert 1 <= e["target_id"] <= k, name
                    j = e["target_id"] - 1
                    c, s, p = attrs(objects[j])
                    new = e["new_color"]
                    assert c != new and expected[c, s, p] == 1
                    where = (
                        " " + phrase(p)
                        if sum(attrs(o)[:2] == (c, s) for o in objects) > 1
                        else ""
                    )
                    assert e["instruction"] == f"Change the {c} {s}{where} to {new}."
                    rebuilt.paste(RGB[new], mask=masks[j])
                    out = read(e["result"], "RGB")
                    assert out.tobytes() == rebuilt.tobytes()
                    expected[c, s, p] -= 1
                    expected[new, s, p] += 1
                    assert split == "test" or (new, s, p) not in HOLD
                    assert detect(out, version="v1") == +expected, name
                    if split != "test":
                        assert not (HOLD & (+expected).keys())
                if i % 10000 == 0:
                    print(i, flush=True)
            assert [groups[k] for k in (1, 2, 3)] == [
                count * q // 10 for q in (3, 5, 2)
            ]
            assert [edited[k] for k in (1, 2, 3)] == [
                edits * q // 10 for q in (3, 5, 2)
            ]
            print(split, groups, edited, flush=True)
    assert fixed == {
        "vq_i2t": selected,
        "i2i": edits_seen,
        "t2i": prompts,
        "held_out": [f"test-{i:05}" for i in range(1, 16)],
    }
    assert held == Counter({key: 5 for key in HOLD})
    print("Held out:", held)
    assert len(seen) == 80930
    print(f"Exact v1 detection: {len(seen)}/80930 unique RGB images (100%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "source",
        type=Path,
        help="Shared dataset_v1.zip or regenerated visual directory",
    )
    args = parser.parse_args()
    if (args.source / "settings.json").is_file():
        verify(args.source)
    else:
        with TeamData(args.source) as ds:
            verify(ds.root / "visual")
