"""Reproduce shared v1 RGB scenes, masks and fixed evaluation lists."""

import hashlib
import io
import json
import math
import random
import sys
import zipfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, __version__

SEED = 20261216
MIN_SIZE, MAX_SIZE = 18, 24
RGB = {
    "red": (220, 45, 55),
    "blue": (38, 94, 218),
    "green": (38, 158, 78),
    "yellow": (238, 190, 35),
    "orange": (240, 120, 34),
    "purple": (147, 65, 187),
    "pink": (245, 145, 190),
    "black": (0, 0, 0),
}
SHAPES = ["circle", "square", "triangle", "heart", "rectangle"]
POS = [
    "top left",
    "top",
    "top right",
    "left",
    "center",
    "right",
    "bottom left",
    "bottom",
    "bottom right",
]
HOLD = {
    ("pink", "triangle", "top left"),
    ("green", "heart", "bottom right"),
    ("blue", "rectangle", "center"),
}


def position(x, y):
    return POS[3 * ((y >= 22) + (y >= 43)) + (x >= 22) + (x >= 43)]


def attrs(o):
    return o["color"], o["shape"], o["position"]


def phrase(p):
    return (
        ("at" if p in ("top", "bottom") else "on" if p in ("left", "right") else "in")
        + " the "
        + p
    )


def join(items):
    if len(items) == 1:
        return items[0]
    return (
        ", ".join(items[:-1]) + ", and " if len(items) == 3 else items[0] + " and "
    ) + items[-1]


def captions(objects):
    pairs = [
        (("an " if c == "orange" else "a ") + c + " " + s, phrase(p))
        for c, s, p in map(attrs, objects)
    ]
    return [
        join([a + " " + b for a, b in pairs]).capitalize() + ".",
        " ".join(b.capitalize() + " is " + a + "." for a, b in pairs),
        join([a + " is " + b for a, b in reversed(pairs)]).capitalize() + ".",
    ]


def components(pixels):
    while pixels:
        stack = [pixels.pop()]
        for x, y in stack:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    q = x + dx, y + dy
                    if q in pixels:
                        pixels.remove(q)
                        stack.append(q)
        yield stack


def connected(im):
    pts = max(
        components(
            {(i % im.width, i // im.width) for i, v in enumerate(im.tobytes()) if v}
        ),
        key=len,
    )
    out = Image.new("L", im.size)
    ImageDraw.Draw(out).point(pts, fill=255)
    return out.crop(out.getbbox())


@lru_cache(None)
def tile(s, n, angle, short=None):
    # Sample a continuous silhouette on a pixel grid before cropping.
    if angle:
        base = tile(s, n, 0, short)
        rotated = base.rotate(-angle, expand=True)
        return connected(rotated)
    y, x = np.mgrid[-16:17, -16:17].astype(float)
    x += 0.5 * (n % 2 == 0)
    y += 0.5 * ((short or n) % 2 == 0)
    u, v = x * 2 / n, y * 2 / n
    if s == "circle":
        m = u * u + v * v <= 1
    elif s in ("square", "rectangle"):
        m = (abs(u) < 1) & (abs(v) < (short or n) / n)
    elif s == "triangle":
        m = (abs(u) * 2 <= v + 1) & (v < 1)
    elif s == "heart":
        a, b = u * 1.14, 0.21 - v * 1.035
        m = (a * a + b * b - 1) ** 3 <= a * a * b**3
    else:
        raise ValueError(f"Unsupported shape: {s}")
    im = Image.fromarray(m.astype("uint8") * 255)
    im = im.crop(im.getbbox())
    return connected(im.resize((n, short or n), Image.Resampling.NEAREST))


def scene(r, k, forced):
    objects = []
    canvas = Image.new("RGB", (64, 64), "white")
    blocked = Image.new("L", (64, 64))
    for i in range(k):
        for attempt in range(120):
            if forced and i == 0:
                c, s, p = forced
            else:
                c, s = r.choice(list(RGB)), r.choice(SHAPES)
            n = r.randint(MIN_SIZE, MAX_SIZE)
            a = r.randint(-15, 15) if s != "circle" and r.random() < 0.5 else 0
            h = (
                r.randint(math.ceil(0.6 * n), int(0.75 * n))
                if s == "rectangle"
                else None
            )
            im = tile(s, n, a, h)
            w, height = im.size
            left, top = r.randint(0, 64 - w), r.randint(0, 64 - height)
            x, y = left + w // 2, top + height // 2
            pos = position(x, y)
            if forced and i == 0:
                if pos != p:
                    continue
            elif (c, s, pos) in HOLD:
                continue
            if blocked.crop((left, top, left + w, top + height)).getbbox():
                continue
            mask = Image.new("L", (64, 64))
            mask.paste(im, (left, top))
            canvas.paste(RGB[c], mask=mask)
            blocked.paste(255, (left - 1, top - 1, left + w + 1, top + height + 1))
            obj = {
                "color": c,
                "shape": s,
                "position": pos,
                "x": x,
                "y": y,
                "size": n,
                "angle": a,
            }
            if h:
                obj["short_side"] = h
            objects.append((obj, mask))
            break
        else:
            return
    objects.sort(
        key=lambda pair: (
            POS.index(pair[0]["position"]) // 3,
            pair[0]["x"],
            pair[0]["y"],
        )
    )
    return canvas, objects


def create(r, name, k, edit, forced, seen):
    if k not in (1, 2, 3) or (forced is not None and forced not in HOLD):
        raise ValueError("Invalid v1 scene request")
    while True:
        pair = scene(r, k, forced)
        if not pair:
            continue
        img, parts = pair
        objects = [o for o, m in parts]
        files = {"images/" + name + ".png": img}
        for i, (o, m) in enumerate(parts, 1):
            o.update(id=i, mask=f"masks/{name}-{i}.png")
            files[o["mask"]] = m
        record = {
            "id": name,
            "image": next(iter(files)),
            "object_count": k,
            "objects": objects,
            "captions": captions(objects),
            "edit": None,
        }
        if edit:
            choices = [
                (o, m)
                for o, m in parts
                if sum(attrs(b) == attrs(o) for b in objects) == 1
            ]
            if not choices:
                continue
            o, mask = r.choice(choices)
            c, s, p = attrs(o)
            new = r.choice([a for a in RGB if a != c and (a, s, p) not in HOLD])
            desc = c + " " + s
            if sum(attrs(b)[:2] == (c, s) for b in objects) > 1:
                desc += " " + phrase(p)
            path = "edited/" + name + ".png"
            result = img.copy()
            result.paste(RGB[new], mask=mask)
            assert np.array_equal(
                np.any(np.asarray(result) != np.asarray(img), axis=2),
                np.asarray(mask) > 0,
            )
            files[path] = result
            record["edit"] = {
                "target_id": o["id"],
                "new_color": new,
                "instruction": f"Change the {desc} to {new}.",
                "result": path,
            }
        keys = {
            hashlib.sha256(im.tobytes()).digest()
            for im in files.values()
            if im.mode == "RGB"
        }
        if keys & seen:
            continue
        seen.update(keys)
        return record, files


def write(z, path, im):
    buf = io.BytesIO()
    im.save(buf, "PNG", compress_level=2)
    z.writestr(zipfile.ZipInfo(path), buf.getvalue())


def build(root):
    root = Path(root)
    root.mkdir(exist_ok=False)
    r = random.Random(SEED)
    seen = set()
    stats = {}
    fixed = {"vq_i2t": [], "i2i": [], "held_out": [], "t2i": []}
    preview = Image.new("RGB", (680, 6 * 104), "#eef1f5")
    draw = ImageDraw.Draw(preview)
    for split, total, edits in [
        ("train", 50000, 30000),
        ("validation", 500, 300),
        ("test", 100, 30),
    ]:
        plan = []
        for k, q in enumerate([3, 5, 2], 1):
            plan.extend((k, i < edits * q // 10) for i in range(total * q // 10))
        r.shuffle(plan)
        counts = {
            key: Counter()
            for key in [
                "objects",
                "edits",
                "color",
                "shape",
                "position",
                "size1",
                "size2",
                "size3",
                "new_color",
            ]
        }
        longest = 0
        selected = Counter()
        with (
            zipfile.ZipFile(root / (split + ".zip"), "x") as z,
            (root / (split + ".jsonl")).open("w", encoding="utf8") as f,
        ):
            for i, (k, edit) in enumerate(plan, 1):
                name = f"{split}-{i:05}"
                forced = (
                    sorted(HOLD)[(i - 1) % 3] if split == "test" and i <= 15 else None
                )
                rec, files = create(r, name, k, edit, forced, seen)
                for key, im in files.items():
                    write(z, key, im)
                counts["objects"][k] += 1
                for o in rec["objects"]:
                    for key in ["color", "shape", "position"]:
                        counts[key][o[key]] += 1
                    counts["size" + str(k)][o["size"]] += 1
                longest = max(longest, *map(len, rec["captions"]))
                if edit:
                    counts["edits"][k] += 1
                    counts["new_color"][rec["edit"]["new_color"]] += 1
                if split == "validation" and selected[k] < [0, 30, 50, 20][k]:
                    fixed["vq_i2t"].append(name)
                    selected[k] += 1
                if split == "test":
                    if forced:
                        fixed["held_out"].append(name)
                    if edit:
                        fixed["i2i"].append(name)
                    std = rec["captions"][0]
                    fixed["t2i"].append(
                        {
                            "id": name,
                            "seed": SEED,
                            "standard": std,
                            "unseen": "Place " + std.lower(),
                        }
                    )
                    if edit and selected[k] < 2:
                        y = ((k - 1) * 2 + selected[k]) * 104
                        selected[k] += 1
                        for j, key in enumerate([rec["image"], rec["edit"]["result"]]):
                            preview.paste(
                                files[key].resize((96, 96), Image.Resampling.NEAREST),
                                (4 + j * 100, y + 4),
                            )
                        draw.text((212, y + 12), name, fill="#406080")
                        import textwrap

                        draw.multiline_text(
                            (212, y + 33), textwrap.fill(std, 76), fill="black"
                        )
                        draw.text(
                            (212, y + 77), rec["edit"]["instruction"], fill="#005f53"
                        )
                print(json.dumps(rec, separators=(",", ":")), file=f)
                if i % 5000 == 0:
                    print(split, i, flush=True)
        stats[split] = dict(**counts, max_caption_chars=longest)
    preview.save(root / "preview.png")
    for key, data in [
        ("evaluation", fixed),
        ("stats", stats),
        (
            "settings",
            {
                "seed": SEED,
                "size_range_px": [MIN_SIZE, MAX_SIZE],
                "palette": RGB,
                "shapes": SHAPES,
                "holdout": sorted(HOLD),
                "templates": "v1",
                "pillow": __version__,
                "numpy": np.__version__,
                "python": sys.version,
            },
        ),
    ]:
        (root / (key + ".json")).write_text(json.dumps(data, indent=2), encoding="utf8")


@lru_cache(maxsize=1)
def _templates():
    templates = {}
    for s in SHAPES:
        for n in range(MIN_SIZE, MAX_SIZE + 1):
            for h in (
                range(math.ceil(0.6 * n), int(0.75 * n) + 1)
                if s == "rectangle"
                else [None]
            ):
                assert max(tile(s, n, 0, h).size) == n
                for a in [0] if s == "circle" else range(-15, 16):
                    m = tile(s, n, a, h)
                    if templates.setdefault((m.size, m.tobytes()), s) != s:
                        raise ValueError("Ambiguous shape")

    return templates


def detect(img):
    """Exact v1 reference PNGs only. Count objects including repeated attributes."""
    a = np.asarray(img)
    if a.shape != (64, 64, 3) or a.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB (64,64,3)")
    templates = _templates()
    palette = {tuple(v): k for k, v in RGB.items()}
    ys, xs = np.nonzero(np.any(a != 255, axis=2))
    result = Counter()
    for pts in components(set(zip(xs.tolist(), ys.tolist()))):
        x, y = zip(*pts)
        pixels = a[y, x]
        color = palette.get(tuple(pixels[0]))
        if color is None or not np.all(pixels == pixels[0]):
            raise ValueError("Unknown or non-uniform fill")
        left, top = min(x), min(y)
        right, bottom = max(x) + 1, max(y) + 1
        mask = Image.new("L", (64, 64))
        ImageDraw.Draw(mask).point(pts, fill=255)
        m = mask.crop((left, top, right, bottom))
        shape = templates.get((m.size, m.tobytes()))
        if not shape:
            raise ValueError("Unknown silhouette")
        result[color, shape, position((left + right) // 2, (top + bottom) // 2)] += 1
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Create v1 visual files in a new directory"
    )
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
