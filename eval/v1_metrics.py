"""Scoring for the shared v1 palette. No model or reference masks used for T2I."""

import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np
from PIL import Image, ImageFilter

from data.shapes_v1 import POS, RGB, SHAPES, components, position, tile

COLORS = np.array(list(RGB.values()), dtype=np.float32)
KEYS = ("color", "shape", "position")
POSITIONS = sorted(POS, key=len, reverse=True)


def vocab(words):
    return re.compile(r"\b(?:" + "|".join(words) + r")\b")


PATTERNS = [vocab(w) for w in (RGB, SHAPES, POSITIONS)]


def parse(text):
    """One object per clause, either position-first or color-first."""
    result = []
    for part in re.split(r"[,.;!?]|\band\b", " ".join(text.lower().split())):
        terms = [p.findall(part) for p in PATTERNS]
        for i in range(max(map(len, terms))):
            result.append(tuple(t[i] if i < len(t) else None for t in terms))
    return result


def attributes(expected, found):
    """Order independent, count extras as errors. Match whole objects first."""
    size = max(1, len(expected), len(found))
    missing = (None,) * 3
    # At most three references. DP over their subsets includes every extra prediction.
    refs = sorted(expected)
    predictions = sorted(found, key=lambda item: tuple(x or "" for x in item))
    states = {0: ((0, 0), [missing] * len(refs))}
    for candidate in predictions:
        updated = states.copy()
        for mask, ((exact, total), group) in states.items():
            for i, ref in enumerate(refs):
                if mask & (1 << i):
                    continue
                dst = mask | (1 << i)
                score = (
                    exact + int(ref == candidate),
                    total + sum(a == b for a, b in zip(ref, candidate)),
                )
                if dst not in updated or score > updated[dst][0]:
                    new = group.copy()
                    new[i] = candidate
                    updated[dst] = (score, new)
        states = updated
    best = max(states.values(), key=lambda item: item[0])[1]
    expected = refs
    hits = [sum(a[j] == b[j] for a, b in zip(expected, best)) for j in range(3)]
    return dict(
        exact=Counter(expected) == Counter(found),
        count=len(expected) == len(found),
        **{k: n / size for k, n in zip(KEYS, hits)},
        errors=[
            (k, a[j], b[j])
            for a, b in zip(expected, best)
            for j, k in enumerate(KEYS)
            if a[j] != b[j]
        ],
    )


def text_quality(text, eos):
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())
    grams = list(zip(words, words[1:], words[2:]))
    return {
        "words": len(words),
        "natural_eos": eos,
        "sentence_eos": eos and bool(re.search(r"""[.!?]["']?\s*$""", text)),
        "repeated_trigrams": len(grams) - len(set(grams)),
    }


def edges(a):
    out = np.zeros(a.shape[:2], bool)
    for axis in (0, 1):
        step = np.abs(np.diff(a.astype(float), axis=axis)).max(-1) >= 32
        out |= np.concatenate([step, np.zeros_like(step.take([0], axis=axis))], axis)
        out |= np.concatenate([np.zeros_like(step.take([0], axis=axis)), step], axis)
    return out


def expand(mask):
    return (
        np.asarray(
            Image.fromarray(mask.astype("uint8")).filter(ImageFilter.MaxFilter(3))
        )
        > 0
    )


def quality(ref, out):
    diff = ref.astype(float) - out
    full = (diff**2).mean()
    fg = (diff[np.any(ref != 255, axis=-1)] ** 2).mean()
    a, b = edges(ref), edges(out)
    precision = (b & expand(a)).sum() / max(1, b.sum())
    recall = (a & expand(b)).sum() / max(1, a.sum())

    def psnr(mse):
        return min(120, 10 * math.log10(255**2 / max(1e-10, mse)))

    return {
        "mse": float(full),
        "psnr_db": psnr(full),
        "foreground_db": psnr(fg),
        "edge_mae": float(np.abs(diff[a]).mean()),
        "edge_f1": float(2 * precision * recall / max(1e-12, precision + recall)),
        "pixel_exact": bool(full == 0),
    }


def codebook(ids, k):
    c = np.bincount(np.asarray(ids).flatten(), minlength=k)
    if len(c) != k or not c.sum():
        raise ValueError("Invalid VQ codes")
    p = c[c > 0] / c.sum()
    return {
        "used": len(p),
        "size": k,
        "usage": len(p) / k,
        "perplexity": math.exp(-np.dot(p, np.log(p))),
        "top_share": float(p.max()),
        "singletons": int((c == 1).sum()),
        "at_least_five": int((c >= 5).sum()),
    }


def edit_score(row, pred):
    edit = row["edit"]
    target = row["target"]
    fractions = {}
    fg = np.zeros(pred.shape[:2], bool)
    for obj in row["objects"]:
        i = obj["id"]
        mask = row["masks"][i] > 0
        fg |= mask
        pixels = pred[mask].astype(float)
        color = edit["new_color"] if i == edit["target_id"] else obj["color"]
        dist = np.linalg.norm(pixels[:, None] - COLORS, axis=-1)
        idx = list(RGB).index(color)
        fractions[i] = float(((dist[:, idx] <= 48) & (dist.argmin(1) == idx)).mean())
    ratio = fractions.pop(edit["target_id"])
    change = row["masks"][edit["target_id"]] > 0
    diff = np.abs(pred.astype(float) - target)
    bg = float(diff[~fg].mean())
    preserve = bg <= 12 and all(v >= 0.85 for v in fractions.values())
    return dict(
        edit=ratio >= 0.85,
        keep=preserve,
        joint=ratio >= 0.85 and preserve,
        target_fraction=ratio,
        other_fractions=fractions,
        edited_mae=float(diff[change].mean()),
        kept_mae=float(diff[~change].mean()),
        background_mae=bg,
        target_edge_mae=float(diff[expand(change) & expand(~change)].mean()),
        **quality(target, pred),
    )


@lru_cache(None)
def silhouettes():
    shapes = []
    for s in SHAPES:
        for n in range(18, 25):
            for h in (
                range(math.ceil(0.6 * n), int(0.75 * n) + 1)
                if s == "rectangle"
                else [None]
            ):
                for angle in [0] if s == "circle" else range(-15, 16):
                    m = tile(s, n, angle, h)
                    shapes.append(
                        (
                            s,
                            m.width / m.height,
                            np.asarray(m.resize((32, 32), Image.Resampling.NEAREST))
                            > 0,
                        )
                    )
    names, ratios, masks = zip(*shapes)
    return names, np.array(ratios), np.stack(masks)


def detect_generated(img):
    """Separate nonwhite components and score normalized masks against rotated templates."""
    dist = np.linalg.norm(img[:, :, None].astype(float) - COLORS, axis=-1)
    chosen = dist.argmin(-1)
    ok = dist.min(-1) <= 65
    ys, xs = np.nonzero(ok)
    found = []
    for pts in components(set(zip(xs.tolist(), ys.tolist()))):
        if len(pts) < 48:
            continue
        x, y = zip(*pts)
        counts = np.bincount(chosen[y, x])
        left, top, right, bottom = min(x), min(y), max(x) + 1, max(y) + 1
        w, h = right - left, bottom - top
        mask = np.zeros((h, w), np.uint8)
        mask[np.array(y) - top, np.array(x) - left] = 1
        patch = (
            np.asarray(Image.fromarray(mask).resize((32, 32), Image.Resampling.NEAREST))
            > 0
        )
        names, ratios, templates = silhouettes()
        iou = (templates & patch).sum((1, 2)) / (templates | patch).sum((1, 2))
        iou *= np.minimum(ratios * h / w, w / h / ratios)
        best = iou.argmax()
        color = list(RGB)[counts.argmax()] if counts.max() >= 0.75 * len(pts) else None
        shape = names[best] if iou[best] >= 0.67 else None
        found.append((color, shape, position((left + right) // 2, (top + bottom) // 2)))
    return sorted(found, key=str)
