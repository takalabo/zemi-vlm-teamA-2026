"""合成図形データ：画像・キャプション・編集指示のペアをプログラムで無限に作る。

共通データは generate_v1() と detect(img, version="v1") を使用。従来版の属性は 色4 × 形3 × 位置2 = 24 通り。正解が分かっているので、評価を自動採点できる。
"""
import random
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image, ImageDraw

COLORS = {"red": (220, 40, 40), "green": (40, 170, 60), "blue": (40, 80, 220), "yellow": (230, 200, 30)}
SHAPES = ["circle", "square", "triangle"]
POSITIONS = ["left", "right"]
BG = (255, 255, 255)
IMG = 64


@dataclass(frozen=True)
class ShapeSpec:
    color: str
    shape: str
    pos: str
    cx: int
    cy: int
    r: int


def random_spec(rng: random.Random) -> ShapeSpec:
    pos = rng.choice(POSITIONS)
    cx = rng.randint(14, 22) if pos == "left" else rng.randint(42, 50)
    return ShapeSpec(rng.choice(list(COLORS)), rng.choice(SHAPES), pos, cx, rng.randint(22, 42), rng.randint(9, 12))


def render(spec: ShapeSpec) -> np.ndarray:
    """ShapeSpec -> uint8 画像 (64, 64, 3)"""
    img = Image.new("RGB", (IMG, IMG), BG)
    d = ImageDraw.Draw(img)
    c, x, y, r = COLORS[spec.color], spec.cx, spec.cy, spec.r
    if spec.shape == "circle":
        d.ellipse([x - r, y - r, x + r, y + r], fill=c)
    elif spec.shape == "square":
        d.rectangle([x - r, y - r, x + r, y + r], fill=c)
    else:
        d.polygon([(x, y - r), (x - r, y + r), (x + r, y + r)], fill=c)
    return np.asarray(img, dtype=np.uint8)


def caption(spec: ShapeSpec) -> str:
    return f"a {spec.color} {spec.shape} on the {spec.pos}"


def random_edit(spec: ShapeSpec, rng: random.Random):
    """編集指示と編集後の ShapeSpec を返す。色・形・位置のどれか1つだけ変える。"""
    kind = rng.choice(["color", "shape", "pos"])
    if kind == "color":
        new = rng.choice([c for c in COLORS if c != spec.color])
        return f"make it {new}", replace(spec, color=new)
    if kind == "shape":
        new = rng.choice([s for s in SHAPES if s != spec.shape])
        return f"turn it into a {new}", replace(spec, shape=new)
    new = "right" if spec.pos == "left" else "left"
    return f"move it to the {new}", replace(spec, pos=new, cx=IMG - spec.cx)


def parse_caption(text: str):
    """生成文から (色, 形, 位置) を取り出す。見つからなければ None。"""
    words = text.lower().replace(".", " ").split()
    pick = lambda vocab: next((w for w in words if w in vocab), None)
    return pick(COLORS), pick(SHAPES), pick(POSITIONS)


def generate_v1(rng, count, *, edit=True, name="sample"):
    """Generate one non-held-out v1 record and its PIL images, indexed by path."""
    from .shapes_v1 import create

    if count not in (1, 2, 3):
        raise ValueError("count must be 1, 2 or 3")
    return create(rng, name, count, edit, None, set())


def detect(img: np.ndarray, *, version="baseline"):
    """v1 は正解画像の (色, 形, 位置) の Counter を返す。

    従来版は画素から (色, 形, 位置) をルールで推定する（T2I/I2I の自動採点用）。図形がなければ None。"""
    if version == "v1":
        from .shapes_v1 import detect as detect_v1
        return detect_v1(img)
    if version != "baseline":
        raise ValueError(version)
    arr = img.astype(np.int32)
    mask = np.abs(arr - np.array(BG)).sum(-1) > 90
    if mask.sum() < 30:
        return None
    ys, xs = np.nonzero(mask)
    mean = arr[mask].mean(0)
    color = min(COLORS, key=lambda k: ((mean - np.array(COLORS[k])) ** 2).sum())
    pos = "left" if xs.mean() < IMG / 2 else "right"
    fill = mask.sum() / ((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1))
    shape = "square" if fill > 0.9 else "circle" if fill > 0.65 else "triangle"
    return color, shape, pos


def to_tensor_batch(imgs):
    """uint8 画像のリスト -> [-1, 1] の float テンソル (B, 3, H, W)"""
    import torch
    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float()
    return x / 127.5 - 1.0


def to_uint8(x):
    """[-1, 1] テンソル (B, 3, H, W) -> uint8 numpy (B, H, W, 3)"""
    x = ((x.clamp(-1, 1) + 1) * 127.5).round().byte()
    return x.permute(0, 2, 3, 1).cpu().numpy()
