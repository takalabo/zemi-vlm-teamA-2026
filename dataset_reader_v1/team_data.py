"""A班：dataset_v1.zip 用の読み取り専用インターフェース。"""
import hashlib
import io
import json
import os
import random
import shutil
import tempfile
import zipfile
from array import array
from pathlib import Path

import numpy as np
from PIL import Image

MANIFEST = "3988fb62944da91150164b27a153e3ae61c43048dbd456087334592800a93321"
SEED = 20261216


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _files(root):
    manifest = root / "SHA256SUMS"
    if not manifest.is_file() or _sha(manifest) != MANIFEST:
        raise ValueError(f"dataset_v1 の検証に失敗しました: {manifest}")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if name.startswith(("visual/", "text/")):
            yield name, digest


def _verify(root):
    for name, digest in _files(root):
        path = root / name
        if not path.is_file() or _sha(path) != digest:
            raise ValueError(f"データの欠損または不一致: {path}")
    return root


def _prepare(source, cache):
    path = Path(source).expanduser().resolve()
    if path.is_dir():
        if (path / "SHA256SUMS").exists():
            return _verify(path)
        if (path / "dataset_v1" / "SHA256SUMS").exists():
            return _verify(path / "dataset_v1")
        path = path / "dataset_v1.zip"
    if not path.is_file():
        raise FileNotFoundError(f"{path} が見つかりません。ZIP のパスと共有権限を確認してください。")
    base = Path(cache or Path.home() / ".cache" / "zemi-vlm-teamA").expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    # Same archive name can refer to a new version. Never use an unchecked cache.
    stat = path.stat()
    key = hashlib.sha256(f"{path}:{stat.st_size}:{stat.st_mtime_ns}:{MANIFEST}".encode()).hexdigest()
    dest = base / key
    if dest.exists():
        return _verify(dest)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        local = Path(tmp) / "bundle.zip"
        shutil.copyfile(path, local)
        root = Path(tmp) / "data"
        root.mkdir()
        with zipfile.ZipFile(local) as z:
            # Copy only the pinned manifest and data. Do not import code from Drive.
            (root / "SHA256SUMS").write_bytes(z.read("dataset_v1/SHA256SUMS"))
            for name, _ in _files(root):
                target = root / name
                target.parent.mkdir(exist_ok=True)
                with z.open("dataset_v1/" + name) as src, target.open("wb") as out:
                    shutil.copyfileobj(src, out, 1024 * 1024)
        _verify(root)
        try:
            root.rename(dest)
        except OSError:
            if not dest.is_dir():
                raise
            return _verify(dest)
    return dest


def _cycle(rows, rng):
    if not rows:
        raise ValueError("Empty dataset")
    while True:
        rng.shuffle(rows)
        yield from rows


class TeamData:
    """One instance per process. Use as a context manager or call close()."""

    def __init__(self, source=None, *, cache=None, seed=SEED):
        if source is None:
            source = os.environ.get("TEAM_DATASET") or Path.cwd()
        self.root = _prepare(source, cache)
        self.rng = random.Random(seed)
        self._archives = {}
        self._rows = {}
        self._streams = {}
        self._texts = {}
        self.evaluation = self._json("visual/evaluation.json")
        self.prompts = self._json("text/prompts.json")

    @classmethod
    def from_drive(cls, path="dataset_v1.zip", **kwargs):
        """Relative paths start at MyDrive. Absolute paths can use Shareddrives."""
        from google.colab import drive
        drive.mount("/content/drive")
        kwargs.setdefault("cache", "/content/team_data_cache")
        return cls(Path("/content/drive/MyDrive") / path, **kwargs)

    def _json(self, name):
        return json.loads((self.root / name).read_bytes())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        for z in self._archives.values():
            z.close()
        for f, _ in self._texts.values():
            f.close()
        self._archives.clear()
        self._texts.clear()
        self._streams.clear()
        self._rows.clear()

    def scenes(self, split="train", edits_only=False):
        """Iterate over annotations in the original, deterministic order."""
        if split not in ("train", "validation", "test"):
            raise ValueError(split)
        with (self.root / "visual" / (split + ".jsonl")).open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if not edits_only or row["edit"]:
                        yield row

    def _index(self, split):
        if split not in self._rows:
            self._rows[split] = {r["id"]: r for r in self.scenes(split)}
        return self._rows[split]

    def _image(self, split, name):
        if split not in self._archives:
            self._archives[split] = zipfile.ZipFile(self.root / "visual" / (split + ".zip"))
        with Image.open(io.BytesIO(self._archives[split].read(name))) as im:
            return np.array(im)

    def get(self, scene_id, *, masks=False):
        """Return RGB uint8 arrays and metadata. Masks are uint8 (0/255)."""
        split = scene_id.split("-", 1)[0]
        row = self._index(split)[scene_id]
        item = dict(row, image=self._image(split, row["image"]))
        if row["edit"]:
            item["target"] = self._image(split, row["edit"]["result"])
        if masks:
            item["masks"] = {o["id"]: self._image(split, o["mask"]) for o in row["objects"]}
        return item

    def fixed(self, task):
        """Fixed samples for evaluation. T2I returns prompts and seeds."""
        task = task.lower()
        if task == "t2t":
            yield from self.prompts
        elif task == "t2i":
            yield from self.evaluation["t2i"]
        else:
            key = "vq_i2t" if task in ("vq", "i2t") else task
            for sid in self.evaluation[key]:
                yield self.get(sid, masks=task == "i2i")

    def _next_scene(self, split, edit=False):
        key = (split, edit)
        if key not in self._streams:
            ids = [sid for sid, r in self._index(split).items() if not edit or r["edit"]]
            self._streams[key] = _cycle(ids, self.rng)
        return self._index(split)[next(self._streams[key])]

    def vq_batch(self, batch_size, split="train"):
        """Same range/layout as data.shapes.to_tensor_batch."""
        import torch
        imgs = [self._image(split, self._next_scene(split)["image"]) for _ in range(batch_size)]
        return torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float() / 127.5 - 1

    def _story(self, source, split):
        if source not in ("roc", "tiny") or split not in ("train", "validation", "test"):
            raise ValueError((source, split))
        key = (source, split)
        if key not in self._texts:
            path = self.root / "text" / f"{source}-{split}.jsonl"
            if not path.exists():
                raise ValueError(f"No split: {path.name}")
            offsets = array("Q")
            with path.open("rb") as f:
                while True:
                    start = f.tell()
                    line = f.readline()
                    if not line:
                        break
                    if line.strip():
                        offsets.append(start)
            self._texts[key] = (path.open("rb"), _cycle(offsets, self.rng))
        f, offsets = self._texts[key]
        f.seek(next(offsets))
        return json.loads(f.readline())

    def text_batch(self, roc=24, tiny=12, split="train"):
        """Full story records. For test use tiny=0."""
        rows = [self._story(src, split) for src, n in (("roc", roc), ("tiny", tiny))
                for _ in range(n)]
        self.rng.shuffle(rows)
        return rows

    def example(self, task, split="train", *, max_text_len=200, cfg_drop_prob=0.0):
        """Match train_lm.Batcher.example: kind / imgs / text, before tokenization."""
        task = task.lower()
        if task == "t2t":
            src = "roc" if split == "test" or self.rng.randrange(3) < 2 else "tiny"
            text = self._story(src, split)["text"]
            start = self.rng.randint(0, max(0, len(text) - max_text_len))
            return dict(kind=task, imgs=[], text=text[start:start + max_text_len])
        if task not in ("i2t", "t2i", "i2i"):
            raise ValueError(task)
        row = self._next_scene(split, task == "i2i")
        imgs = [self._image(split, row["image"])]
        if task == "i2i":
            text = row["edit"]["instruction"]
            imgs.append(self._image(split, row["edit"]["result"]))
        elif task == "t2i":
            text = None if self.rng.random() < cfg_drop_prob else self.rng.choice(row["captions"])
        else:
            text = row["captions"][0]
        return dict(kind=task, imgs=imgs, text=text)
