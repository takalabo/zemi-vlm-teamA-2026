"""Optional v1 training inputs. Keep test data outside hyperparameter selection."""
import hashlib
import random
import unicodedata
from pathlib import Path

import numpy as np

from common import encode_images
from data import sequences as S

TASKS = ("t2t", "i2t", "t2i", "i2i")


def normalize(text):
    text = text.translate(str.maketrans("“”‘’–—", "\"\"''--"))
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare(ds, vq, device, cache, vq_hash, splits=("validation", "train")):
    """Encode only train/validation once, indexed by split and relative PNG name."""
    key = digest(ds.root / "SHA256SUMS") + "-" + vq_hash
    folder = Path(cache) / key
    folder.mkdir(parents=True, exist_ok=True)
    data = {}
    for split in splits:
        if split not in ("validation", "train"):
            raise ValueError("Expected train or validation")
        rows = list(ds.scenes(split))
        names = [r["image"] for r in rows] + [r["edit"]["result"] for r in rows if r["edit"]]
        path = folder / (split + ".npy")
        if not path.exists():
            codes = np.empty((len(names), vq.tokens_per_image), dtype=np.int32)
            for i in range(0, len(names), 128):
                images = [ds._image(split, name) for name in names[i:i+128]]
                codes[i:i+len(images)] = encode_images(vq, images, device)
                if i % 12800 == 0:
                    print("Encoding", split, i, "/", len(names), flush=True)
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, codes)
            tmp.replace(path)
        codes = np.load(path, allow_pickle=False)
        if (codes.shape != (len(names), vq.tokens_per_image) or codes.dtype != np.int32
                or codes.min() < 0 or codes.max() >= vq.quantizer.K):
            raise ValueError("Check the VQ cache")
        data[split] = rows, dict(zip(names, codes))
    return data


class TeamBatcher:
    def __init__(self, ds, data, split, tok, cfg, device, seed):
        self.ds, self.tok, self.cfg, self.device = ds, tok, cfg, device
        self.split = split
        self.rows, self.codes = data[split]
        self.edits = [r for r in self.rows if r["edit"]]
        self.rng = random.Random(seed)
        self.stream = {k: random.Random(seed + i + 1) for i, k in enumerate(TASKS)}
        self.order = {k: [] for k in TASKS}

    def sample_tasks(self, n):
        return self.rng.choices(TASKS, weights=[self.cfg.task_mix[k] for k in TASKS], k=n)

    def example(self, task):
        tok = self.tok
        rng = self.stream[task]
        if task == "t2t":
            text = self.ds.example(task, split=self.split, max_text_len=self.cfg.max_text_len)["text"]
            return S.t2t(tok, normalize(text)[:self.cfg.max_text_len])
        if not self.order[task]:
            order = list(self.edits if task == "i2i" else self.rows)
            rng.shuffle(order)
            self.order[task] = order
        row = self.order[task].pop()
        img = tok.encode_image(self.codes[row["image"]])
        if task == "i2t":
            return S.i2t(tok, img, row["captions"][0])
        if task == "t2i":
            cap = rng.choice(row["captions"])
            return S.t2i(tok, None if rng.random() < self.cfg.cfg_drop_prob else cap, img)
        edit = row["edit"]
        return S.i2i(tok, img, edit["instruction"], tok.encode_image(self.codes[edit["result"]]))

    def batch(self, tasks):
        return tuple(x.to(self.device) for x in S.collate([self.example(k) for k in tasks], self.tok.pad))
