"""Evaluate final checkpoints on fixed v1 validation examples only."""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from common import load_all, device
from data import sequences as S
from team_batches import prepare, normalize, digest


def fixed(ds, tok, data):
    rows, codes = data['validation']
    groups = {k: [] for k in ['t2t', 'i2t', 't2i', 'i2i']}
    rng = random.Random(9807)
    for src in ['roc', 'tiny']:
        with (ds.root/'text'/(src+'-validation.jsonl')).open(encoding='utf8') as f:
            for line in f:
                if not line.strip():
                    continue
                text = normalize(json.loads(line)['text'])
                start = rng.randint(0, max(0, len(text)-200))
                groups['t2t'].append(S.t2t(tok, text[start:start+200]))
    for r in rows:
        im = tok.encode_image(codes[r['image']])
        groups['i2t'].append(S.i2t(tok, im, r['captions'][0]))
        for cap in r['captions']:
            groups['t2i'].append(S.t2i(tok, cap, im))
        if r['edit']:
            e = r['edit']
            groups['i2i'].append(S.i2i(tok, im, e['instruction'], tok.encode_image(codes[e['result']])))
    return groups


@torch.no_grad()
def score(model, tok, groups, dev):
    model.eval()
    metrics = {}
    arrays = {}
    total = {'text': [0, 0], 'image': [0, 0]}
    for task, examples in groups.items():
        values = []
        for pos in range(0, len(examples), 64):
            x, y = S.collate(examples[pos:pos+64], tok.pad)
            y = y[:, 1:].to(dev)
            scores = model(x.to(dev))[0][:, :-1]
            loss = cross_entropy(scores.transpose(1, 2), y, reduction='none', ignore_index=S.IGNORE)
            is_img = y >= tok.img_offset
            valid = y != S.IGNORE
            batch = []
            for key, m in [('text', valid & ~is_img), ('image', valid & is_img)]:
                sums = (loss*m).sum(dim=1)
                count = m.sum(dim=1)
                total[key][0] += sums.double().sum().item()
                total[key][1] += count.sum().item()
                batch.extend([sums, count])
            values.append(torch.stack(batch, dim=1).cpu().numpy())
        a = np.concatenate(values)
        arrays[task] = a
        j = 2 if task in ['t2i', 'i2i'] else 0
        if a[:, j+1].min() <= 0:
            raise ValueError(f'Empty target in {task}')
        metrics[task] = float(a[:, j].sum(dtype=np.float64)/a[:, j+1].sum())
    for key, (s, n) in total.items():
        metrics[key] = s / n
    if not all(math.isfinite(x) for x in metrics.values()):
        raise ValueError('Non-finite validation loss')
    return metrics, arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--vq", type=Path, required=True)
    p.add_argument("--cache", default="outputs/vq_cache")
    p.add_argument("--lm", type=Path, nargs="+", required=True)
    args = p.parse_args()
    from dataset_reader_v1 import TeamData

    dev = device()
    vq_hash, data_hash = digest(args.vq), digest(args.dataset)
    ds = TeamData(args.dataset)
    groups = None
    try:
        for ck in args.lm:
            prefix = ck.with_suffix("")
            cfg = json.loads(Path(f"{prefix}_config.json").read_text(encoding="utf8"))
            if cfg["vq_sha256"] != vq_hash or cfg["dataset_sha256"] != data_hash:
                p.error(f"Training VQ or dataset mismatch for {ck}")
            vq, model, tok = load_all(args.vq, ck, dev)
            if groups is None:
                data = prepare(ds, vq, dev, args.cache, vq_hash, splits=("validation",))
                groups = fixed(ds, tok, data)
            metrics, arrays = score(model, tok, groups, dev)
            counts = {k: len(v) for k, v in arrays.items()}
            result = dict(metrics=metrics, counts=counts, lm=digest(ck),
                          vq_sha256=vq_hash, dataset_sha256=data_hash)
            np.savez(f"{prefix}_validation.npz", **arrays)
            Path(f"{prefix}_validation.json").write_text(json.dumps(result, indent=2), encoding="utf8")
            print(ck, *(f"{k}={v:.5f}" for k, v in metrics.items()))
    finally:
        ds.close()


if __name__ == "__main__":
    main()
