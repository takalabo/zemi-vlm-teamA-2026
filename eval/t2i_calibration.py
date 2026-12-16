"""Check the shared detector on rendered and reconstructed ground truth, without training."""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from common import device, encode_images, load_vq, seed_all
from data.shapes import IMG, ShapeSpec, detect, parse_caption, render, to_uint8
from eval.eval_t2i import ATTRS, classify, deterministic_inference, fingerprint, prompts


def examples(seed):
    """24 targets × 4 radii × 3 centres. Vary coordinates without changing the target."""
    rng = random.Random(seed)
    for cap in prompts("a red circle on the left", 24):
        c, s, p = parse_caption(cap)
        for radius in range(9, 13):
            for _ in range(3):
                x = rng.randint(14, 22) if p == "left" else rng.randint(42, 50)
                yield ShapeSpec(c, s, p, x, rng.randint(22, 42), radius)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vq", default="checkpoints/vq.pt")
    ap.add_argument("--out", default="outputs/eval_t2i")
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    deterministic_inference()
    seed_all(args.seed)
    dev = device()
    vq, cfg = load_vq(args.vq, dev)
    if cfg.img_size != IMG or IMG != 64:
        raise ValueError("Calibration expects 64 × 64 baseline data.")
    specs = list(examples(args.seed))
    rows = []
    for i in range(0, len(specs), 32):
        batch = specs[i:i+32]
        actual = [render(spec) for spec in batch]
        ids = torch.tensor(encode_images(vq, actual, dev), device=dev)
        recon = to_uint8(vq.decode(ids))
        for spec, raw, decoded in zip(batch, actual, recon):
            truth = spec.color, spec.shape, spec.pos
            for stage, image in (("render", raw), ("reconstruction", decoded)):
                pred = detect(image)
                label, hits = classify(pred, truth)
                row = dict(stage=stage, **vars(spec), outcome=label)
                for key, hit, value in zip(ATTRS, hits, pred or (None,) * 3):
                    row[key + "_ok"] = int(hit)
                    row[key + "_pred"] = value
                rows.append(row)
    with (out / "calibration.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"seed": args.seed, "vq_sha256": fingerprint(args.vq)}
    for name in ("render", "reconstruction"):
        subset = [r for r in rows if r["stage"] == name]
        report[name] = dict(n=len(subset), outcomes=dict(Counter(r["outcome"] for r in subset)),
                            **{k: float(np.mean([r[k+"_ok"] for r in subset])) for k in ATTRS})
    s = json.dumps(report, indent=2)
    print(s)
    (out / "calibration.json").write_text(s + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
