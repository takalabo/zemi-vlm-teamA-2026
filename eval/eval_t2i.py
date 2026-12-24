"""Ticket 14: paired CFG × temperature sweep for legacy and v1 captions.

python -m eval.eval_t2i --dataset dataset_v1.zip --split test --save_samples
python -m eval.eval_t2i
python -m eval.eval_t2i --n_captions 24 --seeds 42 123 2026 --save_samples
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import device, gen_images, load_all, seed_all
from data import sequences as S
from data.shapes import COLORS, IMG, POSITIONS, SHAPES, detect, parse_caption
from eval.t2i_plots import plot_grid, plot_metrics

CFG_SCALES = [1.0, 3.0, 5.0, 7.5]
TEMPS = [0.5, 0.8, 1.0, 1.2]
ATTRS = ("color", "shape", "pos")


def deterministic_inference():
    """Call before creating any CUDA tensors in a fresh process."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def prompts(first, count):
    """Cover the 24 baseline combinations without replacement, starting with first."""
    target = parse_caption(first)
    words = first.lower().replace(".", " ").split()
    vocab = [list(COLORS), list(SHAPES), list(POSITIONS)]
    if any(sum(w in options for w in words) != 1 for options in vocab):
        raise ValueError("Use a single color, shape and position from data.shapes.")
    if not 1 <= count <= 24 or list(map(len, vocab)) != [4, 3, 2]:
        raise ValueError("This suite requires the 4 x 3 x 2 baseline and 1–24 captions.")
    # Rotate each vocabulary so the first example is also the grid prompt.
    colors, shapes, positions = [
        vs[vs.index(x):] + vs[:vs.index(x)] for vs, x in zip(vocab, target)
    ]
    captions = [first]
    for i in range(1, count):
        c, s, p = colors[i % 4], shapes[i % 3], positions[(i + i // 12) % 2]
        captions.append(f"a {c} {s} on the {p}")
    return captions


def classify(prediction, target):
    """A missing detection counts as a miss on every attribute."""
    if prediction is None:
        return "undetected", (False,) * len(ATTRS)
    hits = tuple(a == b for a, b in zip(prediction, target, strict=True))
    errors = "+".join(k for k, hit in zip(ATTRS, hits) if not hit)
    return errors or "correct", hits


def pair_mae(images):
    """Mean pairwise absolute RGB distance in [0,1] without creating an N x N x H x W array."""
    n = len(images)
    if n < 2:
        return None
    # Each sorted pixel contributes i times as the greater value and n-1-i as the lesser.
    pixels = np.sort(np.asarray(images).reshape(n, -1), axis=0)
    weights = 2 * np.arange(n) - n + 1
    return float(weights @ pixels.mean(axis=1) / (255 * (n * (n - 1) / 2)))


def summarize(rows, distances):
    counts = Counter(r["outcome"] for r in rows)
    n = len(rows)
    result = {a: sum(r[a + "_ok"] for r in rows) / n for a in ATTRS}
    result.update(n=n, correct=counts["correct"], accuracy=counts["correct"] / n,
                  undetected=counts["undetected"] / n, outcomes=dict(counts),
                  diversity=float(np.mean(distances)) if distances else None)
    return result


def fingerprint(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate_cell(args, models, caps, temp, cfg, out):
    vq, model, tok, dev = models
    rows, distances = [], []
    first_image = None
    uncond = S.t2i_prompt(tok, None)
    for ci, cap in enumerate(caps):
        target = parse_caption(cap)
        prompt = S.t2i_prompt(tok, cap)
        group = []
        for seed in args.seeds:
            # Keep prompt, seed, batch size and sample index paired across all 16 settings.
            seed_all(seed)
            images = gen_images(model, tok, vq, prompt, args.n_per_cell, dev,
                                temperature=temp, cfg_scale=cfg, uncond_ids=uncond)
            if images.shape != (args.n_per_cell, IMG, IMG, 3):
                raise ValueError("The detector and generated images have different dimensions.")
            if first_image is None:
                first_image = images[0]
            group.extend(images)
            for j, image in enumerate(images):
                pred = detect(image)
                outcome, hits = classify(pred, target)
                name = f"t{temp}_cfg{cfg}_p{ci:02d}_s{seed}_i{j}.png"
                if args.save_samples:
                    Image.fromarray(image).save(out / "samples" / name)
                row = dict(temperature=temp, cfg=cfg, prompt_id=ci, caption=cap, seed=seed,
                           sample=j, outcome=outcome, image=name if args.save_samples else "",
                           pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest())
                for a, wanted, actual, ok in zip(ATTRS, target, pred or (None,) * 3, hits):
                    row.update({a + "_target": wanted, a + "_pred": actual, a + "_ok": int(ok)})
                rows.append(row)
        d = pair_mae(group)
        if d is not None:
            distances.append(d)
    return first_image, rows, summarize(rows, distances)


def table_text(metrics):
    lines = ["| temperature \\ cfg | " + " | ".join(map(str, CFG_SCALES)) + " |",
             "|---|" + "---|" * len(CFG_SCALES)]
    for t in TEMPS:
        cells = [metrics[f"T={t},cfg={s}"] for s in CFG_SCALES]
        lines.append(f"| {t} | " + " | ".join(f"{c['accuracy']:.1%}" for c in cells) + " |")
    return "\n".join(lines) + "\n"


def arguments():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vq", default="checkpoints/vq.pt")
    ap.add_argument("--lm", default="checkpoints/lm.pt")
    ap.add_argument("--caption", default="a red circle on the left")
    ap.add_argument("--n_per_cell", type=int, default=8, help="Images per caption per seed")
    ap.add_argument("--n_captions", type=int, default=6)
    ap.add_argument("--seeds", type=int, nargs="+", help="Default 42, or the dataset seed for fixed test prompts")
    ap.add_argument("--save_samples", action="store_true")
    ap.add_argument("--out", default="outputs/eval_t2i")
    ap.add_argument("--dataset", help="Shared dataset_v1.zip. Enables multi-object evaluation.")
    ap.add_argument("--split", choices=["validation", "test"], default="validation")
    ap.add_argument("--batch_size", type=int, default=64,
                    help="Validation batch size. Fixed test always draws one image at a time.")
    ap.add_argument("--limit", type=int, help="First N scenes for a smoke test")
    ap.add_argument("--test_caption", choices=["standard", "unseen"],
                    help="Use the standard (default) or rephrased fixed test prompts")
    args = ap.parse_args()
    if args.split == "test" and not args.dataset:
        ap.error("--split test requires --dataset")
    if args.test_caption and args.split != "test":
        ap.error("--test_caption requires --split test")
    if args.split != "test" and args.seeds is None:
        args.seeds = [42]
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        ap.error("Use a positive batch size and limit")
    if args.n_per_cell < 1 or (args.seeds and len(set(args.seeds)) != len(args.seeds)):
        ap.error("Specify positive n_per_cell and distinct seeds.")
    if any(s < 0 or s >= 2**32 for s in (args.seeds or [])):
        ap.error("Each seed must be between 0 and 2**32 - 1.")
    return args


def main():
    args = arguments()
    if args.dataset:
        from eval.t2i_v1 import run
        deterministic_inference()
        return run(args)
    caps = prompts(args.caption, args.n_captions)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.save_samples:
        (out / "samples").mkdir(exist_ok=True)
    deterministic_inference()
    dev = device()
    seed_all(args.seeds[0])
    vq, model, tok = load_all(args.vq, args.lm, dev)
    info = dict(captions=caps, seeds=args.seeds, n_per_cell=args.n_per_cell,
                temperatures=TEMPS, cfg_scales=CFG_SCALES, image_size=IMG,
                vq_sha256=fingerprint(args.vq), lm_sha256=fingerprint(args.lm),
                torch=torch.__version__, python=platform.python_version(),
                device=torch.cuda.get_device_name(0) if dev == "cuda" else dev,
                cuda=torch.version.cuda, numpy=np.__version__, deterministic=True,
                cudnn=torch.backends.cudnn.version(), cublas=os.environ["CUBLAS_WORKSPACE_CONFIG"])
    grid, metrics = [], {}
    t0 = time.monotonic()
    with (out / "samples.csv").open("w", newline="", encoding="utf-8") as f:
        writer = None
        for temp in TEMPS:
            for cfg in CFG_SCALES:
                key = f"T={temp},cfg={cfg}"
                image, rows, cell = evaluate_cell(args, (vq, model, tok, dev), caps, temp, cfg, out)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                f.flush()
                metrics[key] = cell
                grid.append(image)
                print(f"{key}  {cell['correct']}/{cell['n']}  {time.monotonic()-t0:.1f}s", flush=True)

    info.update(metrics=metrics, accuracy={k: v["accuracy"] for k, v in metrics.items()})
    (out / "result.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md = table_text(metrics)
    (out / "table.md").write_text(md, encoding="utf-8")
    plot_grid(grid, info, out / "grid.png")
    plot_metrics(info, out / "heatmap.png")
    print(md, f"\nGrid: {args.caption} / seed {args.seeds[0]} / sample 0")


if __name__ == "__main__":
    main()
