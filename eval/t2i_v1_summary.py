"""Combine paired v1 runs from multiple training seeds and draw a labelled grid."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from eval.t2i_v1 import CFG, TEMPS, KEYS, write_csv


def read_csv(p):
    with p.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def collect(paths):
    inputs = [json.loads((p / "inputs.json").read_text(encoding="utf8")) for p in paths]
    first = inputs[0]
    ids = [p["id"] for p in first["prompts"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate scene IDs")
    for cfg in inputs:
        if cfg.get("rng", "by_length_and_batch") != first.get("rng", "by_length_and_batch"):
            raise ValueError("Mismatched random streams")
        if cfg.get("caption_set", cfg["split"]) != first.get("caption_set", first["split"]):
            raise ValueError("Mismatched caption sets")
        if any(cfg[k] != first[k] for k in ("split", "seeds", "batch_size", "prompts")):
            raise ValueError("Mismatched inputs or random streams")
        if any(cfg["hashes"][k] != first["hashes"][k] for k in ("vq", "dataset")):
            raise ValueError("Mismatched VQ or data")
    if len({cfg["hashes"]["lm"] for cfg in inputs}) != len(paths):
        raise ValueError("Duplicate model in paired comparison")
    expected = [(s, i) for s in first["seeds"] for i in ids]
    counts = np.tile([len(p["expected"]) for p in first["prompts"]], len(first["seeds"]))
    values = {}
    for i, t in enumerate(TEMPS):
        for j, c in enumerate(CFG):
            runs = []
            for path in paths:
                rows = read_csv(path / f"scores_{i}_{j}.csv")
                if [(int(r["seed"]), r["id"]) for r in rows] != expected:
                    raise ValueError(f"Missing or reordered scenes in {path}")
                if not all(float(r["temperature"]) == t and float(r["cfg"]) == c
                           and int(r["objects"]) == n for r, n in zip(rows, counts, strict=True)):
                    raise ValueError("Incorrect condition labels")
                runs.append([[float(r[k]) for k in KEYS] for r in rows])
            arr = np.asarray(runs)
            if not np.all((arr >= 0) & (arr <= 1)):
                raise ValueError("Invalid scores")
            values[t, c] = arr
    return first, counts, values


def summarize(counts, values):
    rows = []
    for (t, c), arr in values.items():
        for n in (0, 1, 2, 3):
            mask = counts == n if n else np.ones(len(counts), dtype=bool)
            if not mask.any():
                continue
            scores = arr[:, mask, :].mean(axis=1)
            means = dict(zip(KEYS, scores.mean(axis=0).tolist()))
            rows.append(dict(temperature=t, cfg=c, objects=n, samples=len(arr) * int(mask.sum()),
                             **means, wrong_attributes=means["count"] - means["exact"],
                             lowest=scores[:, 0].min(), highest=scores[:, 0].max()))
    return rows


def plot_heatmap(rows, dest):
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), layout="constrained")
    for ax, key in zip(axes.flat, ("exact", "color", "shape", "position", "count", "missing")):
        grid = np.array([r[key] for r in rows if not r["objects"]]).reshape(len(TEMPS), len(CFG))
        ax.imshow(grid, cmap="Oranges" if key == "missing" else "BuGn", vmin=0, vmax=1)
        ax.set_xticks(range(len(CFG)), CFG)
        ax.set_yticks(range(len(TEMPS)), TEMPS)
        ax.set(title=key.title(), xlabel="CFG", ylabel="Temperature")
        for (i, j), x in np.ndenumerate(grid):
            ax.text(j, i, f"{x:.1%}", ha="center", va="center",
                    color="white" if x > 0.63 else "#142437")
    fig.savefig(dest, dpi=150)
    plt.close(fig)


def plot_grid(path, cfg, number, dest):
    from eval.v1_report import grid

    prompt = next(p for p in cfg["prompts"] if len(p["expected"]) == number)
    packed = np.asarray(Image.open(path / f"grid_{number}.png"))
    images = [x for row in np.split(packed, len(TEMPS)) for x in np.split(row, len(CFG), axis=1)]
    seed = cfg["seeds"][0]
    target = dest / f"objects_{number}"
    target.mkdir(exist_ok=True)
    grid(target, images, dict(standard=prompt["caption"], seed=seed), CFG, TEMPS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg, counts, values = collect(args.runs)
    rows = summarize(counts, values)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "summary.csv", rows)
    plot_heatmap(rows, args.out / "metrics.png")
    for n in sorted(set(counts)):
        plot_grid(args.runs[0], cfg, n, args.out)
    print(max((r for r in rows if not r["objects"]), key=lambda r: r["exact"]))


if __name__ == "__main__":
    main()
