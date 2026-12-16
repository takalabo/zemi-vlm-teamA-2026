"""Audit and summarize a sweep offline. No model, GPU or network needed.

python -m eval.t2i_analysis --out outputs/eval_t2i
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image

from data.shapes import detect, parse_caption
from eval.t2i_plots import plot_examples, plot_tradeoff


def check_rows(info, rows):
    """Check exact coverage, target alignment and the original table."""
    groups = defaultdict(list)
    expected = set(product(range(len(info["captions"])), info["seeds"], range(info["n_per_cell"])))
    for row in rows:
        idx = int(row["prompt_id"])
        if not 0 <= idx < len(info["captions"]) or row["caption"] != info["captions"][idx]:
            raise ValueError("Prompt mismatch")
        groups[(float(row["temperature"]), float(row["cfg"]))].append(row)
    if set(groups) != set(product(info["temperatures"], info["cfg_scales"])):
        raise ValueError("Incomplete condition grid")
    for (t, s), group in groups.items():
        keys = {(int(r["prompt_id"]), int(r["seed"]), int(r["sample"])) for r in group}
        if keys != expected or len(group) != len(keys):
            raise ValueError(f"Missing or repeated sample at T={t}, CFG={s}")
        metrics = info["metrics"][f"T={t},cfg={s}"]
        if len(group) != metrics["n"]:
            raise ValueError(f"Unexpected sample count at T={t}, CFG={s}")
        if Counter(r["outcome"] for r in group) != metrics["outcomes"]:
            raise ValueError(f"Outcome mismatch at T={t}, CFG={s}")
        for a in ("color", "shape", "pos"):
            if sum(int(r[a+"_ok"]) for r in group) / len(group) != metrics[a]:
                raise ValueError(f"{a} accuracy mismatch")
        if rate(group) != metrics["accuracy"] or metrics["correct"] != sum(
                r["outcome"] == "correct" for r in group):
            raise ValueError(f"Incorrect total at T={t}, CFG={s}")
    return groups


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rate(group):
    return sum(r["outcome"] == "correct" for r in group) / len(group)


def paired_changes(groups, info):
    """Compare both endpoints on matching prompt/seed/draw IDs, fixing the other axis."""
    def results(key):
        return {(r["prompt_id"], r["seed"], r["sample"]): r["outcome"] == "correct"
                for r in groups[key]}

    ts, cs = info["temperatures"], info["cfg_scales"]
    comparisons = [((t, cs[0]), (t, cs[-1])) for t in ts]
    comparisons += [((ts[0], s), (ts[-1], s)) for s in cs]
    for low, high in comparisons:
        a, b = results(low), results(high)
        wins = sum(b[k] and not a[k] for k in a)
        losses = sum(a[k] and not b[k] for k in a)
        yield dict(t_from=low[0], cfg_from=low[1], t_to=high[0], cfg_to=high[1],
                   n=len(a), improved=wins, worsened=losses, unchanged=len(a)-wins-losses,
                   change_pp=100*(wins-losses)/len(a))


def summaries(out, info, groups):
    per_seed, per_prompt, conditions = [], [], []
    for (t, cfg), group in groups.items():
        key = f"T={t},cfg={cfg}"
        stats = info["metrics"][key]
        if rate(group) != info["accuracy"][key]:
            raise ValueError(f"Accuracy mismatch at {key}")
        by_seed = defaultdict(list)
        by_caption = defaultdict(list)
        for r in group:
            by_seed[r["seed"]].append(r)
            by_caption[r["caption"]].append(r)
        rates = []
        for seed, subset in by_seed.items():
            rates.append(rate(subset))
            per_seed.append(dict(temperature=t, cfg=cfg, seed=seed, n=len(subset), accuracy=rates[-1]))
        for cap, subset in by_caption.items():
            per_prompt.append(dict(temperature=t, cfg=cfg, caption=cap, n=len(subset), accuracy=rate(subset)))
        conditions.append(dict(temperature=t, cfg=cfg, **{k: stats[k] for k in
                               ("n", "correct", "accuracy", "color", "shape", "pos", "undetected", "diversity")},
                               seed_min=min(rates), seed_max=max(rates)))
    write_csv(out / "by_seed.csv", per_seed)
    write_csv(out / "by_prompt.csv", per_prompt)
    write_csv(out / "conditions.csv", conditions)
    write_csv(out / "paired_changes.csv", list(paired_changes(groups, info)))
    if conditions[0]["diversity"] is not None:
        plot_tradeoff(conditions, info, out / "tradeoff.png")


def audit_samples(out, rows):
    """Re-read the PNGs, then choose one deterministic example per error class."""
    examples = {}
    for row in rows:
        name = row["image"]
        if not name or Path(name).name != name:
            raise ValueError("Expected saved sample names")
        with Image.open(out / "samples" / name) as im:
            pixels = np.asarray(im.convert("RGB"))
        if hashlib.sha256(pixels.tobytes()).hexdigest() != row["pixel_sha256"]:
            raise ValueError(f"Image checksum mismatch: {name}")
        target = parse_caption(row["caption"])
        prediction = detect(pixels)
        misses = []
        for k, wanted, pred in zip(("color", "shape", "pos"), target, prediction or ("",) * 3):
            hit = wanted == pred
            if (row[k+"_target"], row[k+"_pred"], int(row[k+"_ok"])) != (wanted, pred, int(hit)):
                raise ValueError(f"Attribute mismatch: {name}, {k}")
            if not hit:
                misses.append(k)
        label = row["outcome"]
        expected = ("+".join(misses) or "correct") if prediction else "undetected"
        if label != expected:
            raise ValueError(f"Outcome mismatch: {name}")
        if label != "correct" and label not in examples:
            examples[label] = (row, pixels)
    if examples:
        plot_examples(list(examples.values()), out / "errors.png")
        write_csv(out / "examples.csv", [r for r, _ in examples.values()])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("outputs/eval_t2i"))
    out = ap.parse_args().out
    info = json.loads((out / "result.json").read_text(encoding="utf-8"))
    with (out / "samples.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    groups = check_rows(info, rows)
    summaries(out, info, groups)
    counts = Counter(r["outcome"] for r in rows)
    write_csv(out / "outcomes.csv", [dict(outcome=k, count=n, share=n/len(rows))
                                      for k, n in counts.most_common()])
    if rows[0]["image"]:
        audit_samples(out, rows)
    print(f"Checked {len(groups)} settings and {len(rows)} rows: {dict(counts)}")


if __name__ == "__main__":
    main()
