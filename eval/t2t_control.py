"""Optional ticket 20 control: train on just the T2T rows of each production batch.

Requires the initial and final v1 checkpoints. Writes metrics, never model weights.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from common import build_lm, device, seed_all
from configs.config import LMConfig, TrainConfig, VQConfig
from data import sequences as S
from dataset_reader_v1 import TeamData
from eval.eval_training import fixed
from eval.v1 import load
from team_batches import TeamBatcher, digest


@torch.no_grad()
def losses(model, tok, items, dev):
    """Per story total NLL and number of predicted text tokens (including EOS)."""
    model.eval()
    rows = []
    for i in range(0, len(items), 64):
        x, y = S.collate(items[i:i + 64], tok.pad)
        y = y[:, 1:].to(dev)
        logits = model(x.to(dev))[0][:, :-1]
        nll = cross_entropy(logits.transpose(1, 2), y, reduction="none", ignore_index=S.IGNORE)
        rows.append(torch.stack([nll.sum(1), (y != S.IGNORE).sum(1)], 1).cpu().numpy())
    result = np.concatenate(rows).astype(float)
    if not np.isfinite(result).all() or (result[:, 1] <= 0).any():
        raise ValueError("Invalid validation examples or nonfinite losses")
    return result


def paired(mixed, control):
    if not np.array_equal(mixed[:, 1], control[:, 1]):
        raise ValueError("Token counts differ")
    diff = mixed[:, 0] - control[:, 0]
    n = mixed[:, 1].sum()
    return dict(stories=len(mixed), tokens=int(n), mixed=mixed[:, 0].sum() / n,
                text_only=control[:, 0].sum() / n, gap=diff.sum() / n,
                lower_mixed=int((diff < 0).sum()))


def fit(model, batches, cfg, dev):
    # Task sampling has its own RNG. Image tasks use independent streams and
    # never consume TeamData's story RNG. Filtering preserves the text order.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=cfg.weight_decay),
                             dict(params=other, weight_decay=0.)], lr=cfg.lr, betas=(0.9, 0.95))
    amp = dev == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    counts = []
    model.train()
    for step in range(1, cfg.steps + 1):
        count = batches.sample_tasks(cfg.batch_size).count("t2t")
        counts.append(count)
        if not count:
            continue
        lr = cfg.lr * min(1., step / cfg.warmup_steps) * 0.5 * (1 + math.cos(math.pi * step / cfg.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        ids, labels = batches.batch(["t2t"] * count)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            _, loss = model(ids, labels)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss at step {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        scaler.step(opt)
        scaler.update()
        if step % 1000 == 0:
            print(f"{step}/{cfg.steps} | {sum(counts)} T2T rows", flush=True)
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    ck = args.checkpoints
    conf = json.loads((ck / "lm_config.json").read_text(encoding="utf8"))
    if digest(args.dataset) != conf["dataset_sha256"] or digest(ck / "vq.pt") != conf["vq_sha256"]:
        p.error("Training dataset or VQ mismatch")
    cfg = TrainConfig(**conf["train"])
    dev = device()
    seed_all(cfg.seed)
    init = load(ck / "lm_step0.pt", LMConfig)
    final = load(ck / "lm.pt", LMConfig)
    if vars(init["cfg"]) != vars(final["cfg"]):
        p.error("Initial and final architectures differ")
    model, tok = build_lm(load(ck / "vq.pt", VQConfig)["cfg"], init["cfg"])
    model.to(dev)
    args.out.mkdir(parents=True, exist_ok=False)
    with TeamData(args.dataset, seed=cfg.seed) as ds:
        # Use the same validation windows as eval_training, without encoding images.
        examples = fixed(ds, tok, {"validation": ([], {})})["t2t"]
        with (ds.root / "text/roc-validation.jsonl").open(encoding="utf8") as f:
            n_roc = sum(bool(line.strip()) for line in f)
        model.load_state_dict(final["model"])
        mixed = losses(model, tok, examples, dev)
        print("Production validation", mixed[:, 0].sum() / mixed[:, 1].sum(), flush=True)
        model.load_state_dict(init["model"])
        batches = TeamBatcher(ds, {"train": ([], {})}, "train", tok, cfg, dev, cfg.seed)
        counts = fit(model, batches, cfg, dev)
        control = losses(model, tok, examples, dev)
    metrics = {key: paired(mixed[sl], control[sl]) for key, sl in
               [("all", slice(None)), ("roc", slice(n_roc)), ("tiny", slice(n_roc, None))]}
    info = dict(metrics=metrics, seed=cfg.seed, steps=cfg.steps, t2t_examples=sum(counts),
                empty_batches=counts.count(0), device=dev, torch=str(torch.__version__),
                files={f: digest(ck / f) for f in ["lm_step0.pt", "lm.pt", "lm_config.json"]})
    with (args.out / "paired.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "index", "tokens", "mixed_nll_sum", "text_only_nll_sum"])
        for i, ((a, n), (b, _)) in enumerate(zip(mixed, control, strict=True)):
            writer.writerow(["roc" if i < n_roc else "tiny", i, int(n), a, b])
    (args.out / "comparison.json").write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf8")
    print(metrics)


if __name__ == "__main__":
    main()
