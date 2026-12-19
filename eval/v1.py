"""Run any or all five fixed v1 evaluations without changing the training code."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from common import build_lm, device, encode_images, gen_images, seed_all
from configs.config import LMConfig, VQConfig
from data import sequences as S
from data.shapes import to_tensor_batch, to_uint8
from data.shapes_v1 import SEED, attrs
from dataset_reader_v1 import TeamData
from models.vqvae import VQVAE

from . import v1_metrics as M
from . import v1_report as R

TASKS = ("vq", "t2t", "i2t", "t2i", "i2i")
CFG = (1.0, 3.0, 5.0, 7.5)
TEMPS = (0.5, 0.8, 1.0, 1.2)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path, cls):
    with torch.serialization.safe_globals([cls]):
        return torch.load(path, map_location="cpu", weights_only=True)


def mean(rows, keys):
    return {key: float(np.mean([r[key] for r in rows])) for key in keys}


def grouped(rows, field, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[str(r[field])].append(r)
    return {k: dict(n=len(v), **mean(v, keys)) for k, v in groups.items()}


def run_vq(ds, vq, dev, out):
    rows = list(ds.fixed("vq"))
    imgs = [r["image"] for r in rows]
    codes = vq.encode(to_tensor_batch(imgs).to(dev))
    recon = to_uint8(vq.decode(codes))
    scores = [dict(id=r["id"], **M.quality(r["image"], y)) for r, y in zip(rows, recon)]
    R.recon(out, imgs, recon)
    side = math.isqrt(codes.shape[1])
    block = 64 // side
    mask = (
        (np.stack(imgs) != 255)
        .any(-1)
        .reshape(len(imgs), side, block, side, block)
        .any((2, 4))
        .reshape(len(imgs), -1)
    )
    ids = codes.cpu().numpy()
    regions = {
        name: M.codebook(ids[m], vq.quantizer.K)
        for name, m in [("foreground", mask), ("background", ~mask)]
        if m.any()
    }
    return dict(
        regions=regions,
        n=len(rows),
        **mean(scores, list(scores[0])[1:]),
        **M.codebook(codes.cpu().numpy(), vq.quantizer.K),
        samples=scores,
    )


def generate_text(model, tok, ids, limit, dev, temp=0):
    output = model.generate(
        torch.tensor(ids, device=dev),
        limit,
        temperature=temp,
        top_k=20 if temp else 0,
        allowed=(0, tok.img_offset),
        stop_id=tok.eos,
    )
    for tokens in output.tolist():
        eos = tok.eos in tokens
        if eos:
            tokens = tokens[: tokens.index(tok.eos)]
        yield tok.decode_text(tokens), eos


def nll_control(ds, model, tok, dev):
    """Same held-out suffix with the true vs a cyclically displaced prefix."""
    pairs = []
    with (ds.root / "text/roc-test.jsonl").open(encoding="utf8") as f:
        for line in f:
            ids = tok.encode_text(json.loads(line)["text"])
            if len(ids) >= 80:
                pairs.append((ids[:40], ids[40:80]))
            if len(pairs) == 48:
                break
    values = []
    for shift in (0, 1):
        batch = [
            [tok.bos, tok.t2t] + pairs[(i + shift) % len(pairs)][0] + suffix
            for i, (_, suffix) in enumerate(pairs)
        ]
        x = torch.tensor(batch, device=dev)
        logits, _ = model(x)
        values.append(
            float(
                torch.nn.functional.cross_entropy(
                    logits[:, 41:-1].transpose(1, 2), x[:, 42:]
                )
            )
        )
    return {
        "nll_n": len(pairs),
        "nll": values[0],
        "shuffled_nll": values[1],
        "gap": values[1] - values[0],
    }


def run_t2t(ds, model, tok, log, dev, out):
    rows = []
    for i, p in enumerate(ds.fixed("t2t")):
        seed_all(SEED + i)
        text, eos = next(
            generate_text(
                model, tok, [[tok.bos, tok.t2t] + tok.encode_text(p)], 150, dev, 0.8
            )
        )
        rows.append(dict(prompt=p, continuation=text, **M.text_quality(text, eos)))
    R.loss(out, log)
    return dict(
        n=len(rows),
        **mean(rows, ["natural_eos", "sentence_eos", "repeated_trigrams"]),
        **nll_control(ds, model, tok, dev),
        loss=log,
        samples=rows,
    )


def run_i2t(ds, vq, models, tok, dev, out):
    rows = list(ds.fixed("i2t"))
    codes = encode_images(vq, [r["image"] for r in rows], dev)
    prompts = [S.i2t_prompt(tok, tok.encode_image(c)) for c in codes]
    summary = {}
    keys = ["exact", "count", *M.KEYS]
    for label, model in models.items():
        predictions = []
        for start in range(0, len(prompts), 25):
            predictions.extend(
                text
                for text, _ in generate_text(
                    model, tok, prompts[start : start + 25], 160, dev
                )
            )
        if label == "after":
            # Greedy decoding makes shifted predictions equivalent to rerunning shifted inputs.
            summary["shuffled"] = caption_metrics(
                rows, predictions[1:] + predictions[:1], keys
            )
        summary[label] = caption_metrics(rows, predictions, keys)
    held = list(ds.fixed("held_out"))
    hcodes = encode_images(vq, [r["image"] for r in held], dev)
    hprompts = [S.i2t_prompt(tok, tok.encode_image(c)) for c in hcodes]
    htexts = [txt for txt, _ in generate_text(models["after"], tok, hprompts, 160, dev)]
    summary["held_out"] = caption_metrics(held, htexts, keys)
    R.caption_chart(out, summary, keys)
    return summary


def caption_metrics(rows, predictions, keys):
    scores = []
    confusion = Counter()
    for row, text in zip(rows, predictions, strict=True):
        expected = list(map(attrs, row["objects"]))
        found = M.parse(text)
        score = M.attributes(expected, found)
        confusion.update(score["errors"])
        scores.append(
            dict(
                id=row["id"],
                objects=len(expected),
                reference=row["captions"][0],
                caption=text,
                detected=found,
                **score,
            )
        )
    return dict(
        n=len(scores),
        **mean(scores, keys),
        by_count=grouped(scores, "objects", keys),
        mistakes=confusion.most_common(),
        samples=scores,
    )


def run_t2i(ds, vq, model, tok, dev, out, sid):
    prompt = next((p for p in ds.fixed("t2i") if p["id"] == sid), None)
    if not prompt:
        raise ValueError("Choose a test ID from visual/evaluation.json")
    expected = list(map(attrs, ds.get(sid)["objects"]))
    images = []
    scores = []
    for temp in TEMPS:
        for scale in CFG:
            seed_all(prompt["seed"])
            image = gen_images(
                model,
                tok,
                vq,
                S.t2i_prompt(tok, prompt["standard"]),
                1,
                dev,
                temperature=temp,
                cfg_scale=scale,
                uncond_ids=S.t2i_prompt(tok, None),
            )[0]
            images.append(image)
            found = M.detect_generated(image)
            scores.append(
                dict(
                    cfg=scale,
                    temperature=temp,
                    detected=found,
                    **M.attributes(expected, found),
                )
            )
    R.grid(out, images, prompt, CFG, TEMPS)
    return dict(
        n=len(scores),
        prompt=prompt["standard"],
        id=sid,
        expected=expected,
        seed=prompt["seed"],
        **mean(scores, ["exact", "count", *M.KEYS]),
        samples=scores,
    )


def run_i2i(ds, vq, model, tok, dev, out):
    rows = list(ds.fixed("i2i"))
    codes = encode_images(vq, [r["image"] for r in rows], dev)
    results = []
    images = []
    for row, c in zip(rows, codes):
        instruction = row["edit"]["instruction"]
        ids = S.i2i_prompt(tok, tok.encode_image(c), instruction)
        pred = gen_images(model, tok, vq, ids, 1, dev, temperature=0)[0]
        images.append(pred)
        results.append(
            dict(
                id=row["id"],
                instruction=instruction,
                objects=row["object_count"],
                held_out=row["id"] in ds.evaluation["held_out"],
                color=row["edit"]["new_color"],
                **M.edit_score(row, pred),
            )
        )
    R.edits(out, rows, images)
    keys = [
        "edit",
        "keep",
        "joint",
        "edited_mae",
        "kept_mae",
        "background_mae",
        "edge_f1",
        "mse",
        "pixel_exact",
    ]
    return dict(
        n=len(rows),
        **mean(results, keys),
        by_count=grouped(results, "objects", keys),
        by_color=grouped(results, "color", keys),
        by_holdout=grouped(results, "held_out", keys),
        samples=results,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out", type=Path, default=Path("outputs/v1"))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument(
        "--label", default="Evaluation", help="Run name shown on the report"
    )
    parser.add_argument("--prompt-id", default="test-00016")
    args = parser.parse_args()
    seed_all(SEED)
    dev = device()
    ck = args.checkpoints
    tasks = args.tasks
    paths = {"vq": ck / "vq.pt"}
    if set(tasks) - {"vq"}:
        paths["lm"] = ck / "lm.pt"
    if "t2t" in tasks:
        paths["log"] = ck / "lm_log.json"
    if "i2t" in tasks and (ck / "lm_step0.pt").exists():
        paths["before"] = ck / "lm_step0.pt"
    for p in paths.values():
        if not p.is_file():
            raise FileNotFoundError(p)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "results.json").exists():
        parser.error("Results already exist. Choose another --out directory.")
    meta = {
        "label": args.label,
        "device": dev,
        "seed": SEED,
        "torch": str(torch.__version__),
        "files": {p.name: digest(p) for p in paths.values()},
    }
    state = load(paths["vq"], VQConfig)
    cfg = state["cfg"]
    vq = VQVAE(cfg)
    vq.load_state_dict(state["model"])
    vq.tokens_per_image = cfg.tokens_per_image
    vq.to(dev).eval()
    if "lm" in paths:
        state = load(paths["lm"], LMConfig)
        model, tok = build_lm(cfg, state["cfg"])
        model.load_state_dict(state["model"])
        model.to(dev).eval()
        if "i2t" in tasks:
            seed_all(SEED)
            before, _ = build_lm(cfg, state["cfg"])
            if "before" in paths:
                before.load_state_dict(load(paths["before"], LMConfig)["model"])
            meta["baseline"] = (
                "lm_step0.pt"
                if "before" in paths
                else "random initialization (seed 20261216)"
            )
            models = {"before": before.to(dev).eval(), "after": model}
    with TeamData(args.dataset) as ds:
        meta["manifest"] = digest(ds.root / "SHA256SUMS")
        jobs = {
            "vq": lambda: run_vq(ds, vq, dev, out),
            "t2t": lambda: run_t2t(
                ds, model, tok, json.loads(paths["log"].read_bytes()), dev, out
            ),
            "i2t": lambda: run_i2t(ds, vq, models, tok, dev, out),
            "t2i": lambda: run_t2i(ds, vq, model, tok, dev, out, args.prompt_id),
            "i2i": lambda: run_i2i(ds, vq, model, tok, dev, out),
        }
        results = {}
        for name in tasks:
            print("Evaluating", name, dev, flush=True)
            results[name] = jobs[name]()
            R.write(out, meta, results)
    print(out / "report.md")


if __name__ == "__main__":
    main()
