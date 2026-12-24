"""評価2：テキスト/画像に分けた検証 loss の推移と、文章の続き生成（マルチモーダル学習で文章力が壊れていないか）。

python -m eval.eval_t2t --dataset dataset_v1.zip --out outputs/ticket20
"""
import argparse
import json
import math
from pathlib import Path
from shutil import copyfile

import torch

from common import device, load_all

PROMPTS = ["Once upon a time", "Tom and Lily went to the", "One day, a little dog"]


def audit_prompts(ds, tok):
    """Reject whole-prompt matches anywhere in train, including normalized text."""
    from data.tokenizer import CHARS
    from team_batches import normalize

    prompts = list(ds.fixed("t2t"))
    if not prompts or len({p.lower() for p in prompts}) != len(prompts):
        raise ValueError("Expected unique, nonempty prompts")
    queries = [p.lower() for p in prompts]
    if any(not p.strip() or tok.decode_text(tok.encode_text(p)) != p for p in prompts):
        raise ValueError("Empty or unencodable prompt")

    # Training normalizes stories then drops characters outside CHARS.
    # Searching full stories covers every contiguous training window.
    drop = {n: None for n in range(128) if chr(n) not in CHARS}

    def check(text, source):
        text = text.lower()
        if any(q in text for q in queries):
            raise ValueError(f"Fixed prompt appears in training data: {source}")

    counts = {}
    for src in ("roc", "tiny"):
        count = 0
        with (ds.root / "text" / f"{src}-train.jsonl").open(encoding="utf8") as f:
            for line in f:
                if line.strip():
                    check(normalize(json.loads(line)["text"]).translate(drop), src)
                    count += 1
        if not count:
            raise ValueError(f"No training stories: {src}")
        counts[src] = count
    count = 0
    for row in ds.scenes("train"):
        for caption in row["captions"]:
            check(caption, "captions")
        if row.get("edit"):
            check(row["edit"]["instruction"], "edits")
        count += 1
    if not count:
        raise ValueError("No training scenes")
    return dict(stories=counts, scenes=count, prompts=len(prompts), matches=0)


def checked_log(path):
    log = json.loads(path.read_bytes())
    previous = -1
    for row in log:
        if not isinstance(row["step"], int) or row["step"] <= previous or any(
            not math.isfinite(row[k]) for k in ("val_text_loss", "val_image_loss", "t2t")
        ):
            raise ValueError("Invalid steps or loss")
        previous = row["step"]
    if len(log) < 2 or log[0]["step"] != 0:
        raise ValueError("Need initial and trained validation losses")
    return log


@torch.inference_mode()
def evaluate_v1(args):
    from common import build_lm, seed_all
    from configs.config import LMConfig, VQConfig
    from data.shapes_v1 import SEED
    from dataset_reader_v1 import TeamData
    from eval import v1, v1_report

    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"Choose a new output directory: {out}")
    paths = dict(vq=Path(args.vq), lm=Path(args.lm), log=Path(args.log))
    if len({p.name for p in paths.values()}) != len(paths):
        raise ValueError("Expected distinct checkpoint and log filenames")
    log = checked_log(paths["log"])
    hashes = {p.name: v1.digest(p) for p in paths.values()}
    cfg_path = paths["lm"].with_name(paths["lm"].stem + "_config.json")
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_bytes())
        if cfg["vq_sha256"] != hashes[paths["vq"].name] or cfg["train"]["steps"] != log[-1]["step"]:
            raise ValueError("VQ or step count differs from training metadata")
        steps = cfg["train"]["steps"]
        every = cfg["train"]["eval_every"]
        if [r["step"] for r in log] != list(range(0, steps, every)) + [steps]:
            raise ValueError("Missing validation steps")
        if args.dataset.is_file() and cfg["dataset_sha256"] != v1.digest(args.dataset):
            raise ValueError("Dataset differs from training metadata")

    seed_all(SEED)
    dev = device()
    state = v1.load(paths["lm"], LMConfig)
    model, tok = build_lm(v1.load(paths["vq"], VQConfig)["cfg"], state["cfg"])
    model.load_state_dict(state["model"])
    model.to(dev).eval()
    with TeamData(args.dataset) as ds:
        audit = audit_prompts(ds, tok)
        meta = dict(label="Ticket 20 / T2T", seed=SEED, device=dev, torch=str(torch.__version__),
                    files=hashes, manifest=v1.digest(ds.root / "SHA256SUMS"), prompt_check=audit)
        out.mkdir(parents=True, exist_ok=True)
        result = v1.run_t2t(ds, model, tok, log, dev, out)
    v1_report.write(out, meta, {"t2t": result})
    copyfile(out / "loss.png", out / "loss_curve.png")
    text = "\n\n".join(f"**{r['prompt']}**{r['continuation']}" for r in result["samples"])
    (out / "completions.md").write_text(text + "\n", encoding="utf8")
    print(audit)
    print(out / "report.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vq", default="checkpoints/vq.pt")
    ap.add_argument("--lm", default="checkpoints/lm.pt")
    ap.add_argument("--log", default="checkpoints/lm_log.json")
    ap.add_argument("--out", default="outputs/eval_t2t")
    ap.add_argument("--dataset", type=Path, help="Use the shared v1 fixed T2T evaluation")
    args = ap.parse_args()
    if args.dataset:
        return evaluate_v1(args)
    Path(args.out).mkdir(parents=True, exist_ok=True)

    log = json.loads(Path(args.log).read_bytes())
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        steps = [r["step"] for r in log]
        plt.figure(figsize=(6, 4))
        plt.plot(steps, [r["val_text_loss"] for r in log], label="val loss (text tokens)")
        plt.plot(steps, [r["val_image_loss"] for r in log], label="val loss (image tokens)")
        plt.xlabel("step"); plt.ylabel("cross entropy"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(f"{args.out}/loss_curve.png", dpi=120)
    except ImportError:
        print("[warn] matplotlib が無いのでグラフは省略")

    dev = device()
    vq, model, tok = load_all(args.vq, args.lm, dev)
    lines = []
    for p in PROMPTS:
        ids = torch.tensor([[tok.bos, tok.t2t] + tok.encode_text(p)], device=dev)
        out = model.generate(ids, 150, temperature=0.8, top_k=20, allowed=(0, tok.img_offset), stop_id=tok.eos)
        lines.append(f"**{p}**{tok.decode_text(out[0].tolist())}")
    text = "\n\n".join(lines)
    (Path(args.out) / "completions.md").write_text(text, encoding="utf8")
    print(text)
    print("最終の検証loss:", {k: round(v, 4) for k, v in log[-1].items() if k.startswith("val")})


if __name__ == "__main__":
    main()
