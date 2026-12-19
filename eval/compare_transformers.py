"""Fixed validation-only generation examples for comparing Transformer checkpoints."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import device, encode_images, gen_images, load_all, seed_all
from data import sequences as S
from data.shapes import to_uint8
from team_batches import digest

PREFIX = "One morning, a little girl found a box near the river. "


def select_examples(ds, per_count=24):
    counts = Counter()
    rows = []
    for entry in ds.scenes("validation", edits_only=True):
        n = entry["object_count"]
        if counts[n] < per_count:
            counts[n] += 1
            rows.append(ds.get(entry["id"], masks=True))
    if counts != Counter({i: per_count for i in (1, 2, 3)}):
        raise ValueError(f"Unexpected number of editable scenes: {counts}")
    return rows


def decode(tok, ids):
    return tok.decode_text(ids[:ids.index(tok.eos)] if tok.eos in ids else ids)


def diagnostics(row, output, caption):
    mask = row["masks"][row["edit"]["target_id"]] > 0
    if not mask.any() or mask.all():
        raise ValueError("Invalid target mask")
    source = row["image"].astype(float)
    target = row["target"].astype(float)
    inside = float(np.abs(output[mask] - target[mask]).mean())
    before = float(np.abs(source[mask] - target[mask]).mean())
    outside = float(np.abs(output[~mask] - source[~mask]).mean())
    expected = row["captions"][0]
    return dict(id=row["id"], objects=row["object_count"], expected=expected,
                generated=caption, exact=int(caption == expected), inside=inside,
                before=before, outside=outside, improved=int(inside < before),
                instruction=row["edit"]["instruction"])


@torch.inference_mode()
def compare(ck, vq_path, rows, dev):
    vq, model, tok = load_all(vq_path, ck, dev)
    codes = encode_images(vq, [r["image"] for r in rows], dev)
    src = [tok.encode_image(c) for c in codes]
    prompts = torch.tensor([S.i2t_prompt(tok, s) for s in src], device=dev)
    captions = model.generate(prompts, 136, temperature=0, stop_id=tok.eos,
                              allowed=(0, tok.img_offset)).tolist()
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        p = S.i2i_prompt(tok, src[i], row["edit"]["instruction"])
        groups[len(p)].append((i, p))
    edited = [None] * len(rows)
    for group in groups.values():
        x = torch.tensor([p for _, p in group], device=dev)
        ids = model.generate(x, vq.tokens_per_image, temperature=0,
                             allowed=(tok.img_offset, tok.vocab_size))
        for (index, _), image in zip(group, to_uint8(vq.decode(ids - tok.img_offset))):
            edited[index] = image
    stats = [diagnostics(row, img, decode(tok, text))
             for row, img, text in zip(rows, edited, captions)]
    gallery = []
    ids = []
    for n in (1, 2, 3):
        i = next(j for j, r in enumerate(rows) if r["object_count"] == n)
        r = rows[i]
        seed_all(100 + n)
        prompt = S.t2i_prompt(tok, r["captions"][0])
        sample = gen_images(model, tok, vq, prompt, 1, dev, temperature=0.8)[0]
        gallery.append(np.hstack([r["image"], sample, r["target"], edited[i]]))
        ids.append(r["id"])
    seed_all(104)
    prompt = torch.tensor([[tok.bos, tok.t2t] + tok.encode_text(PREFIX)], device=dev)
    text = model.generate(prompt, 140, temperature=0.8, top_k=20, stop_id=tok.eos,
                          allowed=(0, tok.img_offset))[0].tolist()
    averages = {k: float(np.mean([r[k] for r in stats]))
                for k in ("exact", "inside", "before", "outside", "improved")}
    result = dict(lm=digest(ck), averages=averages, rows=stats, gallery_ids=ids,
                  prefix=PREFIX, continuation=decode(tok, text))
    Image.fromarray(np.vstack(gallery)).save(ck.with_name(ck.stem + "_gallery.png"))
    ck.with_name(ck.stem + "_examples.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")
    print(ck, averages, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--vq", type=Path, required=True)
    parser.add_argument("--lm", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    from dataset_reader_v1 import TeamData

    data_hash, vq_hash = digest(args.dataset), digest(args.vq)
    with TeamData(args.dataset) as ds:
        rows = select_examples(ds)
        for ck in args.lm:
            cfg = json.loads(ck.with_name(ck.stem + "_config.json").read_text(encoding="utf8"))
            if cfg["vq_sha256"] != vq_hash or cfg["dataset_sha256"] != data_hash:
                parser.error(f"VQ or dataset mismatch for {ck}")
            compare(ck, args.vq, rows, device())


if __name__ == "__main__":
    main()
