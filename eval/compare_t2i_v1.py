"""Optional validation probe. Requires the v1 detectors provided by PR 6."""
from collections import defaultdict
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from common import device, encode_images, load_all, seed_all
from data import sequences as S
from data.shapes import to_uint8
from data.shapes_v1 import attrs
from eval.compare_transformers import select_examples
from eval.v1_metrics import attributes, detect_generated
from team_batches import digest


def measure(rows, images):
    result = []
    for row, im in zip(rows, images, strict=True):
        expected = list(map(attrs, row["objects"]))
        found = detect_generated(im)
        scores = attributes(expected, found)
        result.append(dict(id=row["id"], objects=len(expected), found=found, **scores))
    return result


@torch.inference_mode()
def generate(model, tok, vq, rows, dev, seed_base):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        prompt = S.t2i_prompt(tok, r["captions"][0])
        groups[len(prompt)].append((i, prompt))
    images = [None] * len(rows)
    for length, group in sorted(groups.items()):
        seed_all(seed_base + length)
        x = torch.tensor([p for _, p in group], device=dev)
        ids = model.generate(x, vq.tokens_per_image, temperature=0.8,
                             allowed=(tok.img_offset, tok.vocab_size))
        for (i, _), image in zip(group, to_uint8(vq.decode(ids - tok.img_offset))):
            images[i] = image
    return images


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--vq", type=Path, required=True)
    parser.add_argument("--lm", type=Path, nargs="+", required=True)
    parser.add_argument("--seed_base", type=int, default=7000)
    args = parser.parse_args()
    suffix = "_t2i" if args.seed_base == 7000 else f"_t2i_{args.seed_base}"
    from dataset_reader_v1 import TeamData

    dataset_hash, vq_hash = digest(args.dataset), digest(args.vq)
    dev = device()
    with TeamData(args.dataset) as ds:
        rows = select_examples(ds)
    controls = None
    for ck in args.lm:
        cfg = json.loads(ck.with_name(ck.stem + "_config.json").read_text(encoding="utf8"))
        if cfg["dataset_sha256"] != dataset_hash or cfg["vq_sha256"] != vq_hash:
            parser.error(f"VQ or dataset mismatch for {ck}")
        vq, model, tok = load_all(args.vq, ck, dev)
        if controls is None:
            real = [r["image"] for r in rows]
            codes = torch.tensor(encode_images(vq, real, dev), device=dev)
            recon = to_uint8(vq.decode(codes))
            controls = dict(original=measure(rows, real), reconstruction=measure(rows, recon))
        images = generate(model, tok, vq, rows, dev, args.seed_base)
        results = measure(rows, images)
        mosaic = np.vstack([np.hstack(images[i:i+9]) for i in range(0, len(images), 9)])
        Image.fromarray(mosaic).save(ck.with_name(ck.stem + suffix + ".png"))
        output = dict(lm=digest(ck), seed_base=args.seed_base, samples=results, **controls)
        ck.with_name(ck.stem + suffix + ".json").write_text(json.dumps(output), encoding="utf8")
        print(ck, sum(r["exact"] for r in results), "/", len(rows), flush=True)


if __name__ == "__main__":
    main()
