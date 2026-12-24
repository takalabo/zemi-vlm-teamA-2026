"""Paired CFG/temperature comparisons on the shared v1 scenes."""
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import device, encode_images, gen_images, load_all, seed_all
from data import sequences as S
from data.shapes import to_uint8
from data.shapes_v1 import attrs
from dataset_reader_v1 import TeamData
from eval.v1 import CFG, TEMPS, digest
from eval.v1_metrics import attributes, detect_generated

KEYS = ("exact", "count", "color", "shape", "position", "missing", "extra", "empty")


def score(row, image):
    expected = [attrs(o) for o in row["objects"]]
    found = detect_generated(image)
    metric = attributes(expected, found)
    diff = len(found) - len(expected)
    return dict(id=row["id"], objects=len(expected), detected=len(found),
                exact=int(metric["exact"]), count=int(metric["count"]),
                color=metric["color"], shape=metric["shape"], position=metric["position"],
                missing=int(diff < 0), extra=int(diff > 0), empty=int(not found),
                found=json.dumps(found, separators=(",", ":")))


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    for n in (0, 1, 2, 3):
        subset = [r for r in rows if not n or r["objects"] == n]
        if subset:
            yield dict(objects=n, samples=len(subset),
                       **{key: float(np.mean([r[key] for r in subset])) for key in KEYS})


def batches(rows, tok, size):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        prompt = S.t2i_prompt(tok, row["captions"][0])
        groups[len(prompt)].append((i, prompt))
    for length, group in sorted(groups.items()):
        for start in range(0, len(group), size):
            yield length, start, group[start:start + size]


def draw(rows, parts, nets, seed, temp, cfg):
    vq, model, tok, dev = nets
    result = [None] * len(rows)
    for length, start, group in parts:
        # Random streams depend only on the seed and the batch, never on T or CFG.
        seed_all((seed + 1000003 * length + 1009 * start) % (2**32))
        x = torch.tensor([p for _, p in group], device=dev)
        u = torch.tensor([S.t2i_prompt(tok, None)] * len(group), device=dev)
        ids = model.generate(x, vq.tokens_per_image, temperature=temp,
                             cfg_scale=cfg, uncond_prefix=u,
                             allowed=(tok.img_offset, tok.vocab_size))
        images = to_uint8(vq.decode(ids - tok.img_offset))
        for (i, _), image in zip(group, images, strict=True):
            result[i] = image
    return result


def fixed_inputs(ds, field, seeds):
    prompts = list(ds.fixed("t2i"))
    ids = [p["id"] for p in prompts]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected distinct fixed test IDs")
    fixed_seeds = {p["seed"] for p in prompts}
    if len(fixed_seeds) != 1:
        raise ValueError("Expected the shared v1 seed")
    seed = fixed_seeds.pop()
    if seeds is not None and seeds != [seed]:
        raise ValueError(f"Fixed test requires seed {seed}. Use validation for other seeds.")
    rows = [dict(ds.get(p["id"]), captions=[p[field]]) for p in prompts]
    return rows, [seed]


def draw_fixed(rows, nets, seed, temp, cfg):
    """Match eval.v1.run_t2i: restart the dataset RNG for each single-image draw."""
    vq, model, tok, dev = nets
    images = []
    for row in rows:
        seed_all(seed)
        images.append(gen_images(
            model, tok, vq, S.t2i_prompt(tok, row["captions"][0]), 1, dev,
            temperature=temp, cfg_scale=cfg, uncond_ids=S.t2i_prompt(tok, None),
        )[0])
    return images


def controls(rows, vq, dev):
    real = [row["image"] for row in rows]
    recon = []
    for start in range(0, len(real), 64):
        codes = torch.tensor(encode_images(vq, real[start:start + 64], dev), device=dev)
        recon.extend(to_uint8(vq.decode(codes)))
    return [dict(source=name, **s) for name, images in (("original", real), ("vq", recon))
            for s in summarize([score(r, im) for r, im in zip(rows, images, strict=True)])]


@torch.inference_mode()
def run(args):
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use a new output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    dev = device()
    fixed = args.split == "test"
    seeds = args.seeds
    field = (args.test_caption or "standard") if fixed else "validation"
    seed_all(seeds[0] if seeds else 42)
    lm = Path(args.lm)
    hashes = {k: digest(Path(getattr(args, k))) for k in ("lm", "vq", "dataset")}
    config = lm.with_name(lm.stem + "_config.json")
    if config.exists():
        meta = json.loads(config.read_text(encoding="utf8"))
        for key in ("dataset", "vq"):
            if meta[key + "_sha256"] != hashes[key]:
                raise ValueError(f"Wrong {key} for {lm}")
    vq, model, tok = load_all(args.vq, args.lm, dev)
    with TeamData(args.dataset) as ds:
        if fixed:
            rows, seeds = fixed_inputs(ds, field, seeds)
        else:
            rows = [ds.get(r["id"]) for r in ds.scenes("validation")]
    if args.limit:
        rows = rows[:args.limit]
    parts = None if fixed else list(batches(rows, tok, args.batch_size))
    info = dict(hashes=hashes, split=args.split, seeds=seeds, batch_size=1 if fixed else args.batch_size,
                caption_set=field, rng="per_prompt" if fixed else "by_length_and_batch",
                torch=torch.__version__, device=torch.cuda.get_device_name() if dev == "cuda" else dev,
                prompts=[dict(id=r["id"], caption=r["captions"][0],
                              expected=list(map(attrs, r["objects"]))) for r in rows])
    (out / "inputs.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    write_csv(out / "controls.csv", controls(rows, vq, dev))
    summaries = []
    start = time.monotonic()
    first = {}
    for i, r in enumerate(rows):
        first.setdefault(r["object_count"], i)
    grids = {n: [] for n in first}
    for ti, temp in enumerate(TEMPS):
        for ci, cfg in enumerate(CFG):
            results = []
            nets = (vq, model, tok, dev)
            for si, seed in enumerate(seeds):
                if fixed:
                    images = draw_fixed(rows, nets, seed, temp, cfg)
                else:
                    images = draw(rows, parts, nets, seed, temp, cfg)
                if si == 0:
                    for n, index in first.items():
                        grids[n].append(images[index])
                if args.save_samples:
                    np.save(out / f"cell_{ti}_{ci}_{si}.npy", np.stack(images))
                results.extend(dict(seed=seed, temperature=temp, cfg=cfg, **score(r, im))
                               for r, im in zip(rows, images, strict=True))
            write_csv(out / f"scores_{ti}_{ci}.csv", results)
            summaries.extend(dict(temperature=temp, cfg=cfg, **s) for s in summarize(results))
            print(temp, cfg, sum(r["exact"] for r in results), "/", len(results),
                  round(time.monotonic() - start), "s", flush=True)
    write_csv(out / "conditions.csv", summaries)
    for n, cells in grids.items():
        mosaic = np.vstack([np.hstack(cells[i:i+len(CFG)]) for i in range(0, len(cells), len(CFG))])
        Image.fromarray(mosaic).save(out / f"grid_{n}.png")
    header = "| Temperature | CFG | Exact | Color | Shape | Position | Count |"
    lines = [header, "|" + "---:|" * 7]
    for s in summaries:
        if s["objects"] == 0:
            values = [f"{s[k]:.2%}" for k in ("exact", "color", "shape", "position", "count")]
            lines.append(f"| {s['temperature']} | {s['cfg']} | " + " | ".join(values) + " |")
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf8")
