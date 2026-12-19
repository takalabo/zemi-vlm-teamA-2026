"""PNG panels and a portable report for the five tasks."""

import json
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY = "#192e46"
TEAL = "#087f81"
ORANGE = "#c05226"


def save(fig, out, name, title):
    fig.suptitle(title, fontsize=14, fontweight="bold", color=NAVY)
    fig.tight_layout(pad=1)
    fig.savefig(out / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def show(ax, pixels):
    ax.imshow(pixels, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#60768c")


def recon(out, images, reconstructed):
    fig, axes = plt.subplots(2, 6, figsize=(11, 4.1))
    for i in range(6):
        show(axes[0, i], images[i])
        show(axes[1, i], reconstructed[i])
    axes[0, 0].set_ylabel("Original")
    axes[1, 0].set_ylabel("Decoded")
    save(fig, out, "vq.png", "01    VQ reconstruction   /   fixed validation images")


def loss(out, log):
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, color in [("text", TEAL), ("image", ORANGE)]:
        ax.plot(
            [r["step"] for r in log],
            [r["val_" + key + "_loss"] for r in log],
            label=key.title(),
            color=color,
            marker="o",
            markersize=4,
        )
    ax.set(xlabel="Training step", ylabel="Cross entropy")
    ax.grid(alpha=0.2)
    ax.legend()
    save(fig, out, "loss.png", "02    Validation loss")


def caption_chart(out, summary, keys):
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (k, c) in enumerate(
        [("before", NAVY), ("shuffled", ORANGE), ("after", TEAL)]
    ):
        ax.bar(
            np.arange(len(keys)) + 0.24 * (i - 1),
            [100 * summary[k][key] for key in keys],
            width=0.23,
            label=k.title(),
            color=c,
        )
    ax.set_xticks(range(len(keys)), [k.title() for k in keys])
    ax.set(ylabel="Accuracy (%)", ylim=(0, 105))
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis="y", alpha=0.2)
    save(fig, out, "i2t.png", "03    Caption accuracy   /   fixed validation images")


def grid(out, images, prompt, scales, temps):
    fig, axes = plt.subplots(4, 4, figsize=(8.6, 9.4))
    for ax, img in zip(axes.flat, images):
        show(ax, img)
    for ax, c in zip(axes[0], scales):
        ax.set_title(f"CFG {c:.1f}", color=TEAL)
    for ax, t in zip(axes[:, 0], temps):
        ax.set_ylabel(f"Temp {t:.1f}", color=NAVY)
    save(
        fig,
        out,
        "t2i.png",
        f"04    Text to image   /   seed {prompt['seed']}\n"
        + textwrap.fill(prompt["standard"], 55),
    )


def edits(out, rows, preds):
    fig, axes = plt.subplots(
        5, 3, figsize=(8, 10), gridspec_kw={"width_ratios": [1, 1.9, 1]}
    )
    # Two held-out examples plus three regular test cases, fixed before scoring.
    for (a, b, c), idx in zip(axes, [0, 1, 9, 10, 11]):
        r, y = rows[idx], preds[idx]
        show(a, r["image"])
        show(c, y)
        b.axis("off")
        b.text(0.5, 0.64, r["id"], ha="center", color=TEAL, weight="bold")
        b.text(
            0.5,
            0.43,
            textwrap.fill(r["edit"]["instruction"], 31),
            ha="center",
            va="center",
            color=NAVY,
        )
    for ax, label in zip(axes[0], ["Input", "Instruction", "Output"]):
        ax.set_title(label)
    save(fig, out, "i2i.png", "05    Color editing   /   raw predictions")


def cell(text):
    return "".join(
        ch if ch.isalnum() or ch in " .,?!-/" else f"&#{ord(ch)};"
        for ch in text.replace("\n", " ")
    )


def write(out, meta, results):
    (out / "results.json").write_text(
        json.dumps(
            {"meta": meta, "results": results},
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf8",
    )
    lines = [
        "# 共通データ v1 ｜ 評価結果",
        "",
        cell(meta["label"]),
        "",
        f"Seed {meta['seed']} · {meta['device']} · PyTorch {meta['torch']}",
        "",
        "各サンプルの出力、モデルとデータの照合用ハッシュは [results.json](results.json) に記録しています。",
    ]
    if "vq" in results:
        v = results["vq"]
        lines += [
            "",
            "## 1　VQ",
            "",
            f"{v['n']} 枚の平均 PSNR {v['psnr_db']:.2f} dB、前景 PSNR {v['foreground_db']:.2f} dB、MSE {v['mse']:.2f}、輪郭 F1 {v['edge_f1']:.1%}。",
            f"コードブック {v['used']}/{v['size']}（{v['usage']:.2%}）、Perplexity {v['perplexity']:.2f}、最多コードの占有率 {v['top_share']:.1%}。",
            "",
            "![再構成](vq.png)",
        ]
    if "t2t" in results:
        v = results["t2t"]
        lines += [
            "",
            "## 2　T2T",
            "",
            f"EOS 終了 {v['natural_eos']:.1%}、句点等を伴う終了 {v['sentence_eos']:.1%}、3語の繰り返しは平均 {v['repeated_trigrams']:.2f} 回。",
            f"ROCStories {v['nll_n']} 件の続きの NLL は正しい冒頭で {v['nll']:.3f}、入れ替え後は {v['shuffled_nll']:.3f}、差は {v['gap']:+.3f}。",
            "",
            "![損失](loss.png)",
            "",
            "|冒頭|生成された続き|",
            "|---|---|",
        ]
        lines += [
            f"|{cell(r['prompt'])}|{cell(r['continuation'])}|" for r in v["samples"]
        ]
    if "i2t" in results:
        v = results["i2t"]
        lines += [
            "",
            "## 3　I2T",
            "",
            f"学習前の対照は {meta['baseline']}。最初の3行は検証100枚、held_out は未学習の組み合わせを含むテスト15枚です。",
            "",
            "|条件|全物体一致|物体数|色|形|位置|",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name in ["before", "shuffled", "after", "held_out"]:
            lines.append(
                "|"
                + name
                + "|"
                + "|".join(
                    f"{v[name][k]:.1%}"
                    for k in ["exact", "count", "color", "shape", "position"]
                )
                + "|"
            )
        lines += ["", "![属性比較](i2t.png)", "", "**学習後に多い誤り（上位5件）**", ""]
        lines += [
            f"- {k}　{a} → {b or '未検出'}（{n}件）"
            for (k, a, b), n in v["after"]["mistakes"][:5]
        ] or ["該当なし"]
    if "t2i" in results:
        v = results["t2i"]
        lines += [
            "",
            "## 4　T2I",
            "",
            v["prompt"],
            "",
            f"固定シード {v['seed']}、同じ指示の16条件中 {sum(r['exact'] for r in v['samples'])} 条件で全属性が一致しました。",
            "",
            "![CFG と温度](t2i.png)",
        ]
    if "i2i" in results:
        v = results["i2i"]
        lines += [
            "",
            "## 5　I2I",
            "",
            f"{v['n']} 組で改色成功 {v['edit']:.1%}、保持成功 {v['keep']:.1%}、両方成功 {v['joint']:.1%}。",
            "",
            "|物体数|件数|改色成功|対象 MAE|保持領域 MAE|",
            "|---|---:|---:|---:|---:|",
        ]
        for k, r in [("全体", v), *sorted(v["by_count"].items())]:
            lines.append(
                f"|{k}|{r['n']}|{r['edit']:.1%}|{r['edited_mae']:.2f}|{r['kept_mae']:.2f}|"
            )
        lines += ["", "![編集結果](i2i.png)"]
    markdown = "\n".join(lines) + "\n"
    (out / "report.md").write_text(markdown, encoding="utf8")
