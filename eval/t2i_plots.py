"""Headless plots for evaluation 4. The same rate scale is used in every panel."""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

INK = "#142D43"
TEAL = "#007769"


def _header(fig, title, description):
    fig.text(.06, .945, title, fontsize=19, weight="bold", color=INK, va="center")
    fig.text(.06, .894, description, fontsize=11, color="#41576B", va="center")


def plot_grid(images, info, path):
    temps, scales = info["temperatures"], info["cfg_scales"]
    fig = Figure(figsize=(8.5, 9.2), dpi=160)
    _header(fig, "Text to image   /   Fixed prompt",
            f"{info['captions'][0]}     ·     Seed {info['seeds'][0]}     ·     Sample 0")
    axes = fig.subplots(len(temps), len(scales))
    fig.subplots_adjust(left=.12, right=.96, top=.81, bottom=.034, hspace=.055, wspace=.055)
    for (i, j), ax in np.ndenumerate(axes):
        ax.imshow(images[i * len(scales) + j], interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#C9D5DC")
        if i == 0:
            ax.set_title(f"CFG {scales[j]:.1f}", fontsize=11, weight="bold", color=INK, pad=9)
        if j == 0:
            ax.set_ylabel(f"T {temps[i]:.1f}", rotation=0, labelpad=26, va="center",
                          color=TEAL, weight="bold", fontsize=11)
    fig.savefig(path)


def plot_tradeoff(conditions, info, path):
    fig = Figure(figsize=(11, 5.5), dpi=155)
    _header(fig, "Accuracy and pixel variation",
            "Compare the same temperature across panels. Higher pixel variation can also mean more noise.")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.09, right=.965, bottom=.23, top=.77, wspace=.3)
    for t, color, marker in zip(info["temperatures"], (TEAL, "#3F5EAD", "#A95308", "#9A3565"),
                                ("o", "s", "^", "D")):
        rows = sorted((r for r in conditions if r["temperature"] == t), key=lambda r: r["cfg"])
        for ax, k in zip(axes, ("accuracy", "diversity")):
            ys = [r[k] * (100 if k == "accuracy" else 1) for r in rows]
            ax.plot([r["cfg"] for r in rows], ys, color=color, marker=marker,
                    label=f"T = {t:.1f}", ms=6, lw=1.6, alpha=.9)
    axes[0].set_ylabel("All three attributes correct (%)", color=INK)
    axes[1].set_ylabel("Within-prompt RGB distance (MAE / 255)", color=INK)
    for ax in axes:
        ax.set_xlabel("CFG scale", color=INK)
        ax.set_xticks(info["cfg_scales"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4,
               frameon=False, bbox_to_anchor=(.5, .01))
    fig.savefig(path)


def plot_examples(examples, path):
    n = len(examples)
    fig = Figure(figsize=(9.6, 1.25 + n * 1.28), dpi=130)
    fig.text(.04, 1 - .48 / fig.get_figheight(), "First observed example per error class",
             color=INK, weight="bold", fontsize=17)
    for i, (r, image) in enumerate(examples):
        y = 1 - (1.55 + 1.28 * i) / fig.get_figheight()
        h = 1 / fig.get_figheight()
        ax = fig.add_axes([.04, y-h/2, 1/9.6, h])
        ax.imshow(image, interpolation="nearest")
        ax.set_axis_off()
        pred = " / ".join(r[k+"_pred"] for k in ("color", "shape", "pos"))
        fig.text(.17, y+.25*h, r["outcome"], weight="bold", color=TEAL, size=11)
        fig.text(.17, y-.06*h, f"Prompt    {r['caption']}", color=INK, size=10)
        fig.text(.17, y-.36*h, "Detected    " + (pred if r["color_pred"] else "none"),
                 color=INK, size=10)
        fig.text(.72, y+.14*h, f"T {r['temperature']}   /   CFG {r['cfg']}", color=INK, size=10)
        fig.text(.72, y-.16*h, f"Seed {r['seed']}   ·   Sample {r['sample']}", color=INK, size=10)
    fig.savefig(path)


def plot_metrics(info, path):
    temps, scales = info["temperatures"], info["cfg_scales"]
    metrics = info["metrics"]
    n = next(iter(metrics.values()))["n"]
    fig = Figure(figsize=(12.8, 8.4), dpi=145)
    _header(fig, "Prompt accuracy and variation",
            f"{len(info['captions'])} prompts   ×   {len(info['seeds'])} seed(s)   ×   "
            f"{info['n_per_cell']} draws   =   {n} images per setting")
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=.07, right=.97, top=.79, bottom=.12, hspace=.52, wspace=.28)
    panels = [("accuracy", "All three attributes"), ("color", "Color"), ("shape", "Shape"),
              ("pos", "Position"), ("undetected", "No detection"), ("diversity", "RGB distance")]
    for ax, (key, title) in zip(axes.flat, panels):
        values = np.array([[metrics[f"T={t},cfg={s}"][key] for s in scales] for t in temps], dtype=float)
        ax.set_title(title, color=INK, fontsize=12, pad=10, weight="bold")
        if np.isnan(values).all():
            ax.axis("off")
            ax.text(.5, .5, "Requires ≥ 2 draws per prompt", ha="center", color=INK)
            continue
        distance = key == "diversity"
        vmax = max(.001, values.max()) if distance else 1
        dark = {"undetected": "#A33926", "diversity": "#523C98"}.get(key, "#005C54")
        cmap = LinearSegmentedColormap.from_list(key, ["#F3F7FA", dark])
        ax.imshow(values, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        for (i, j), v in np.ndenumerate(values):
            ax.text(j, i, f"{v:.4f}" if distance else f"{v:.1%}", ha="center", va="center",
                    color="white" if v / vmax >= .55 else INK, fontsize=10)
        ax.set_xticks(range(len(scales)), scales)
        ax.set_yticks(range(len(temps)), temps)
        ax.set_xlabel("CFG scale", color=INK)
        ax.set_ylabel("Temperature", color=INK)
        ax.tick_params(length=0, pad=5, labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.07, .026, "Rates use 0–100%.  RGB distance is mean pairwise pixel MAE / 255 "
             "(shading from 0 to observed maximum).", color="#41576B", fontsize=10)
    fig.savefig(path)
