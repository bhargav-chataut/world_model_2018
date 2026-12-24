"""Figures for the README, drawn directly from forecasts and paired returns."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

PAPER = "#F8F8F2"
INK = "#142D2A"
GREY = "#50655F"
TEAL = "#007758"
ORANGE = "#BA4F28"
GRID = "#D7DED7"


def frame_panel(rows, seed, anchor, pct, path):
    fig = plt.figure(figsize=(11, 8.2), facecolor=PAPER)

    def text(x, y, s, size=11, color=INK, bold=False, align="left"):
        fig.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            ha=align,
        )

    text(0.044, 0.949, "WORLD MODELS     /     CARRACING", 10, TEAL, True)
    text(
        0.955,
        0.949,
        f"TRACK  {seed}     /     FRAME  {anchor}",
        10,
        GREY,
        True,
        "right",
    )
    text(0.044, 0.886, "Ten steps into the future", 24, INK, True)
    text(
        0.044,
        0.845,
        "The predictors see 32 frames of history and the next ten controls. Future frames stay hidden.",
        11,
        GREY,
    )
    w = 0.176
    columns = [
        (0.18, "Actual", "Camera", INK),
        (0.383, "Reconstruction", "VAE of actual frame", GREY),
        (0.586, "LSTM", "Original checkpoint", ORANGE),
        (0.789, "MDN-RNN", "Mixture mean", TEAL),
    ]
    for col, (x, name, sub, color) in enumerate(columns):
        text(x, 0.78, name, 14, color, True)
        text(x, 0.751, sub, 9.4, GREY)
        for j, step in enumerate((1, 5, 10)):
            top = 0.732 - 0.22 * j
            ax = fig.add_axes([x, top - 0.207, w, 0.207])
            ax.imshow(rows[col][j], interpolation="nearest")
            ax.set_axis_off()
            if col == 0:
                text(0.045, top - 0.10, f"+{step}", 19, INK, True)
                text(0.045, top - 0.131, f"{step * 20} ms", 10, GREY)
    text(
        0.045,
        0.038,
        f"Example near the {pct}th percentile of 10-step change in the encoded state. Selected by motion, before comparing errors.",
        9,
        GREY,
    )
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def dashboard(pred, ctrl, path):
    fig = plt.figure(figsize=(12, 5.2), facecolor=PAPER)
    fig.text(0.045, 0.90, "Forecast error", fontsize=18, weight="bold", color=INK)
    fig.text(0.54, 0.90, "Driving return", fontsize=18, weight="bold", color=INK)
    fig.text(
        0.045,
        0.84,
        "Moving drives  /  mean latent squared error",
        fontsize=10,
        color=GREY,
    )
    fig.text(
        0.54, 0.84, "Three controllers on the same 12 tracks", fontsize=10, color=GREY
    )
    a = fig.add_axes([0.097, 0.20, 0.37, 0.49])
    b = fig.add_axes([0.59, 0.20, 0.37, 0.49])
    for ax in (a, b):
        ax.set_facecolor(PAPER)
        for line in ax.spines.values():
            line.set_visible(False)
        ax.tick_params(axis="both", colors=GREY, labelsize=9, length=0, pad=7)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
    for k, color, label, marker, style in [
        ("hold", GREY, "Last state", "s", "--"),
        ("lstm", ORANGE, "LSTM", "^", "-"),
        ("mdn", TEAL, "MDN-RNN", "o", "-"),
    ]:
        line = [pred["moving"][str(h)]["latent_" + k] for h in [1, 5, 10]]
        a.plot(
            [1, 5, 10],
            line,
            marker=marker,
            lw=2.2,
            ms=6,
            color=color,
            label=label,
            ls=style,
        )
    a.set_xticks([1, 5, 10], ["1 step", "5 steps", "10 steps"])
    a.set_yticks([0, 0.02, 0.04, 0.06])
    a.set_ylim(-0.002, 0.068)
    a.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    a.legend(
        loc="lower left",
        bbox_to_anchor=(-0.04, 1.02),
        ncol=3,
        frameon=False,
        fontsize=9,
        handlelength=1.6,
        columnspacing=1.25,
    )
    models = ["vision", "reservoir", "memory"]
    values = np.array([ctrl[m]["per_seed"] for m in models])
    for triplet in values.T:
        b.plot([0, 1, 2], triplet, color="#BBC6C0", lw=1, alpha=0.8, zorder=1)
    for i, c in enumerate([GREY, ORANGE, TEAL]):
        b.scatter(
            [i] * 12,
            values[i],
            c=c,
            s=22,
            alpha=0.85,
            zorder=2,
            edgecolors=PAPER,
            linewidths=0.6,
        )
        b.plot([i - 0.16, i + 0.16], [values[i].mean()] * 2, color=c, lw=3.5, zorder=3)
        b.text(
            i,
            1.075,
            f"{values[i].mean():.1f}",
            transform=b.get_xaxis_transform(),
            ha="center",
            weight="bold",
            color=c,
            fontsize=11,
        )
    b.set_xticks([0, 1, 2], ["Vision", "Random memory", "Learned memory"])
    b.set_xlim(-0.32, 2.32)
    fig.text(
        0.045,
        0.055,
        "Lower is better. Each point averages 360 forecasts.",
        fontsize=9,
        color=GREY,
    )
    fig.text(
        0.54,
        0.055,
        "Higher is better. Lines pair tracks. Bars show means.",
        fontsize=9,
        color=GREY,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def publish(run, dest):
    import json

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    metrics = Path(run) / "metrics"
    for pct in [50, 90]:
        with np.load(metrics / f"example_{pct}.npz") as e:
            frame_panel(
                [e[k] for k in ("actual", "reconstruction", "lstm", "mdn")],
                int(e["seed"]),
                int(e["anchor"]),
                pct,
                dest / f"forecast_{pct}.png",
            )
    dashboard(
        *[
            json.loads((metrics / f"{k}_summary.json").read_text())
            for k in ["prediction", "driving"]
        ],
        dest / "benchmark.png",
    )
