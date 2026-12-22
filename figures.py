"""Figures 2 and 3 of the paper.

Fig. 2: scores of one fixed model (recall 0.70, specificity 0.95) as the flood prevalence changes.
Fig. 3: change in precision (split into prevalence part and difficulty part) and in specificity of the
same maps under each curation rule; from results/scores_pooled.csv.
Usage: python figures.py [--results results] [--out figures]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox

COL_W, PT, INK = 3.5, 10, "#222222"
CB = {"blue": "#0173B2", "orange": "#DE8F05", "green": "#029E73", "red": "#D55E00", "purple": "#CC78BC",
      "pink": "#FBAFE4"}  # seaborn "colorblind"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "TeX Gyre Termes",
                     "Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": PT, "axes.titlesize": PT, "axes.labelsize": PT, "xtick.labelsize": PT, "ytick.labelsize": PT,
                     "legend.fontsize": PT, "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "axes.titlepad": 3, "axes.labelpad": 2, "legend.frameon": False,
                     "legend.borderaxespad": 0, "legend.borderpad": 0, "legend.handletextpad": 0.4,
                     "legend.columnspacing": 1.0, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.edgecolor": INK})


def precision(tpr, tnr, pi):
    return pi * tpr / (pi * tpr + (1 - pi) * (1 - tnr))


def save(fig, path):
    """Crop top and bottom to the ink, keep the full print width."""
    tb = fig.get_tightbbox(fig.canvas.get_renderer()); w, h = fig.get_size_inches()
    bb = Bbox([[0, max(tb.y0, 0)], [w, min(tb.y1 + 2.5 / 72, h)]])
    for ext, dpi in (("pdf", 400), ("png", 300)):
        fig.savefig(f"{path}.{ext}", dpi=dpi, bbox_inches=bb)
    plt.close(fig)


def fig2(out):
    tpr, tnr = 0.70, 0.95
    p = np.linspace(0.005, 0.6, 600)
    TP, FN, FP, TN = p * tpr, p * (1 - tpr), (1 - p) * (1 - tnr), (1 - p) * tnr
    mcc = (TP * TN - FP * FN) / np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    lines = [("Precision", TP / (TP + FP), CB["blue"], "-", 6),
             ("F1", 2 * TP / (2 * TP + FP + FN), CB["purple"], "-", 5),
             ("IoU", TP / (TP + FP + FN), CB["pink"], "-", 4),
             ("OA", TP + TN, CB["red"], "-", 2),
             ("MCC", mcc, CB["green"], "-", 3),
             ("BA", np.full_like(p, (tpr + tnr) / 2), CB["red"], "--", 1),
             ("Youden's $J$", np.full_like(p, tpr + tnr - 1), CB["orange"], "--", 1)]
    W = COL_W; l_in, r_in, b_in, t_in = 0.46, 0.12, 0.42, 0.08
    side = W - l_in - r_in; H = b_in + side + t_in
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([l_in / W, b_in / H, side / W, side / H])
    for name, y, colour, ls, z in lines:
        ax.plot(p, y, color=colour, ls=ls, lw=1.2, label=name, zorder=z)
    ax.set_xlim(0, 0.6); ax.set_ylim(0, 1.0)
    ax.set_yticks(np.arange(0, 1.01, 0.2)); ax.set_yticklabels([f"{v:.1f}" for v in np.arange(0, 1.01, 0.2)])
    ax.set_xticks(np.arange(0, 0.61, 0.1)); ax.set_xticklabels([str(10 * k) for k in range(7)])
    ax.set_xlabel(r"Flood prevalence $\pi$ (%)"); ax.set_ylabel("Score")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.07), ncol=2, handlelength=2.0, columnspacing=0.8, handletextpad=0.5)
    save(fig, out / "fig2_scores_vs_prevalence")


def fig3(results, out):
    d = pd.read_csv(results / "scores_pooled.csv").set_index(["detector", "rule"])
    order = ["C2", "C1", "C3", "C4", "C5"]  # by resulting prevalence
    lab = {"C2": "Crop to\nflood box", "C1": "Permanent\nwater as flood", "C3": "Drop flood-\nfree tiles",
           "C4": "Drop tiles\n< 1 % flood", "C5": "Drop tiles\n< 2 % flood"}
    C_PREV, C_DIFF, C_SPEC = CB["orange"], CB["blue"], "#B8B8B8"
    Hb, OFF = 0.27, 0.15  # bar height and offset of the two bars of a rule
    W, H = COL_W, COL_W + 0.12
    l_in, r_in, t_in, leg_in, xl_in = 0.86, 0.05, 0.24, 0.40, 0.40
    b_in = leg_in + 0.10 + xl_in
    GAP = 0.10; pw = (W - l_in - r_in - GAP) / 2
    fig = plt.figure(figsize=(W, H))
    axes = [fig.add_axes([(l_in + i * (pw + GAP)) / W, b_in / H, pw / W, 1 - (b_in + t_in) / H]) for i in range(2)]
    ys = np.arange(len(order))[::-1].astype(float)
    for i, (ax, (det, title)) in enumerate(zip(axes, [("otsu", "Otsu threshold"), ("unet", "U-Net")])):
        r0 = d.loc[(det, "R0")]
        for y, rule in zip(ys, order):
            r1 = d.loc[(det, rule)]
            a, b = (r0.Recall, r0.Specificity), (r1.Recall, r1.Specificity)
            prev = 0.5 * (precision(*a, r1.pi) - precision(*a, r0.pi) + precision(*b, r1.pi) - precision(*b, r0.pi))
            diff = 0.5 * (precision(*b, r0.pi) - precision(*a, r0.pi) + precision(*b, r1.pi) - precision(*a, r1.pi))
            net = precision(*b, r1.pi) - precision(*a, r0.pi)
            assert abs(prev + diff - net) < 1e-12 and abs(net - (r1.Precision - r0.Precision)) < 1e-6
            ax.barh(y + OFF, prev, Hb, color=C_PREV)
            ax.barh(y + OFF, diff, Hb, left=prev if (prev > 0 and diff > 0) else 0, color=C_DIFF)
            ax.plot(net, y + OFF, "o", color="k", ms=3.5, zorder=3)
            ax.barh(y - OFF, r1.Specificity - r0.Specificity, Hb, color=C_SPEC)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_title(title)
        ax.set_xlim(-0.18, 0.36); ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xticks([0, 0.2]); ax.set_xticklabels(["0", "0.2"]); ax.set_xticks([-0.1, 0.1, 0.3], minor=True)
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_yticks(ys); ax.set_yticklabels([])
        if i == 0:  # rule name, and below it its prevalence one point smaller
            for y, r in zip(ys, order):
                kw = dict(xy=(0, y), xycoords=("axes fraction", "data"), textcoords="offset points", ha="right", linespacing=1.05)
                ax.annotate(lab[r], xytext=(-3.5, -4), va="bottom", **kw)
                ax.annotate(f"$\\pi$ = {d.loc[('unet', r)].pi * 100:.1f} %", xytext=(-3.5, -4), va="top", fontsize=PT - 1, **kw)
    fig.text((l_in + pw + GAP / 2) / W, (leg_in + 0.10) / H, "Score change relative to no curation", ha="center", va="bottom")
    handles = [Patch(color=C_DIFF), Patch(color=C_SPEC), Patch(color=C_PREV), Line2D([], [], ls="", marker="o", color="k", ms=3.5)]
    labels = ["Precision difficulty part", "Specificity change", "Precision prevalence part", "Precision net change"]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.02 / H), ncol=2, handlelength=1.0, columnspacing=0.4)
    save(fig, out / "fig3_precision_specificity")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig2(out)
    fig3(Path(a.results), out)
