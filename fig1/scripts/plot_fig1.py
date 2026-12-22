"""Fig. 1: the same 36 x 36 km window of the Vega Baja flood (EMSR388, Sep 2019) in five flood datasets.
Inputs: cache/grids.npz (build_grids.py), cache/basemap_osm.npz (build_osm_basemap.py).
pi = sum of positive fractions over labelled cells (valid > 0.5) / number of labelled cells, each dataset's own
labelled area inside the window. Output figures/fig1_vegabaja.{pdf,png}."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import Patch, Polygon, Rectangle
from matplotlib.patheffects import withStroke
from matplotlib.transforms import Bbox


def hexrgb(h): return tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))


INK = "#222222"
LAB, FLOOD, PERM = hexrgb("#8D6544"), hexrgb("#56B4E9"), hexrgb("#0173B2")  # dry brown, light blue, blue (seaborn colorblind)
WATER_GREY = tuple((255 - 0.42 * (255 - 0x79)) / 255 for _ in range(3))  # basemap water tint (build_osm_basemap.py)
TEXT_W, PT, WKM, SKM, PAD, GAP = 7.16, 10, 36.0, 10.0, 0.03, 0.10
DS = [("mmflood", "MMFlood [1]", "14 Sep 2019"), ("cems", "CEMS [2]", "16 Sep 2019"),
      ("worldfloods", "WorldFloods [3]", "18 Sep 2019"), ("sen1floods11", "Sen1Floods11 [4]", "18 Sep 2019"),
      ("floodplanet", "FloodPlanet [5]", "18 Sep 2019")]  # by label date; [n] = reference number in the paper
SEPARATE_PW = ("mmflood", "cems")  # datasets with a separate permanent water class; drawn from OSM water, display only


def main():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "TeX Gyre Termes",
                         "Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": PT,
                         "axes.titlesize": PT, "legend.fontsize": PT, "pdf.fonttype": 42, "axes.titlepad": 3,
                         "legend.frameon": False, "legend.borderaxespad": 0, "legend.borderpad": 0,
                         "legend.handletextpad": 0.4, "text.color": INK})
    g = np.load("cache/grids.npz"); base = np.load("cache/basemap_osm.npz")["rgb"] / 255.0
    ax_w = (TEXT_W - 2 * PAD - 4 * GAP) / 5
    leg_in, leg_gap, title_in = 0.18, 0.08, 0.50
    H = PAD + leg_in + leg_gap + ax_w + title_in
    fig = plt.figure(figsize=(TEXT_W, H)); axes = []
    for i, (key, name, date) in enumerate(DS):
        ax = fig.add_axes([(PAD + i * (ax_w + GAP)) / TEXT_W, (PAD + leg_in + leg_gap) / H, ax_w / TEXT_W, ax_w / H]); axes.append(ax)
        vg, fg = g[f"vg_{key}"], g[f"fg_{key}"]; s = vg > 0.5; pi = fg[s].sum() / s.sum()
        rgba = np.zeros(vg.shape + (4,), np.float32); lab = vg > 0.05
        rgba[lab] = (*LAB, 1); rgba[(fg > 0.08) & lab] = (*FLOOD, 1)
        if key in SEPARATE_PW:
            rgba[(g["pw_osm"] > 0.08) & lab & ~(fg > 0.08)] = (*PERM, 1)
        ext = [0, WKM, 0, WKM]
        ax.imshow(base, origin="upper", extent=ext, interpolation="bilinear")
        ax.imshow(rgba, origin="upper", extent=ext, interpolation="nearest")
        ax.set_xlim(0, WKM); ax.set_ylim(0, WKM); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.set_title(f"{name}\n$\\pi$ = {100 * pi:.0f} %", linespacing=1.15)
        ax.text(WKM - 1.5, WKM - 0.15, date, ha="right", va="top",  # label date, top right
                path_effects=[withStroke(linewidth=2, foreground=tuple(base[5, 5]))])
        print(f"{name:17s} pi = {pi:.4f}, labelled {s.sum() * 0.0025:.1f} km2")
    a = axes[-1]; x0, yb = WKM - 1.5 - SKM, 2.0
    a.plot([x0, x0 + SKM], [yb, yb], color=INK, lw=1.5, solid_capstyle="butt")
    for x in (x0, x0 + SKM): a.plot([x, x], [yb, yb + 1.2], color=INK, lw=1.0, solid_capstyle="butt")
    a.text(x0 + SKM / 2, yb + 1.8, f"{SKM:.0f} km", ha="center", va="bottom")

    class SplitHandler(HandlerBase):  # "not labelled": box split diagonally into the basemap's land and water grey
        def create_artists(self, legend, orig, x0, y0, w, h, fs, trans):
            lo = Polygon([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h]], closed=True, facecolor=WATER_GREY, edgecolor="none", transform=trans)
            hi = Polygon([[x0, y0], [x0, y0 + h], [x0 + w, y0 + h]], closed=True, facecolor=tuple(base[5, 5]), edgecolor="none", transform=trans)
            fr = Rectangle((x0, y0), w, h, facecolor="none", edgecolor="#9A9A9A", linewidth=0.5, transform=trans)
            return [hi, lo, fr]
    nl = Patch(label="not labelled")
    handles = [Patch(facecolor=LAB, label="labelled, dry"), Patch(facecolor=FLOOD, label="flood / water"),
               Patch(facecolor=PERM, label="separate permanent water"), nl]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, PAD / H), ncol=4, handleheight=0.8,
               handlelength=1.2, columnspacing=1.6, handler_map={nl: SplitHandler()})
    os.makedirs("figures", exist_ok=True)
    tb = fig.get_tightbbox(fig.canvas.get_renderer()); w, h = fig.get_size_inches()
    bb = Bbox([[0, max(tb.y0, 0)], [w, min(tb.y1 + 2.5 / 72, h)]])  # crop top and bottom to the ink, keep the print width
    fig.savefig("figures/fig1_vegabaja.pdf", dpi=400, bbox_inches=bb); fig.savefig("figures/fig1_vegabaja.png", dpi=300, bbox_inches=bb)
    print(f"saved figures/fig1_vegabaja.pdf/.png, {w:.2f} x {bb.height:.2f} in")


if __name__ == "__main__":
    main()
