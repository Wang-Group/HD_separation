"""Render S65, S73 and S74 from reproduce.py outputs (no instrument connection)."""

from pathlib import Path
import argparse
import csv
import numpy as np
from matplotlib import font_manager
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "results", type=Path, help="Directory containing local_fits.csv and S73.csv"
)
parser.add_argument(
    "--out", type=Path, required=True, help="New directory for PNG and SVG exports"
)
args = parser.parse_args()
folder = args.out
if folder.exists() and any(folder.iterdir()):
    parser.error("Use a new or empty figure output directory")
metals = ["Ni", "Co", "CoMo", "CoV"]
with (args.results / "S73.csv").open(encoding="utf-8") as f:
    values = {
        (r["metal"], r["medium"]): float(r["mean_mV_dec"]) for r in csv.DictReader(f)
    }
summary = np.array([[values[m, sol] for sol in ["H2O", "D2O"]] for m in metals])
points, lines = {}, {}
with (args.results / "local_fits.csv").open(encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["panel"] == "S73":
            continue
        panel = row["panel"][1:]
        slope = float(row["slope_mV_dec"])
        points.setdefault(panel, []).append([float(row["j_mA_cm2"]), slope])
        bounds = np.array([float(row["log10_j_min"]), float(row["log10_j_max"])])
        lines.setdefault(panel, []).append(
            (bounds, float(row["intercept_mV"]) + slope * bounds)
        )
s65 = [np.array(points["65" + k]) for k in "ABCD"]
s74 = [np.array(points["74" + k]) for k in "ABCDEFGH"]
face = (
    "Arial"
    if any(t.name == "Arial" for t in font_manager.fontManager.ttflist)
    else "DejaVu Sans"
)
mpl.rcParams.update(
    {
        "font.family": face,
        "font.size": 10,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.linewidth": 1.25,
        "axes.labelsize": 11,
        "xtick.major.width": 1.15,
        "ytick.major.width": 1.15,
        "xtick.major.size": 3.8,
        "ytick.major.size": 3.8,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
        "axes.unicode_minus": True,
        "legend.frameon": False,
        "axes.labelpad": 3,
    }
)
cc = ["#565656", "#ED9442", "#36A7D5", "#EA459C"]
folder.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update(
    {
        "mathtext.fontset": "custom",
        "mathtext.default": "regular",
        "mathtext.rm": face + ":bold",
        "mathtext.bf": face + ":bold",
        "mathtext.it": face + ":italic:bold",
        "svg.fonttype": "path",
    }
)


def save(fig, n):
    for tx in fig.findobj(mpl.text.Text):
        v = tx.get_text()
        w = (
            v.replace("⁻²", "$^{-2}$")
            .replace("⁻¹", "$^{-1}$")
            .replace("₂", "$_{2}$")
            .replace("₁₀", "$_{10}$")
        )
        if w != v:
            tx.set_text(w)
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer()).transformed(
        fig.dpi_scale_trans
    )
    if not fig.bbox.padded(2).fully_contains(
        bounds.x0, bounds.y0
    ) or not fig.bbox.padded(2).fully_contains(bounds.x1, bounds.y1):
        raise RuntimeError(f"Labels outside S{n}: check the selected font {face}")
    for ext in ["png", "svg"]:
        fig.savefig(folder / f"S{n}.{ext}", dpi=460)
    plt.close(fig)


def letter(fig, x, y, label, fs=15):
    fig.text(x, y, label, fontsize=fs, ha="left", va="top")


fig = plt.figure(figsize=(9.4, 3.96))
a, b = [fig.add_axes([0.087 + 0.5 * k, 0.162, 0.385, 0.787]) for k in (0, 1)]
for k in range(2):
    letter(fig, 0.005 + 0.5 * k, 0.995, "AB"[k])
for x0, k, c0, lab in [(-0.18, 0, "#F281C6", "H₂O"), (0.18, 1, "#5CBFF0", "D₂O")]:
    x = np.arange(4) + x0
    a.bar(x, summary[:, k], width=0.35, color=c0, label=lab)
    for xx, yy in zip(x, summary[:, k]):
        a.text(xx, yy + 4, str(round(yy)), ha="center", va="bottom", size=10)
a.set_xticks(range(4), ["Ni", "Co", "CoMo", "CoV"])
a.set(xlim=(-0.54, 3.54), ylim=(0, 355), ylabel="Tafel slope (mV dec⁻¹)")
a.legend(
    ncol=2,
    loc="upper left",
    fontsize=10,
    handlelength=1.4,
    handletextpad=0.4,
    columnspacing=1,
)
b.plot([70, 330], [70, 330], color="black", lw=0.95, zorder=1)
for i, (u, v) in enumerate(summary):
    b.scatter(u, v, color=cc[i], s=56, zorder=3, edgecolors="white", linewidths=0.55)
    b.annotate(
        metals[i],
        (u, v),
        textcoords="offset points",
        xytext=[(7, 1), (7, -4), (-6, 5), (7, 0)][i],
        va="center",
        ha="right" if i == 2 else "left",
        fontsize=10,
    )
b.set(
    xlim=(75, 330),
    ylim=(75, 330),
    xlabel="Tafel slope in H₂O (mV dec⁻¹)",
    ylabel="Tafel slope in D₂O (mV dec⁻¹)",
)
b.set_xticks([100, 150, 200, 250, 300])
save(fig, 73)


def panelplots(number, series):
    tall = number == 74
    nr = 4 if tall else 2
    fig = plt.figure(figsize=(9.35, 3.53 * nr))
    if tall:
        spots = [
            (0.135, 0.185),
            (0.135, 0.676),
            (0.135, 0.575),
            (0.135, 0.575),
            (0.135, 0.56),
            (0.50, 0.652),
            (0.135, 0.57),
            (0.135, 0.17),
        ]
    else:
        spots = [(0.135, 0.55)] * 4
    for k, d in enumerate(series):
        tag = "ABCDEFGH"[k]
        panel = str(number) + tag
        left = (k % 2) * 0.5
        top = 1 - (k // 2) / nr
        ax = fig.add_axes([left + 0.089, top - 0.824 / nr, 0.393, 0.737 / nr])
        letter(fig, left + 0.003, top - 0.006 / nr, tag)
        ax.plot(d[:, 0], d[:, 1], "-o", color="#2176A8", lw=1.52, ms=3.65)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True, steps=[1, 2, 5, 10]))
        ax.margins(x=0.045, y=0.072)
        if tall and k == 1:
            ax.set_ylim(45, 268)
        if tall and k == 5:
            ax.set_ylim(150, 310)
        if tall and k == 7:
            ax.set_ylim(0, 560)
        x0, y0 = spots[k]
        ia = ax.inset_axes([x0, y0, 0.348, 0.26 if tall and k in (1, 5) else 0.32])
        for j, (x, y) in enumerate(lines[panel]):
            ia.plot(x, y, lw=1.4, color=mpl.colormaps["tab10"](j % 10))
        for spine in ia.spines.values():
            spine.set_linewidth(0.8)
        ia.tick_params(labelsize=6.7, length=1.9, width=0.7, pad=1)
        ia.xaxis.set_major_locator(MaxNLocator(3))
        ia.yaxis.set_major_locator(MaxNLocator(3))
        ia.set_xlabel("log$_{10}$(|j| / mA cm$^{-2}$)", fontsize=7.25, labelpad=0.35)
        ia.set_ylabel("η (mV)", fontsize=7.25, labelpad=1.0)
        ax.set_ylabel("Tafel slope (mV dec$^{-1}$)")
        ax.set_xlabel("Current density (mA cm$^{-2}$)")
        fig.canvas.draw()
        outer = ia.get_tightbbox(fig.canvas.get_renderer()).padded(2)
        hidden = [
            float(x)
            for x, y in d[:, :2]
            if outer.contains(*ax.transData.transform((x, y)))
        ]
        if hidden:
            raise RuntimeError(f"Inset obscures {panel}: {hidden}")
    save(fig, number)


panelplots(65, s65)
panelplots(74, s74)
