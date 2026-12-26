"""Figures of the paper. All data come from a recorded run, whose directory is never written to; the schematic uses closed formulas only.
Usage: python -m qresearch.betting.figures <run directory> <output directory>

Every figure is drawn at its printed width (6.69 in), so font sizes are the printed ones and match the 9 pt captions.
The three colours were checked for colour-blind readers; markers and line styles repeat the distinction."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .simulate import next_order

BLUE, ORANGE, GREEN, GREY, LIGHT = "#0072B2", "#D55E00", "#009E73", "#666666", "#DDDDDD"
WIDTH = 6.69                                                                                              # \textwidth of the paper, inches
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "custom",
         "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold", "pdf.fonttype": 42, "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "legend.frameon": False, "legend.handlelength": 1.6, "legend.labelspacing": .35,
         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7, "xtick.minor.size": 0, "ytick.minor.size": 0}


def _cell(cells, run, tag, c=None):
    return next(x for x in cells if x["run"] == run and x["tag"] == tag and x["c"] == c)


def _grid(*axes):
    for ax in axes:
        ax.grid(True, which="major", color=LIGHT, lw=.5, ls=(0, (4, 3))); ax.set_axisbelow(True)


def _decades(ax, lo, hi, step=1):
    ax.set_xticks([10.0 ** k for k in range(lo, hi + 1, step)]); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def _save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def mechanism(out: Path) -> None:
    """Schematic of hidden and visible perturbations; panel (b) draws the closed formulas of the paper for r = 0.6, no data."""
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(WIDTH, 2.3), gridspec_kw={"width_ratios": [1, 1.15, 1]}, layout="constrained")
    arrow = lambda ax, v, col: ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>,head_width=.22,head_length=.45", color=col, lw=1.5, shrinkA=0, shrinkB=0))
    t = np.linspace(0, np.pi, 300); lo = -.16
    for ax in (a, c):                                                                                     # upper half of a section through the Bloch ball
        ax.plot(np.cos(t), np.sin(t), color="k", lw=.7); ax.plot([-1, 1], [0, 0], color="k", lw=.7); ax.set_aspect("equal"); ax.set_anchor("N"); ax.axis("off"); ax.set_xlim(-1.06, 1.06); ax.set_ylim(lo - .22, 1.13)
    r, d = .6, .4
    a.plot([0, 0], [0, 1], ":", color="k", lw=1.1); a.plot([-.72, .72], [r, r], "--", color="k", lw=.9)
    for x, col, lab, dx, ha in ((-d, BLUE, r"$\rho_-$", 0, "center"), (0, "k", r"$\rho_0$", .05, "left"), (d, ORANGE, r"$\rho_+$", 0, "center")):
        arrow(a, (x, r), col); a.text(x + dx, r + .05, lab, ha=ha, va="bottom")
    a.text(0, lo, "same outcome distribution\non the dashed line", va="center", ha="center", fontsize=8.5, linespacing=1.1); a.set_title(r"(a) hidden change: $\sqrt{n}$")
    phi, q = np.linspace(0, .8, 200), .6
    b.plot(phi[1:], np.ones_like(phi[1:]), ":", color="k", lw=1.3); b.text(.03, .955, "information, pure state", va="top", fontsize=8.5)
    b.plot(phi, q ** 2 * np.sin(phi) ** 2 / (1 - q ** 2 * np.cos(phi) ** 2), color=BLUE, lw=1.8, label="information, $r=0.6$")
    b.plot(phi, q * np.arctanh(q) * (1 - np.cos(phi)), "--", color=ORANGE, lw=1.8, label="loss (nats), $r=0.6$"); b.legend(loc="center left", bbox_to_anchor=(-.01, .56), borderpad=0)
    b.set_xlim(0, .8); b.set_ylim(0, 1.06); b.set_xticks([0, .2, .4, .6, .8]); b.set_yticks([0, .5, 1]); b.set_xlabel(r"tilt $\varphi$ (radians)"); b.set_title("(b) no loss, no information")
    e, z1, z2 = .5, .12, .78; m = np.array([e, (z1 + z2) / 2]); u = m / np.linalg.norm(m)
    c.plot([0, u[0]], [0, u[1]], ":", color="k", lw=1.1); c.plot([e, e], [z1, z2], color=GREEN, lw=4, alpha=.35, solid_capstyle="butt")
    for z, col, lab, pos, ha, va in ((z1, BLUE, r"$\rho(s_-)$", (e + .05, z1), "left", "center"), (z2, ORANGE, r"$\rho(s_+)$", (e - .08, z2 + .02), "right", "center")):
        v = np.array([e, z]); f = u * (v @ u); arrow(c, v, col); c.plot([v[0], f[0]], [v[1], f[1]], "--", color="k", lw=.9); c.plot(*f, "o", ms=4, color=col, mec="k", mew=.5); c.text(*pos, lab, ha=ha, va=va)
    c.text(0, lo, "different projections\non the measured axis", va="center", ha="center", fontsize=8.5, linespacing=1.1); c.set_title(r"(c) visible change: $\log\,n$")
    _save(fig, out, "fig0_mechanism")


def main(run_dir: str, out_dir: str) -> None:
    cells = json.loads((Path(run_dir) / "result.json").read_text(encoding="utf-8"))["cells"]
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); plt.rcParams.update(STYLE)
    mechanism(out)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 2.6), layout="constrained")
    u = _cell(cells, "R1", "r=0.6 Z", "1"); n = np.array(u["n"], float)
    ax.loglog(n, u["predicted"] * np.sqrt(n), "-", lw=1.2, color="k", label="leading term"); ax.loglog(n, u["mean"], "o", ms=4, color=BLUE, label="simulated mean")
    ax.set_title("measurement learned"); ax.set_xlabel("rounds $n$"); ax.set_ylabel("regret (nats)"); ax.legend(loc="upper left"); ax.set_yticks([1e2, 1e3, 1e4, 1e5]); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator()); _decades(ax, 3, 8)
    for p, col, mk in ((.8, GREEN, "^"), (.65, BLUE, "o"), (.95, ORANGE, "s")):
        k = _cell(cells, "R2", f"p={p}"); m = np.array(k["n"], float); bx.semilogx(m, k["mean"][0] + .5 * np.log(m / m[0]), "-", lw=1.2, color="k"); bx.semilogx(m, k["mean"], mk, ms=4, color=col, label=f"$p={p}$")
    bx.set_title("only the odds learned"); bx.set_xlabel("rounds $n$"); bx.set_ylabel("regret (nats)"); bx.legend(loc="upper left"); bx.set_ylim(2.5, 7); bx.set_yticks([3, 4, 5, 6, 7]); _decades(bx, 3, 5); _grid(ax, bx)
    _save(fig, out, "fig1_rates")

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3), sharey=True, layout="constrained"); styles = {0.3: BLUE, 0.6: GREEN, 0.9: ORANGE}
    for s, col in styles.items():
        for axis, mk, fill, ls in (("Z", "o", col, "-"), ("tilted", "^", "white", "--")):
            x = _cell(cells, "R1", f"r={s} {axis}", "1"); n = np.array(x["n"], float); r = np.array(x["kw"]["r"]); C = x["predicted"]; y = np.array(x["mean"]) / np.sqrt(n) / C
            two = 1 + 4 * next_order(r) / C * n ** -.25; axes[0].semilogx(n[n >= 1e6], two[n >= 1e6], ls, lw=1.1, color=col)
            axes[0].errorbar(n[-1], y[-1], 2 * x["sem"][-1] / np.sqrt(n[-1]) / C, color=col, lw=1, capsize=2); axes[0].semilogx(n, y, mk, ms=4, color=col, mfc=fill, mew=.9)
    for F, col, mk in ((0.6, BLUE, "o"), (0.75, GREEN, "^"), (0.9, ORANGE, "s")):
        x = _cell(cells, "R3", f"F={F} unknown", "1"); n = np.array(x["n"], float); y = np.array(x["mean"]) / np.sqrt(n) / x["predicted"]
        axes[1].errorbar(n[-1], y[-1], 2 * x["sem"][-1] / np.sqrt(n[-1]) / x["predicted"], color=col, lw=1, capsize=2); axes[1].semilogx(n, y, mk, ms=4, color=col, label=f"$F={F}$")
    for ax, t in zip(axes, ("qubit, unknown Bloch vector", "isotropic states, unknown direction")):
        ax.axhline(1, color="k", lw=.8); ax.plot([1.6e8, 2.4e8, 2.4e8, 1.6e8], [.9, .9, 1.1, 1.1], color="k", lw=1.1); ax.set_title(t); ax.set_xlabel("rounds $n$"); ax.set_ylim(.2, 1.42); ax.set_yticks([.2, .4, .6, .8, 1, 1.2]); _decades(ax, 3, 8)
    _grid(*axes); axes[0].set_ylabel("regret / leading term"); axes[1].legend(loc="lower right")
    h = [Line2D([], [], marker="o", ls="", ms=5, color=c, label=f"$r={s}$") for s, c in styles.items()] + [Line2D([], [], marker=m, ls=l, lw=1.1, ms=4, color=GREY, mfc=f, label=t) for m, l, f, t in (("o", "-", GREY, "along $z$"), ("^", "--", "white", "tilted"))]
    axes[0].legend(handles=h, loc="upper left", ncol=2, columnspacing=1.4, borderpad=.1)
    _save(fig, out, "fig2_constants")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 2.95), layout="constrained"); g = np.log(2) + .9 * np.log(.9) + .1 * np.log(.1)
    for tag, c, col, mk, lab in (("F=0.9 known", None, ORANGE, "s", "direction known, $F$ learned"), ("F=0.9 unknown", "best", GREEN, "^", "direction learned, $c=c_*$"),
                                 ("F=0.9 unknown", "1", BLUE, "o", "direction learned, $c=1$")):
        x = _cell(cells, "R3s", tag, c); n = np.array(x["n"], float); part = lambda key: 1 - np.array(x[key]) / (n * g)
        ax.loglog(n, x["mean"], mk + "-", ms=4, lw=1.2, color=col, label=lab); ax.fill_between(n, x["q05"], x["q95"], color=col, alpha=.13, lw=0)
        bx.semilogx(n, part("mean"), mk + "-", ms=4, lw=1.2, color=col); bx.fill_between(n, part("q95"), part("q05"), color=col, alpha=.13, lw=0)
    ax.loglog(n, n * g, "-", lw=1.2, color="k", label="evidence $n\\,g$, state known"); ax.set_title("evidence lost"); ax.set_xlabel("rounds $n$"); ax.set_ylabel("regret (nats)"); ax.set_yticks([1, 10, 100, 1e3, 1e4]); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    bx.axhline(0, color="k", lw=.8); bx.set_ylim(-1, 1.05); bx.set_yticks([-1, -.5, 0, .5, 1]); bx.set_title("evidence that remains"); bx.set_xlabel("rounds $n$"); bx.set_ylabel("fraction of $n\\,g$")
    _decades(ax, 1, 5); _decades(bx, 1, 5); _grid(ax, bx); fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=2, columnspacing=2.5)
    _save(fig, out, "fig3_entanglement")


if __name__ == "__main__":
    main(*sys.argv[1:3])
