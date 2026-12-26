"""Figures of the paper, drawn only from a recorded run; the run directory is never written to.
Usage: python -m qresearch.betting.figures <run directory> <output directory>"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .simulate import next_order

BLUE, ORANGE, GREEN, PURPLE, GREY = "#0072B2", "#D55E00", "#009E73", "#8E5AA8", "#777777"


def _cell(cells, run, tag, c=None):
    return next(x for x in cells if x["run"] == run and x["tag"] == tag and x["c"] == c)


def _save(fig, out, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def main(run_dir: str, out_dir: str) -> None:
    cells = json.loads((Path(run_dir) / "result.json").read_text(encoding="utf-8"))["cells"]
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})

    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    u, k = _cell(cells, "R1", "r=0.6 Z", "1"), _cell(cells, "R2", "p=0.8"); n, m = np.array(u["n"], float), np.array(k["n"], float)
    ax.loglog(n, u["mean"], "o", ms=4, color=BLUE, label="measurement must be learned")
    ax.loglog(n, u["predicted"] * np.sqrt(n), "-", lw=1, color=BLUE, label=r"derived leading term $\propto\sqrt{n}$")
    ax.loglog(m, k["mean"], "s", ms=4, color=ORANGE, label="only the odds must be learned")
    ax.loglog(m, k["mean"][0] + .5 * np.log(m / m[0]), "-", lw=1, color=ORANGE, label=r"$\frac{1}{2}\ln n$ + offset fixed at the first point")
    ax.set_ylim(1, None)
    ax.set_xlabel("rounds $n$"); ax.set_ylabel("regret (nats)"); ax.legend(fontsize=7.5); _save(fig, out, "fig1_rates")

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), sharey=True)
    styles = {0.3: BLUE, 0.6: GREEN, 0.9: ORANGE}
    for s, col in styles.items():
        for axis, mk in (("Z", "o"), ("tilted", "^")):
            x = _cell(cells, "R1", f"r={s} {axis}", "1"); n = np.array(x["n"], float); r = np.array(x["kw"]["r"]); C = x["predicted"]
            axes[0].semilogx(n, np.array(x["mean"]) / np.sqrt(n) / C, mk, ms=3.5, color=col, label=f"$r={s}$" + (" tilted" if axis == "tilted" else ""))
            two = 1 + 4 * next_order(r) / C * n ** -.25; axes[0].semilogx(n[n >= 1e6], two[n >= 1e6], "--" if axis == "Z" else ":", lw=1, color=col)
            axes[0].errorbar(n[-1], x["mean"][-1] / np.sqrt(n[-1]) / C, 2 * x["sem"][-1] / np.sqrt(n[-1]) / C, color=col, lw=1, capsize=2)
    for F, col in ((0.6, BLUE), (0.75, GREEN), (0.9, ORANGE)):
        x = _cell(cells, "R3", f"F={F} unknown", "1"); n = np.array(x["n"], float)
        axes[1].semilogx(n, np.array(x["mean"]) / np.sqrt(n) / x["predicted"], "o", ms=3.5, color=col, label=f"$F={F}$")
        axes[1].errorbar(n[-1], x["mean"][-1] / np.sqrt(n[-1]) / x["predicted"], 2 * x["sem"][-1] / np.sqrt(n[-1]) / x["predicted"], color=col, lw=1, capsize=2)
    for ax, t in zip(axes, ("qubit, unknown direction ($c=1$)", "entangled, unknown direction ($c=1$)")):
        ax.axhline(1, color="k", lw=.6); ax.errorbar(1.9e8, 1, .1, color="k", lw=1.2, capsize=3)
        ax.set_title(t, fontsize=9); ax.set_xlabel("rounds $n$"); ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3); ax.set_ylim(.2, 1.3)
    axes[0].set_ylabel("regret / leading term"); axes[0].text(.02, .97, "broken lines: with next-order term\n(dotted: tilted)\nblack bar: tolerance at $n=10^8$", transform=axes[0].transAxes, va="top", fontsize=7, color=GREY)
    _save(fig, out, "fig2_constants")

    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    for tag, c, col, lab in (("F=0.9 known", None, ORANGE, "direction known, $F$ learned"), ("F=0.9 unknown", "1", BLUE, "direction learned, $F$ known, $c=1$"),
                             ("F=0.9 unknown", "best", GREEN, "direction learned, $c=c_*$")):
        x = _cell(cells, "R3s", tag, c); ax.loglog(x["n"], x["mean"], "o-", ms=3.5, lw=1, color=col, label=lab)
        ax.fill_between(x["n"], x["q05"], x["q95"], color=col, alpha=.12, lw=0)
    g = np.log(2) + .9 * np.log(.9) + .1 * np.log(.1); n = np.array(x["n"], float); ax.loglog(n, n * g, "-", lw=1, color="k", label="total evidence $n\\,g$, state known")
    ax.set_xlabel("rounds $n$"); ax.set_ylabel("regret (nats)"); ax.set_title("isotropic two-qubit state, $F=0.9$; shading: 5–95% of trajectories", fontsize=8); ax.legend(fontsize=7.5)
    _save(fig, out, "fig3_entanglement")


if __name__ == "__main__":
    main(*sys.argv[1:3])
