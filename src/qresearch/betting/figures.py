"""Figures of spec 038, drawn only from a recorded run; the run directory is never written to.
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


def mechanism(out: Path) -> None:
    """Schematic of hidden and visible perturbations; panel (b) draws the closed formulas of the paper for r = 0.6, no data."""
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.4, 2.75), gridspec_kw={"width_ratios": [1, 1.12, 1]})
    arrow = lambda ax, v, col, **k: ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4, shrinkA=0, shrinkB=0, **k))
    t = np.linspace(0, 2 * np.pi, 400)
    for ax in (a, c):
        ax.plot(np.cos(t), np.sin(t), color=GREY, lw=.8); ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.08, 1.08); ax.set_ylim(-1.5, 1.06)
    r, d = .62, .34; a.plot([0, 0], [-1, 1], ":", color="k", lw=1); a.plot([-.62, .62], [r, r], "--", color="k", lw=.8)
    for x, col, lab, ha in ((-d, BLUE, r"$\rho_-$", "right"), (0, "k", r"$\rho_0$", "left"), (d, ORANGE, r"$\rho_+$", "left")):
        arrow(a, (x, r), col); a.text(x + (.05 if ha == "left" else -.05), r + .06, lab, color=col, ha=ha, fontsize=9)
    a.text(0, -1.28, "dotted: axis optimal at $\\rho_0$", fontsize=7.5, va="center", ha="center"); a.set_title("(a) hidden change: cost $\\sqrt{n}$", fontsize=9)
    phi, q = np.linspace(0, .8, 200), .6; inf = lambda q: q ** 2 * np.sin(phi) ** 2 / (1 - q ** 2 * np.cos(phi) ** 2)
    b.plot(phi, np.ones_like(phi), ":", color=GREY, lw=1.2); b.text(.79, .94, "information, pure state", color=GREY, fontsize=7.5, ha="right", va="top")
    b.plot(phi, inf(q), color=BLUE, lw=1.5, label="information, $r=0.6$")
    b.plot(phi, q * np.arctanh(q) * (1 - np.cos(phi)), "--", color=ORANGE, lw=1.5, label="loss (nats), $r=0.6$"); b.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(0, .55))
    b.set_xlim(0, .8); b.set_ylim(0, 1.08); b.set_xlabel(r"tilt $\varphi$ (radians)"); b.set_title("(b) no loss, no information", fontsize=9); b.set_yticks([0, .5, 1])
    e, m = .45, np.array([.45, .4]); u = m / np.linalg.norm(m); c.plot([-u[0], u[0]], [-u[1], u[1]], ":", color="k", lw=1); c.plot([e, e], [.1, .7], color=GREEN, lw=3, alpha=.35, solid_capstyle="butt")
    for z, col, lab in ((.1, BLUE, "$s_-$"), (.7, ORANGE, "$s_+$")):
        v = np.array([e, z]); arrow(c, v, col); f = u * (v @ u); c.plot([v[0], f[0]], [v[1], f[1]], "--", color=col, lw=.9); c.plot(*f, "o", ms=3, color=col); c.text(e + (.07 if z < .4 else -.02), z + (0 if z < .4 else .1), lab, color=col, fontsize=9, va="center", ha="left" if z < .4 else "center")
    c.text(0, -1.28, "dotted: axis optimal at the central state", fontsize=7.5, va="center", ha="center"); c.set_title(r"(c) visible change: cost $\log n$", fontsize=9)
    _save(fig, out, "fig0_mechanism")


def main(run_dir: str, out_dir: str) -> None:
    cells = json.loads((Path(run_dir) / "result.json").read_text(encoding="utf-8"))["cells"]
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    mechanism(out)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 3))
    u = _cell(cells, "R1", "r=0.6 Z", "1"); n = np.array(u["n"], float)
    ax.loglog(n, u["mean"], "o", ms=4, color=BLUE, label="measurement must be learned")
    ax.loglog(n, u["predicted"] * np.sqrt(n), "-", lw=1, color=BLUE, label=r"leading term $\propto\sqrt{n}$")
    ax.set_xlabel("rounds $n$"); ax.set_ylabel("regret (nats)"); ax.legend(fontsize=8)
    for p, col, mk in ((.65, BLUE, "o"), (.8, GREEN, "^"), (.95, ORANGE, "s")):
        k = _cell(cells, "R2", f"p={p}"); m = np.array(k["n"], float); bx.semilogx(m, k["mean"], mk, ms=4, color=col, label=f"$p={p}$"); bx.semilogx(m, k["mean"][0] + .5 * np.log(m / m[0]), "-", lw=1, color=col)
    bx.set_xlabel("rounds $n$"); bx.set_ylabel("regret (nats)"); bx.legend(fontsize=8, loc="upper left", title="only the odds are learned", title_fontsize=8); _save(fig, out, "fig1_rates")

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), sharey=True)
    styles = {0.3: BLUE, 0.6: GREEN, 0.9: ORANGE}
    for s, col in styles.items():
        for axis, mk in (("Z", "o"), ("tilted", "^")):
            x = _cell(cells, "R1", f"r={s} {axis}", "1"); n = np.array(x["n"], float); r = np.array(x["kw"]["r"]); C = x["predicted"]
            axes[0].semilogx(n, np.array(x["mean"]) / np.sqrt(n) / C, mk, ms=3.5, color=col, label=f"$r={s}$" + (" tilted" if axis == "tilted" else ""))
            two = 1 + 4 * next_order(r) / C * n ** -.25; axes[0].semilogx(n[n >= 1e6], two[n >= 1e6], "--" if axis == "Z" else ":", lw=1, color=col)
            axes[0].errorbar(n[-1], x["mean"][-1] / np.sqrt(n[-1]) / C, 2 * x["sem"][-1] / np.sqrt(n[-1]) / C, color=col, lw=1, capsize=2)
    for F, col, mk in ((0.6, BLUE, "o"), (0.75, GREEN, "^"), (0.9, ORANGE, "s")):
        x = _cell(cells, "R3", f"F={F} unknown", "1"); n = np.array(x["n"], float)
        axes[1].semilogx(n, np.array(x["mean"]) / np.sqrt(n) / x["predicted"], mk, ms=3.5, color=col, label=f"$F={F}$")
        axes[1].errorbar(n[-1], x["mean"][-1] / np.sqrt(n[-1]) / x["predicted"], 2 * x["sem"][-1] / np.sqrt(n[-1]) / x["predicted"], color=col, lw=1, capsize=2)
    for ax, t in zip(axes, ("qubit, unknown Bloch vector ($c=1$)", "isotropic two-qubit states, unknown direction ($c=1$)")):
        ax.axhline(1, color="k", lw=.6); ax.plot([1.6e8, 2.3e8, 2.3e8, 1.6e8], [.9, .9, 1.1, 1.1], color=GREY, lw=1.2)
        ax.set_title(t, fontsize=9); ax.set_xlabel("rounds $n$"); ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3); ax.set_ylim(.2, 1.3)
    axes[0].set_ylabel("regret / leading term"); axes[0].text(.02, .97, "broken lines: with next-order term\n(dotted: tilted)\nbracket: tolerance at $n=10^8$", transform=axes[0].transAxes, va="top", fontsize=7, color=GREY)
    _save(fig, out, "fig2_constants")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 3.3))
    g = np.log(2) + .9 * np.log(.9) + .1 * np.log(.1)
    for tag, c, col, mk, lab in (("F=0.9 known", None, ORANGE, "s", "direction known, $F$ learned"), ("F=0.9 unknown", "best", GREEN, "^", "direction learned, $c=c_*$"),
                                 ("F=0.9 unknown", "1", BLUE, "o", "direction learned, $c=1$")):
        x = _cell(cells, "R3s", tag, c); n = np.array(x["n"], float); part = lambda key: 1 - np.array(x[key]) / (n * g)
        ax.loglog(n, x["mean"], mk + "-", ms=3.5, lw=1, color=col, label=lab); ax.fill_between(n, x["q05"], x["q95"], color=col, alpha=.12, lw=0)
        bx.semilogx(n, part("mean"), mk + "-", ms=3.5, lw=1, color=col, label=lab); bx.fill_between(n, part("q95"), part("q05"), color=col, alpha=.12, lw=0)
    ax.loglog(n, n * g, "-", lw=1, color="k", label="total evidence $n\\,g$, state known")
    ax.set_xlabel("rounds $n$"); ax.set_ylabel("regret (nats)"); ax.legend(fontsize=7)
    bx.axhline(0, color="k", lw=.7); bx.axhline(1, color="k", lw=.7, ls=":"); bx.set_ylim(-1, 1.08); bx.set_xlabel("rounds $n$"); bx.set_ylabel("fraction of $n\\,g$ that remains")
    _save(fig, out, "fig3_entanglement")


if __name__ == "__main__":
    main(*sys.argv[1:3])
