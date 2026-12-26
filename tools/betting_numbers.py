"""Generate the LaTeX macros with all experimental numbers of the paper (numbers.tex) from the recorded run, the finite enumeration
in checks/exact_net_evidence.py (about half a minute) and the analytic formulas."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "checks"))
from exact_net_evidence import expected_log_wealth  # noqa: E402
RUN = Path("experiments/results/20261226T003122Z_betting_regret_full")
r = json.loads((RUN / "result.json").read_text(encoding="utf-8")); meta = json.loads((RUN / "meta.json").read_text(encoding="utf-8")); assert meta["dirty"] is False
cell = lambda run, tag, c=None: next(x for x in r["cells"] if (x["run"], x["tag"], x["c"]) == (run, tag, c))
out = {}
W = {"0.3": "Three", "0.6": "Six", "0.9": "Nine", "0.75": "SevenFive", "0.65": "SixFive", "0.8": "Eight", "0.95": "NineFive"}
def rate(x): n, m = x["n"], x["mean"]; i = n.index(10**7); return np.log10(m[-1] / m[i]), m[-1] / 1e4 / x["predicted"], 200 * x["sem"][-1] / 1e4 / x["predicted"]
for s in ("0.3", "0.6", "0.9"):
    for ax in ("Z", "tilted"):
        e, q, d = rate(cell("R1", f"r={s} {ax}", "1")); k = W[s] + ("Z" if ax == "Z" else "T")
        out["QubitExp" + k], out["QubitRatio" + k], out["QubitErr" + k] = f"{e:.3f}", f"{q:.3f}", f"{d/100:.3f}"
for F in ("0.6", "0.75", "0.9"):
    e, q, d = rate(cell("R3", f"F={F} unknown", "1")); out["EntExp" + W[F]], out["EntRatio" + W[F]], out["EntErr" + W[F]] = f"{e:.3f}", f"{q:.3f}", f"{d/100:.3f}"
for p in ("0.65", "0.8", "0.95"):
    x = cell("R2", f"p={p}"); out["LogSlope" + W[p]] = f"{np.polyfit(np.log(x['n']), x['mean'], 1)[0]:.3f}"
k, u = cell("R3s", "F=0.9 known"), cell("R3s", "F=0.9 unknown", "1")
for n, w in ((1000, "Thousand"), (100000, "HundredThousand")): out["DirRatio" + w] = f"{u['mean'][u['n'].index(n)] / k['mean'][k['n'].index(n)]:.0f}"
b = cell("R3s", "F=0.9 unknown", "best"); g = np.log(2) + .9 * np.log(.9) + .1 * np.log(.1)      # growth rate of the isotropic state, F = 0.9
net = lambda x, n: n * g - x["mean"][x["n"].index(n)]
out.update(NetIdeal=f"{1000*g:.1f}", NetKnown=f"{net(k, 1000):.1f}", NetBest=f"{net(b, 1000):.1f}", NetOne=f"{net(u, 1000):.1f}", NetErr=f"{np.ceil(10 * max(x['sem'][x['n'].index(1000)] for x in (k, b, u))) / 10:.1f}",
           NetBestPct=f"{100 * net(b, 10**5) / (1e5 * g):.0f}", NetOnePct=f"{100 * net(u, 10**5) / (1e5 * g):.0f}")
km, um = cell("R3", "F=0.9 known"), cell("R3", "F=0.9 unknown", "1")                                  # same parameters, independent seeds, main grid
for n, w in ((1000, "Thousand"), (100000, "HundredThousand")): out["DirRatio" + w + "Main"] = f"{um['mean'][um['n'].index(n)] / km['mean'][km['n'].index(n)]:.0f}"
out.update(NetOneMain=f"{net(um, 1000):.1f}", NetErrMain=f"{um['sem'][um['n'].index(1000)]:.1f}", NetExact=f"{expected_log_wealth():.1f}")
# analytic scales from the leading terms (Appendix H), no simulation data
sd, lead = np.log(9) * .3, 2 * np.sqrt(g * 27 * np.log(9) / (4 * (4 * .9 - 1) / 3))                    # F = 0.9: std of log-wealth and leading regret, per sqrt(n)
out.update(Fluct=f"{sd:.2f}", LeadBest=f"{lead:.1f}", LeadSd=f"{lead / sd:.1f}"); assert max(x["sem"][x["n"].index(1000)] for x in (k, b)) < 1
two = lambda v: f"{round(v, 1 - int(np.floor(np.log10(v)))):,.0f}".replace(",", "{,}")
for F, w in ((.9, "Nine"), (.75, "SevenFive"), (.6, "Six")):
    gF = np.log(2) + F * np.log(F) + (1 - F) * np.log(1 - F); out["Break" + w] = two(4 * 27 * np.log(F / (1 - F)) / (4 * (4 * F - 1) / 3) / gF)
h = lambda v: v - 1 - np.log(v)
for q, w in ((.3, "Three"), (.6, "Six"), (.9, "Nine")):
    gq = np.log(2) + (1 + q) / 2 * np.log((1 + q) / 2) + (1 - q) / 2 * np.log((1 - q) / 2); hr, ht = 1 / (1 - q * q), np.arctanh(q) / q
    out["Coef" + w] = f"{2 * np.sqrt(gq * (6 * ht + 3 + hr * q * q)):.1f}"
    # admissible constants in the proof of Prop. lower for the planar rotation of a Bloch vector of length q
    a0, B0 = (1 - q) / 2, 2; C1 = 1 / (a0 * h(1 + 2 * q / (2 * B0))); Cp, Cpp = 20 * (q / 2) ** 2 * C1 / a0, 4 * 2 * (q / 4) ** 2 / a0
    b2, kappa2 = 1 / (16 * Cp), 2 * q * q; assert Cp * b2 + Cpp * b2 ** 2 <= 1 / 8 and a0 * kappa2 * b2 / (32 * B0 ** 2) < 1e-6
se = lambda x: np.hypot(x["sem"][x["n"].index(10**7)] / x["mean"][x["n"].index(10**7)], x["sem"][-1] / x["mean"][-1]) / np.log(10)
out["ExpErr"] = f"{np.ceil(1000 * max(se(cell('R1', f'r={s} {ax}', '1')) for s in ('0.3', '0.6', '0.9') for ax in ('Z', 'tilted'))) / 1000:.3f}"
assert float(out["ExpErr"]) >= max(se(cell("R3", f"F={F} unknown", "1")) for F in ("0.6", "0.75", "0.9"))
for a in r["alarms"]: out["Alarm" + ("Mixed" if a["kind"] == "mixed" else "Sep") + ("Five" if a["alpha"] == .05 else "One")] = str(a["hits"])
d = [x for x in r["verdict"]["rows"] if x["decides"]]
out.update(Deciding=len(d), DecidingOk=sum(x["ok"] for x in d), Traj=f"{cell('R2', 'p=0.8')['n_traj']:,}".replace(",", "{,}"), AlarmTraj=f"{r['alarms'][0]['n_traj']:,}".replace(",", "{,}"), AlarmRounds=f"{r['alarms'][0]['n']:,}".replace(",", "{,}"))
Path(sys.argv[1]).write_text("% generated by tools/betting_numbers.py from " + RUN.name + " (commit " + meta["git_commit"][:7] + "); do not edit\n" + "".join(f"\\newcommand{{\\n{k}}}{{{v}}}\n" for k, v in out.items()), encoding="utf-8", newline="\n"); print(len(out), "macros")
