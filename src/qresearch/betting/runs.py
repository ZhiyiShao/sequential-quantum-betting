"""Runs R1-R4 and the verdict. The thresholds are those of PRESPECIFIED.md, fixed before the recorded run."""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import simulate as sim

TILT = np.array([0.3, 0.4, -0.2]) / np.linalg.norm([0.3, 0.4, -0.2])
AXES = {"Z": np.array([0.0, 0.0, 1.0]), "tilted": TILT}
EXPONENT, EXPONENT_TOL, CONSTANT_TOL, LOG_SLOPE, LOG_SLOPE_TOL = 0.5, 0.03, 0.10, 0.5, 0.06


def _grid(lo: float, hi: float, per_decade: int) -> list[int]:
    return [int(round(10 ** x)) for x in np.linspace(lo, hi, int(round((hi - lo) * per_decade)) + 1)]


def _cells(p) -> list[dict]:
    long, short = _grid(3, p["log10_n_max"], p["per_decade"]), _grid(3, p["log10_n_max_known"], p["per_decade"])
    cells = []
    for s in p["bloch"]:
        for axis, v in AXES.items():
            kw = {"r": (s * v).tolist()}
            for c in p["explore"]:
                e = sim.best_explore("direction", **kw) if c == "best" else float(c)
                cells.append(dict(run="R1", kind="direction", ns=long, kw={**kw, "explore": e}, tag=f"r={s} {axis}", c=str(c),
                                  predicted=sim.predicted_constant("direction", explore=e, **kw)))
    for q in p["p_known"]:
        cells.append(dict(run="R2", kind="known_axis", ns=short, kw={"p": q}, tag=f"p={q}", c=None, predicted=None))
    for F in p["fidelity"]:
        for c in p["explore_entangled"]:
            e = sim.best_explore("entangled", F=F) if c == "best" else float(c)
            cells.append(dict(run="R3", kind="entangled", ns=long, kw={"F": F, "known": False, "explore": e}, tag=f"F={F} unknown",
                              c=str(c), predicted=sim.predicted_constant("entangled", explore=e, F=F)))
        cells.append(dict(run="R3", kind="entangled", ns=short, kw={"F": F, "known": True}, tag=f"F={F} known", c=None, predicted=None))

    small = _grid(1, p["log10_n_max_known"], p["per_decade"])   # R3s: descriptive only, where the two costs separate
    for c in [c for c in cells if c["run"] == "R3"]:
        cells.append({**c, "run": "R3s", "ns": small})
    return cells


def _regret_job(job):
    kind, ns, n_traj, seed, kw = job
    t0 = time.perf_counter(); R = sim.regret(kind, ns, n_traj, seed, **kw)
    return R, time.perf_counter() - t0


def _alarm_job(job):
    return sim.false_alarms(*job)


def missing_cells(cells, alarms) -> list[str]:
    """Cells the frozen verdict needs that are absent, too short or under-sampled."""
    have = {(c["run"], c["tag"], c["c"]): c for c in cells}; out = []
    long, short = _grid(3, 8, 4), _grid(3, 5, 4)
    need = [("R1", f"r={s} {a}", "1", long) for s in (0.3, 0.6, 0.9) for a in AXES] + [("R2", f"p={p}", None, short) for p in (0.65, 0.8, 0.95)]
    need += [("R3", f"F={F} unknown", "1", long) for F in (0.6, 0.75, 0.9)]
    for run, tag, c, grid in need:
        x = have.get((run, tag, c))
        if x is None or list(x["n"]) != grid or x["n_traj"] < 2000:
            out.append(f"{run} {tag}")
    got = {(a["kind"], a["alpha"]) for a in alarms if a["n_traj"] >= 20000 and a["n"] == 2000}
    return out + [f"R4 {k} {a}" for k in ("mixed", "separable_adversarial") for a in (0.05, 0.01) if (k, a) not in got]


def judge(cells, alarms, tests_passed: bool | None = None) -> dict:
    """Criteria of PRESPECIFIED.md. Only cells named there decide; all others are reported. The theory counts as supported
    only if the numerical criteria hold, no required cell is missing and the acceptance tests are known to pass."""
    rows, ok = [], True
    for c in cells:
        if c["run"] == "R3s":
            continue
        n, m = np.array(c["n"], float), np.array(c["mean"])
        if c["predicted"] is not None:
            i = int(np.argmin(np.abs(n - n[-1] / 10)))
            expo, ratio = float(np.log(m[-1] / m[i]) / np.log(n[-1] / n[i])), float(m[-1] / np.sqrt(n[-1]) / c["predicted"])
            good, decides = abs(expo - EXPONENT) <= EXPONENT_TOL and abs(ratio - 1) <= CONSTANT_TOL, c["c"] in ("1", "1.0")
            rows.append(dict(cell=f"{c['run']} {c['tag']} c={c['c']}", exponent=expo, ratio_to_prediction=ratio, decides=decides, ok=bool(good)))
        else:
            slope = float(np.polyfit(np.log(n), m, 1)[0]); good, decides = abs(slope - LOG_SLOPE) <= LOG_SLOPE_TOL, c["run"] == "R2"
            rows.append(dict(cell=f"{c['run']} {c['tag']}", log_slope=slope, decides=decides, ok=bool(good)))
        ok &= good or not decides
    for a in alarms:
        limit = a["alpha"] * a["n_traj"] + 3 * np.sqrt(a["alpha"] * (1 - a["alpha"]) * a["n_traj"])
        good = 0 < a["hits"] <= limit; ok &= good
        rows.append(dict(cell=f"R4 {a['kind']} alpha={a['alpha']}", hits=a["hits"], limit=float(limit), decides=True, ok=bool(good)))
    missing = missing_cells(cells, alarms)
    return dict(supports_theory=bool(ok) and not missing and tests_passed is True, numerical_criteria_met=bool(ok),
                missing=missing, tests_passed=tests_passed, rows=rows)


def separation(cells, factor=3.0) -> dict:
    """Uses the small-n cells (run R3s). Smallest common grid point where the unknown-direction cost is at least `factor` times the known one (descriptive)."""
    out = {}
    for k in [c for c in cells if c["run"] == "R3s" and c["c"] is None]:
        F = k["tag"].split()[0]
        for u in [c for c in cells if c["run"] == "R3s" and c["c"] is not None and c["tag"].startswith(F + " ")]:
            known = dict(zip(k["n"], k["mean"]))
            hit = [n for n, m in zip(u["n"], u["mean"]) if n in known and m >= factor * known[n]]
            out[f"{F} c={u['c']}"] = hit[0] if hit else None
    return out


def build_jobs(params):
    """Cells, simulation jobs, the cell each job belongs to, and the false-alarm jobs, with all seeds assigned."""
    cells, chunk = _cells(params), int(params["chunk"])
    if params["n_traj"] % chunk:
        raise ValueError("n_traj must be a multiple of chunk")
    if params.get("recorded_seeds"):                           # seed layout of the recorded run: one shared stream
        seeds = iter(np.random.SeedSequence(int(params["seed"])).generate_state(10000).tolist()); jobs, owner = [], []
        for i, c in enumerate(cells):
            for size in [chunk] * (params["n_traj"] // chunk):
                jobs.append((c["kind"], c["ns"], size, next(seeds), c["kw"])); owner.append(i)
        return cells, jobs, owner, [dict(kind=k, alpha=a, n=int(params["alarm_rounds"]), n_traj=int(params["alarm_traj"]), seed=next(seeds))
                                    for k in ("mixed", "separable_adversarial") for a in params["alphas"]]
    # One independent stream per run label, so adding or removing a descriptive run cannot change the others.
    # (The recorded run used a single shared stream, in which R3s shifted the seeds of R4; set recorded_seeds to repeat it.)
    streams = {k: iter(np.random.SeedSequence([int(params["seed"]), i]).generate_state(4096, np.uint64).tolist())
               for i, k in enumerate(("R1", "R2", "R3", "R4", "R3s"))}
    jobs, owner = [], []
    for i, c in enumerate(cells):
        for size in [chunk] * (params["n_traj"] // chunk):
            jobs.append((c["kind"], c["ns"], size, next(streams[c["run"]]), c["kw"])); owner.append(i)
    alarms = [dict(kind=k, alpha=a, n=int(params["alarm_rounds"]), n_traj=int(params["alarm_traj"]), seed=next(streams["R4"]))
              for k in ("mixed", "separable_adversarial") for a in params["alphas"]]
    return cells, jobs, owner, alarms


def run(params, rng) -> dict:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")         # inherited by the worker processes
    cells, jobs, owner, alarms = build_jobs(params)
    cost = lambda j: jobs[j][4].get("explore", 0) * (5 if jobs[j][0] == "entangled" else 1)
    order = sorted(range(len(jobs)), key=cost, reverse=True)   # longest first
    with ProcessPoolExecutor(int(params["workers"])) as ex:
        done = dict(zip(order, ex.map(_regret_job, [jobs[j] for j in order])))
        hits = list(ex.map(_alarm_job, [(a["kind"], a["alpha"], a["n"], a["n_traj"], a["seed"]) for a in alarms]))
    for a, h in zip(alarms, hits):
        a["hits"] = h
    out = []
    for i, c in enumerate(cells):
        R = np.concatenate([done[j][0] for j in range(len(jobs)) if owner[j] == i])
        out.append(dict(run=c["run"], tag=c["tag"], c=c["c"], kw=c["kw"], predicted=c["predicted"], n=c["ns"], n_traj=len(R),
                        mean=R.mean(0).tolist(), sem=(R.std(0, ddof=1) / np.sqrt(len(R))).tolist(),
                        q05=np.quantile(R, .05, axis=0).tolist(), q95=np.quantile(R, .95, axis=0).tolist(),
                        cpu_seconds=sum(done[j][1] for j in range(len(jobs)) if owner[j] == i)))
    return dict(cells=out, alarms=alarms, verdict=judge(out, alarms, params.get("tests_passed")), separation_factor_3=separation(out))
