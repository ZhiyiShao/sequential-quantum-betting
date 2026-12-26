"""Recompute cells of the recorded run with its own seeds and compare means and standard errors.

Usage: python tools/reproduce_recorded.py [--budget SECONDS]   (CPU seconds as recorded; default 60, 'inf' for everything)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from qresearch.betting import runs, simulate as sim  # noqa: E402

RUN = ROOT / "experiments/results/20261226T003122Z_betting_regret_full"


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--budget", type=float, default=60.0); budget = ap.parse_args().budget
    p = yaml.safe_load((RUN / "config.yml").read_text(encoding="utf-8"))["params"]; rec = json.loads((RUN / "result.json").read_text(encoding="utf-8"))
    cells, jobs, owner, alarms = runs.build_jobs({**p, "recorded_seeds": True}); used, bad, done = 0.0, 0, 0
    assert [(c["run"], c["tag"], c["c"], c["ns"]) for c in cells] == [(c["run"], c["tag"], c["c"], c["n"]) for c in rec["cells"]]
    for i in sorted(range(len(cells)), key=lambda i: rec["cells"][i]["cpu_seconds"]):
        r = rec["cells"][i]
        if used + r["cpu_seconds"] > budget:
            break
        used += r["cpu_seconds"]; R = np.concatenate([sim.regret(*jobs[j][:4], **jobs[j][4]) for j in range(len(jobs)) if owner[j] == i])
        ok = np.allclose(R.mean(0), r["mean"], rtol=1e-9) and np.allclose(R.std(0, ddof=1) / np.sqrt(len(R)), r["sem"], rtol=1e-6)
        done += 1; bad += not ok; print("same" if ok else "DIFFERENT", r["run"], r["tag"], f"c={r['c']}")
    for a, b in zip(alarms, rec["alarms"]):
        h = sim.false_alarms(a["kind"], a["alpha"], a["n"], a["n_traj"], a["seed"]); bad += h != b["hits"]; print("same" if h == b["hits"] else "DIFFERENT", "R4", a["kind"], a["alpha"], h)
    print(f"{done} of {len(cells)} cells and {len(alarms)} false-rejection counts recomputed, {bad} differences"); return int(bad > 0)


if __name__ == "__main__":
    raise SystemExit(main())
