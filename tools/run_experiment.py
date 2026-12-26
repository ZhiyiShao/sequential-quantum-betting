"""Run one experiment from a YAML config and record full provenance.

Usage: python tools/run_experiment.py experiments/configs/<name>.yml

Creates experiments/results/<UTC-timestamp>_<name>/ containing:
  config.yml   exact copy of the config used
  meta.json    git commit, dirty flag, seed, python/numpy versions, timing
  result.json  whatever the entry function returned
Existing result directories are never touched.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    name, entry, seed = cfg["name"], cfg["entry"], int(cfg["seed"])
    module_name, func_name = entry.split(":")
    func = getattr(importlib.import_module(module_name), func_name)

    # Snapshot the entire workspace before this run creates untracked outputs.
    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain"))
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "experiments" / "results" / f"{stamp}_{name}"
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, out / "config.yml")

    meta = {
        "name": name, "entry": entry, "seed": seed,
        "git_commit": commit or None, "dirty": dirty,
        "python": platform.python_version(), "numpy": np.__version__,
        "python_executable": sys.executable,
        "platform": platform.platform(), "started_utc": stamp,
    }
    t0 = time.perf_counter()
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    params = dict(cfg.get("params", {}))
    if cfg.get("inject_output_dir", False):
        params["output_dir"] = str(out)
        params["run_provenance"] = {"git_commit": commit, "dirty": dirty}
    result = func(params, np.random.default_rng(seed))
    meta["wall_seconds"] = round(time.perf_counter() - t0, 3)

    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    flag = "  [uncommitted changes in the working tree]" if dirty or not commit else ""
    print(f"saved {out.relative_to(ROOT)}{flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
