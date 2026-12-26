# Sequential quantum betting tests: numerics

Code and data for the numerical part of *The price of learning how to measure in sequential quantum tests*.

The simulations check rates and constants of explicit strategies. They do not test minimax lower bounds, which are proved in the paper.

## Contents
| Path | Content |
|---|---|
| `src/qresearch/betting/core.py` | optimal bets for a simple null, growth rates, loss of an action, both sides of the information bound |
| `src/qresearch/betting/simulate.py` | strategies, exact block accounting of the regret, predicted constants |
| `src/qresearch/betting/runs.py` | parameter grid, seeds, decision rule |
| `src/qresearch/betting/figures.py` | all figures of the paper |
| `experiments/configs/full.yml` | configuration of the recorded run |
| `experiments/results/20261226T003122Z_betting_regret_full/` | recorded run: configuration, metadata, results |
| `figures/` | figures and LaTeX macros used in the paper, generated from the recorded run and from closed formulas |
| `checks/` | independent numerical checks of Propositions 2 and 4 and of the identity behind Corollary 12; exact value of one simulated quantity |
| `PRESPECIFIED.md` | criteria fixed before the run, their outcome (**not met**, 14 of 16) and their limits |

## Use
Python 3.11, versions in `requirements.txt`.

```
pip install -r requirements.txt
python -m pytest                              # 41 tests, under a minute
python tools/reproduce_recorded.py            # recompute part of the recorded run with its own seeds
python tools/betting_numbers.py numbers.tex   # all experimental numbers of the paper
PYTHONPATH=src python -m qresearch.betting.figures experiments/results/20261226T003122Z_betting_regret_full out
python tools/run_experiment.py experiments/configs/full.yml   # a new full run, about nine minutes on eight cores
```

`figures` needs an existing output directory. On Windows PowerShell set `$env:PYTHONPATH = "src"` first.

## Conventions
- `core.lemma5_sides` evaluates both sides of Lemma 7 of the paper (its number in an earlier draft was 5); "Lemma 2" in the tests is Lemma 17. The function treats eigenvalues of the optimal bet that agree to a relative tolerance as one block.
- Exploration times are computed as ceil((k/c)^2 - 1e-9). The offset only guards against rounding when (k/c)^2 is an integer.
- `runs.judge` reports `numerical_criteria_met` (the decision rule applied to the data) separately from `supports_theory`, which is true only if the caller also confirms that the acceptance tests passed. The recorded file was written by an earlier version and contains `supports_theory` and `rows` only.

## Data format
`result.json` contains `cells` (for each parameter set: horizons `n`, mean regret `mean`, standard error `sem`, 5th and 95th percentiles `q05`, `q95`, predicted leading coefficient `predicted`), `alarms` (false rejections) and `verdict`. Individual trajectories were not stored; they can be regenerated from the seeds.

## Notes
- The recorded run used one shared stream of seeds. The current code uses separate streams for each run label; `recorded_seeds` in the parameters restores the original layout, as `tools/reproduce_recorded.py` does. The commit named in `meta.json` belongs to the private development repository.
- In `meta.json` the local path of the Python interpreter was removed. Nothing else in the recorded data was changed.

## License
MIT, see `LICENSE`. The recorded data and figures may be used under the same terms.
