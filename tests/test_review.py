"""Tests added after a code review; they do not change the acceptance criteria."""
import json
from pathlib import Path

import numpy as np
import pytest

from qresearch.betting import core, runs, simulate as sim

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "experiments/results/20261226T003122Z_betting_regret_full/result.json"
I2 = np.eye(2)


# ---------- action validity ----------
@pytest.mark.parametrize("M,x", [
    ([2 * I2, -I2], [1.5, 2.0]),                                   # negative element (returned a negative regret before)
    ([I2, 0 * I2], [1.0, 1.0]),                                    # zero element
    ([I2], [1.0, 1.0]), ([I2], [np.nan]),
    ([np.array([[.5, .5], [0, .5]]), np.array([[.5, -.5], [0, .5]])], [1., 1.])])   # not Hermitian
def test_invalid_povm_rejected(M, x):
    with pytest.raises(ValueError):
        core.action_loss(I2 / 2, I2 / 2, M, x)


# ---------- dlog ----------
def test_dlog_ill_conditioned_and_degenerate():
    E = np.diag([1e-15, 1e-13, 1.0]); D = core.dlog(E, np.ones((3, 3)))
    assert np.allclose(D, D.T, rtol=1e-12) and D[0, 1] == pytest.approx(np.log(100) / (1e-13 - 1e-15), rel=1e-9)
    H = np.array([[1, 2j], [-2j, 3]]); assert np.allclose(core.dlog(2 * I2, H), H / 2, atol=1e-14)
    with pytest.raises(ValueError):
        core.dlog(np.diag([0.0, 1.0]), I2)


def test_optimality_equation_holds():
    rng = np.random.default_rng(1)
    for d in (2, 3, 4):
        s = []
        for _ in range(2):
            g = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); r = g @ g.conj().T; s.append(.9 * r / np.trace(r).real + .1 * np.eye(d) / d)
        assert np.allclose(core.dlog(core.optimal_bet_simple(*s), s[0]), s[1], atol=1e-8)


# ---------- lemma5_sides ----------
def test_lemma_uses_true_gap_with_degenerate_block():
    rho = np.diag([.5, .25, .25]); sig = np.eye(3) / 3; X = np.zeros((3, 3)); X[0, 1] = X[1, 0] = 1
    M = [np.diag(e) for e in np.eye(3)]; x = np.array([1.2, .9, .9]); th = .05
    kl, bound = core.lemma5_sides(rho, sig, M, x, X, th)
    eta = .75 / 6; loss = np.array([.5, .25, .25]) @ np.log(np.array([1.5, .75, .75]) / x)
    assert kl == pytest.approx(0, abs=1e-15) and bound == pytest.approx(20 / .25 * th ** 2 * loss / (.25 * (eta - np.log1p(eta))), rel=1e-6)
    Y = np.zeros((3, 3)); Y[1, 2] = Y[2, 1] = 1                    # inside the degenerate block: visible, hence not hidden
    with pytest.raises(ValueError):
        core.lemma5_sides(rho, sig, M, x, Y, th)
    assert core.lemma5_sides(rho, sig, M, [3, 0, 0], X, 0.0) == (0.0, 0.0)
    with pytest.raises(ValueError):
        core.lemma5_sides(I2 / 2 + np.diag([.1, -.1]), I2 / 2, [2 * I2, -I2], [1, 1], np.array([[0, 1], [1, 0]]), 0.0)   # illegal even at theta = 0


# ---------- block accounting against a naive round-by-round simulator ----------
def _naive_direction(n, r, c, seed):
    rng = np.random.default_rng(seed); g = sim.qubit_growth(np.linalg.norm(r)); s, m = np.zeros(3), np.zeros(3); total, k, last, out = 0.0, 0, 0, []
    bet = np.zeros(3)
    due = lambda k, last: max(int(np.ceil((k + 1) ** 2 / c ** 2 - 1e-9)), last + 1)
    for t in range(1, n + 1):
        if t == due(k, last):
            total += g; j = k % 3; s[j] += 1 if rng.random(1)[0] < (1 + r[j]) / 2 else -1; m[j] += 1; k += 1; last = t
            e = s / np.maximum(m, 1); e = e / max(1, np.linalg.norm(e)); bet = e * (1 - 1 / np.sqrt(k))
        else:
            q = np.linalg.norm(bet); total += g if q == 0 else g - (.5 * np.log1p(-q * q) + bet @ r / q * np.arctanh(q))
        out.append(total)
    return np.array(out)


@pytest.mark.parametrize("c", [0.5, 1.0, 2.0, 3.7])
def test_blocks_equal_round_by_round(c):
    r = np.array([.2, -.3, .5]); n = 120
    assert np.allclose(sim.regret("direction", list(range(1, n + 1)), 1, 9, r=r, explore=c)[0], _naive_direction(n, r, c, 9), atol=1e-12)


def test_entangled_policy_waits_for_nine_explorations():
    F = .9; g = F * np.log(2 * F) + (1 - F) * np.log(2 * (1 - F)); R = sim.regret("entangled", list(range(1, 100)), 3, 2, F=F, known=False, explore=1.0)
    assert np.allclose(R[:, :81], g * np.arange(1, 82), atol=1e-12)
    rng = np.random.default_rng(2); T = np.zeros((3, 3, 3))                       # replay the nine outcomes, one per setting
    for k in range(9):
        i, j = divmod(k, 3); T[:, i, j] = np.where(rng.random(3) < (1 + (4 * F - 1) / 3 * sim.PHI_T[i, j]) / 2, 1, -1)
    q = (1 + np.array([np.trace(sim.PHI_T.T @ O) for O in sim.nearest_reflection(T)])) / 4
    want = (4 * F - 1) / 3 * np.log(F / (1 - F)) * (1 - q)
    assert np.allclose(R[:, 81] - R[:, 80], want, atol=1e-10) and np.abs(want - g).min() > 1e-3


def test_known_policy_uses_only_the_past():
    R = sim.regret("known_axis", [1, 2, 3], 4000, 3, p=.8); kl = lambda q: .8 * np.log(.8 / q) + .2 * np.log(.2 / (1 - q))
    assert np.allclose(R[:, 0], .8 * np.log(1.6) + .2 * np.log(.4)); step = R[:, 1] - R[:, 0]
    assert np.allclose(np.minimum(abs(step - kl(.55)), abs(step - kl(.98))), 0, atol=1e-12) and np.isclose(step, kl(.98)).mean() == pytest.approx(.8, abs=.03)


def test_nearest_reflection():
    rng = np.random.default_rng(4); T = rng.normal(size=(300, 3, 3)); T[0], T[1] = np.diag([.9, .8, .1]), np.diag([.9, -.8, .1])
    Q = sim.nearest_reflection(T)
    assert np.allclose(Q @ np.swapaxes(Q, 1, 2), np.eye(3), atol=1e-12) and np.allclose(np.linalg.det(Q), -1, atol=1e-12)
    assert np.allclose(Q[0], np.diag([1, 1, -1])) and np.allclose(Q[1], np.diag([1, -1, 1]))       # flips only the weakest axis
    best = np.einsum("kij,kij->k", Q, T)
    for _ in range(300):                                                                         # no other reflection is nearer
        O = np.linalg.qr(rng.normal(size=(3, 3)))[0]; O = O * -np.sign(np.linalg.det(O)); assert (np.einsum("ij,kij->k", O, T) <= best + 1e-9).all()


# ---------- verdict ----------
def test_verdict_needs_complete_cells_and_tests():
    assert runs.judge([], [], tests_passed=True)["supports_theory"] is False
    r = json.loads(RUN.read_text(encoding="utf-8")); v = runs.judge(r["cells"], r["alarms"], tests_passed=True)
    assert v["missing"] == [] and v["numerical_criteria_met"] is False and v["supports_theory"] is False      # the recorded outcome stands
    assert sorted(x["cell"] for x in v["rows"] if x["decides"] and not x["ok"]) == ["R1 r=0.9 Z c=1", "R1 r=0.9 tilted c=1"]
    assert v["rows"] == r["verdict"]["rows"]


def test_verdict_rejects_short_or_thinned_runs():
    r = json.loads(RUN.read_text(encoding="utf-8"))
    assert len(runs.missing_cells(r["cells"], [{**a, "n": 1} for a in r["alarms"]])) == 4
    thin = [{**c, "n": c["n"][::2], "mean": c["mean"][::2]} if c["run"] == "R2" else c for c in r["cells"]]
    assert len(runs.missing_cells(thin, r["alarms"])) == 3
    easy = [{**c, "predicted": c["mean"][-1] / 1e4, "mean": (c["mean"][-1] * np.sqrt(np.array(c["n"]) / 1e8)).tolist()} if c["predicted"] else c for c in r["cells"]]
    for flag, want in ((None, False), (False, False), (True, True)):
        assert runs.judge(easy, r["alarms"], tests_passed=flag)["supports_theory"] is want


def test_descriptive_run_cannot_change_other_seeds(monkeypatch):
    import yaml
    p = yaml.safe_load((ROOT / "experiments/configs/full.yml").read_text(encoding="utf-8"))["params"]
    cells, jobs, owner, alarms = runs.build_jobs(p); full = [j for j, o in zip(jobs, owner) if cells[o]["run"] != "R3s"]
    real = runs._cells; monkeypatch.setattr(runs, "_cells", lambda q: [c for c in real(q) if c["run"] != "R3s"])
    _, jobs2, _, alarms2 = runs.build_jobs(p)
    assert len(full) == 288 and jobs2 == full and alarms2 == alarms and len({j[3] for j in jobs}) == len(jobs)


def test_next_order_term_matches_direct_quadrature():
    x, w = np.polynomial.hermite_e.hermegauss(5); w = w / w.sum(); X = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3); W = np.einsum("i,j,k->ijk", w, w, w).ravel()
    for r in (np.array([0, 0, .6]), .9 * runs.TILT):
        N = 1.6e7; b = (1 - N ** -.5) * (r + X * np.sqrt(3 * (1 - r ** 2) / N)); m = np.linalg.norm(b, axis=1)
        loss = sim.qubit_growth(np.linalg.norm(r)) - (.5 * np.log1p(-m * m) + b @ r / m * np.arctanh(m)); K = sim.policy_constants("direction", r=r)[1]
        assert (W @ loss - K / (2 * N)) * N ** 1.5 == pytest.approx(sim.next_order(r), rel=.02)
