"""Acceptance tests, written before the implementation."""
import numpy as np
import pytest

core = pytest.importorskip("qresearch.betting.core")
sim = pytest.importorskip("qresearch.betting.simulate")

I2 = np.eye(2)
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)
PHI = np.zeros((4, 4)); PHI[np.ix_([0, 3], [0, 3])] = 0.5


def qubit(r):
    return (I2 + np.tensordot(np.asarray(r, float), PAULI, 1)) / 2


def herm(rng, d):
    g = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return g + g.conj().T


def state(rng, d, mix=0.2):
    g = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); r = g @ g.conj().T
    return (1 - mix) * r / np.trace(r).real + mix * np.eye(d) / d


# ---------- exact quantities ----------
@pytest.mark.parametrize("d", [2, 3, 4])
def test_optimal_bet_simple_null_is_feasible_and_stationary(d):
    rng = np.random.default_rng(d); rho, sig = state(rng, d), state(rng, d)
    E = core.optimal_bet_simple(rho, sig)
    assert np.allclose(E, E.conj().T, atol=1e-10)
    assert np.trace(sig @ E).real == pytest.approx(1, abs=1e-8)
    lam, U = np.linalg.eigh(E); assert lam[0] >= np.linalg.eigvalsh(rho)[0] - 1e-8      # Lemma 2
    g = core.growth(rho, E)
    for _ in range(200):                                                              # no feasible bet is better
        F = E + 0.1 * rng.random() * herm(rng, d)
        if np.linalg.eigvalsh(F)[0] <= 1e-3:
            continue
        assert core.growth(rho, F / np.trace(sig @ F).real) <= g + 1e-10


def test_optimal_bet_commuting_case():
    p, q = np.array([.5, .3, .2]), np.array([.2, .3, .5])
    assert np.allclose(core.optimal_bet_simple(np.diag(p), np.diag(q)), np.diag(p / q), atol=1e-8)


def test_optimal_bet_maximally_mixed_null():
    rho = qubit([.3, -.4, .2])
    assert np.allclose(core.optimal_bet_simple(rho, I2 / 2), 2 * rho, atol=1e-8)


@pytest.mark.parametrize("F", [0.55, 0.75, 0.95])
def test_isotropic_bet_against_product_states(F):
    E = core.optimal_bet_isotropic(F, PHI)
    assert np.allclose(E, 2 * F * PHI + 2 * (1 - F) * (np.eye(4) - PHI), atol=1e-12)
    rng = np.random.default_rng(0); u = rng.normal(size=(20000, 2, 2)) + 1j * rng.normal(size=(20000, 2, 2))
    u /= np.linalg.norm(u, axis=2, keepdims=True); v = np.einsum("ki,kj->kij", u[:, 0], u[:, 1]).reshape(-1, 4)
    top = np.einsum("ki,ij,kj->k", v.conj(), E, v).real.max()
    assert top <= 1 + 1e-9 and top > 0.97                                            # constraint respected and active


def test_action_loss_infinite_when_payoff_zero():
    rho = qubit([0, 0, .5]); M = [np.diag([1., 0]), np.diag([0, 1.])]
    assert core.action_loss(rho, I2 / 2, M, [2.0, 0.0]) == np.inf
    assert core.action_loss(rho, I2 / 2, M, [1.5, 0.5]) == pytest.approx(0, abs=1e-9)


def test_illegal_bet_is_rejected():
    with pytest.raises(ValueError):
        core.action_loss(qubit([0, 0, .5]), I2 / 2, [np.diag([1., 0]), np.diag([0, 1.])], [2.0, 0.5])


# ---------- key inequality (Lemma 5) ----------
def test_information_never_exceeds_the_lemma_bound():
    rng = np.random.default_rng(3); seen = 0
    for _ in range(60):
        d = int(rng.integers(2, 4)); rho, sig = state(rng, d), state(rng, d); E = core.optimal_bet_simple(rho, sig)
        lam, U = np.linalg.eigh(E)
        if np.diff(lam).min() < 0.05:
            continue
        X = herm(rng, d); X -= np.diag(np.diag(X)); X = U @ X @ U.conj().T; X /= np.linalg.norm(X, 2)
        a = np.linalg.eigvalsh(rho)[0]
        for eps in (1.0, 0.1, 0.01):
            Q = np.linalg.qr(np.eye(d) + 1j * eps * herm(rng, d))[0]; V = U @ Q
            M = [np.outer(v, v.conj()) for v in V.T]; x = lam * np.exp(eps * rng.normal(size=d))
            x = x / sum(xi * np.trace(sig @ m).real for xi, m in zip(x, M))
            theta = a / 4; kl, bound = core.lemma5_sides(rho, sig, M, x, X, theta)
            assert kl <= bound * (1 + 1e-9) + 1e-12
            seen += 1
    assert seen > 60


def test_optimal_measurement_is_blind_to_hidden_direction():
    rho, sig = qubit([0, 0, .6]), I2 / 2; X = PAULI[0] / 1.0
    M = [np.diag([1., 0]), np.diag([0, 1.])]
    kl, bound = core.lemma5_sides(rho, sig, M, [1.6, 0.4], X, 0.05)
    assert abs(kl) < 1e-14 and bound >= -1e-14


# ---------- predicted constants (derived in the spec, not fitted) ----------
def test_predicted_constant_direction_formula():
    r = np.array([0., 0., .6]); g = .5 * (1.6 * np.log(1.6) + .4 * np.log(.4)); hr, ht = 1 / (1 - .36), np.arctanh(.6) / .6
    K = 3 * (2 * ht * 1 + hr * (1 - .36)) + .36 * hr
    assert sim.predicted_constant("direction", r=r, explore=1.0) == pytest.approx(g + K, rel=1e-10)
    assert sim.predicted_constant("direction", r=r, explore=2.0) == pytest.approx(2 * g + K / 2, rel=1e-10)


def test_predicted_constant_entangled_formula():
    F = .9; rw = (4 * F - 1) / 3; g = F * np.log(2 * F) + (1 - F) * np.log(2 * (1 - F)); K = 27 * np.log(F / (1 - F)) / (8 * rw)
    assert sim.predicted_constant("entangled", F=F, explore=1.0) == pytest.approx(g + 2 * K, rel=1e-10)


# ---------- simulated rates ----------
def test_unknown_direction_grows_like_sqrt_n_with_predicted_constant():
    r = np.array([0., 0., .6]); n = [10**4, 10**6, 10**8]
    R = sim.regret("direction", n, n_traj=400, seed=1, r=r, explore=1.0); m = R.mean(0)
    assert R.shape == (400, 3) and (np.diff(R, axis=1) >= 0).all()
    assert np.log(m[2] / m[1]) / np.log(100) == pytest.approx(.5, abs=.03)
    assert m[2] / 10**4 == pytest.approx(sim.predicted_constant("direction", r=r, explore=1.0), rel=.08)


def test_prediction_holds_for_a_tilted_state():
    r = np.array([.3, .4, -.2]); m = sim.regret("direction", [10**8], n_traj=400, seed=2, r=r, explore=1.0).mean()
    assert m / 10**4 == pytest.approx(sim.predicted_constant("direction", r=r, explore=1.0), rel=.08)


def test_known_axis_grows_like_half_log_n():
    m = sim.regret("known_axis", [10**3, 10**5], n_traj=1500, seed=3, p=.8).mean(0)
    assert (m[1] - m[0]) / np.log(100) == pytest.approx(.5, abs=.06)


def test_known_and_unknown_entanglement_direction_separate():
    n = [10**4, 10**6, 10**8]; u = sim.regret("entangled", n, n_traj=300, seed=4, F=.9, known=False, explore=1.0).mean(0)
    k = sim.regret("entangled", [10**3, 10**5], n_traj=800, seed=5, F=.9, known=True).mean(0)
    assert np.log(u[2] / u[1]) / np.log(100) == pytest.approx(.5, abs=.03)
    assert u[2] / 10**4 == pytest.approx(sim.predicted_constant("entangled", F=.9, explore=1.0), rel=.08)
    assert (k[1] - k[0]) / np.log(100) == pytest.approx(.5, abs=.08)


def test_unmoving_bet_costs_nothing():
    n = [10, 1000]; assert np.allclose(sim.regret("halfspace", n, n_traj=5, seed=0, r=np.array([.01, .02, .6])), 0, atol=1e-10)


# ---------- validity and reproducibility ----------
@pytest.mark.parametrize("kind", ["mixed", "separable_adversarial"])
def test_false_alarm_rate_is_controlled(kind):
    a, N = .05, 4000; hits = sim.false_alarms(kind, alpha=a, n=400, n_traj=N, seed=6)
    assert 0 < hits <= a * N + 3 * np.sqrt(a * (1 - a) * N)                           # valid, and the test is not vacuous


def test_seeded_and_reproducible():
    f = lambda s: sim.regret("direction", [10**4], n_traj=20, seed=s, r=np.array([0, 0, .6]), explore=1.0)
    assert np.array_equal(f(7), f(7)) and not np.array_equal(f(7), f(8))
