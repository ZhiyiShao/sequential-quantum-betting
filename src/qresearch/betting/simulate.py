"""Simulated learning cost of the fixed policies D (unknown Bloch vector), E (unknown entanglement direction),
K (known direction) and H (half-space null, test only).

Regret is accumulated as the exact conditional expected loss of each round given the data so far, so the only
randomness is in the data the policy learns from. Policies D and E ignore exploitation outcomes; their bet is constant
between explorations, which makes horizons of 1e8 rounds cheap and exact.
"""
from __future__ import annotations

import numpy as np

from .core import dlog, growth, optimal_bet_simple

KNOWN_CLIP = (0.55, 0.98)      # policy K: the frequency is clipped to this interval
PHI_T = np.diag([1.0, -1.0, 1.0])  # correlation matrix <s_i s_j> of (|00>+|11>)/sqrt2


def qubit_growth(r):
    """g(rho) against {I/2} for Bloch length r."""
    r = np.asarray(r, float)
    return 0.5 * ((1 + r) * np.log1p(r) + (1 - r) * np.log1p(-r))


def _isotropic(F: float):
    if not 0.5 < F < 1:
        raise ValueError("need 1/2 < F < 1")
    return (4 * F - 1) / 3, F * np.log(2 * F) + (1 - F) * np.log(2 * (1 - F)), np.log(F / (1 - F))


def policy_constants(kind: str, r=None, F=None) -> tuple[float, float]:
    """(g, K) with K = K_D for policy D and K = 2 K_E for policy E, such that the predicted leading regret is (g c + K / c) sqrt(n) for exploration strength c (Appendix H of the paper)."""
    if kind == "direction":
        r = np.asarray(r, float); s = np.linalg.norm(r)
        h_rad, h_tan = 1 / (1 - s * s), np.arctanh(s) / s
        H = h_tan * np.eye(3) + (h_rad - h_tan) * np.outer(r, r) / s ** 2
        return float(qubit_growth(s)), float(3 * np.diag(H) @ (1 - r ** 2) + h_rad * s * s)
    if kind == "entangled":
        rw, g, l = _isotropic(F)
        return float(g), float(2 * 27 * l / (8 * rw))
    raise ValueError(kind)


def predicted_constant(kind: str, explore: float, r=None, F=None) -> float:
    g, K = policy_constants(kind, r=r, F=F)
    return g * explore + K / explore


def next_order(r) -> float:
    """A_D of policy D: regret = C sqrt(n) + 4 A_D c^(-3/2) n^(1/4) + O(log n). Derived separately from the
    acceptance criteria (Appendix H of the paper) and checked by direct quadrature in tests/test_review.py."""
    r = np.asarray(r, float); s = np.linalg.norm(r); u = r / s
    h_rad, h_tan = 1 / (1 - s * s), np.arctanh(s) / s
    v = 3 * (1 - r ** 2); v_rad = float(v @ u ** 2); v_tan = float(v.sum()) - v_rad
    return float(-(h_rad * v_rad + h_tan * v_tan) - 2 * s * s * h_rad ** 2 * (v_rad + s * s / 3) - (h_rad - h_tan) * v_tan)


def best_explore(kind: str, r=None, F=None) -> float:
    g, K = policy_constants(kind, r=r, F=F)
    return float(np.sqrt(K / g))


def exploration_rounds(n: int, c: float) -> np.ndarray:
    """t_k = max(ceil((k/c)^2), t_{k-1} + 1), k = 1, 2, ..., reaching beyond n."""
    k = np.arange(1, int(np.ceil(c * np.sqrt(n))) + int(np.ceil(c * c)) + 3)
    t = np.ceil((k / c) ** 2 - 1e-9).astype(np.int64)
    return np.maximum.accumulate(t - k) + k


def _run_blocks(ns, c, g, after, n_traj):
    """Accumulate regret for explore/exploit policies. `after(k)` updates the data with exploration k (0-based) and
    returns the per-round loss of the new bet; before any data the bet is 1 and the loss is g."""
    ns = np.asarray(ns, np.int64)
    out, total, loss, prev = np.zeros((n_traj, len(ns))), np.zeros(n_traj), np.full(n_traj, g), 0
    for k, t in enumerate(exploration_rounds(int(ns.max()), c)):
        for j in np.flatnonzero((ns >= prev) & (ns < t)):      # horizons inside the block prev+1 .. t-1
            out[:, j] = total + loss * (ns[j] - prev)
        if t > ns.max():
            return out
        total = total + loss * (t - 1 - prev) + g              # exploitation block, then exploration round t at payoff 1
        loss, prev = after(k), t
    raise AssertionError("exploration schedule ended before the horizon")


def _direction(ns, n_traj, rng, r, explore):
    r = np.asarray(r, float); g = float(qubit_growth(np.linalg.norm(r)))
    sums, count = np.zeros((n_traj, 3)), np.zeros(3)

    def after(k):
        j = k % 3
        sums[:, j] += np.where(rng.random(n_traj) < (1 + r[j]) / 2, 1, -1); count[j] += 1
        est = sums / np.maximum(count, 1)
        est /= np.maximum(1, np.linalg.norm(est, axis=1))[:, None]
        est *= 1 - 1 / np.sqrt(k + 1)
        m = np.linalg.norm(est, axis=1)
        # growth of E = I + est.s : 1/2 log(1-m^2) + (r.est/m) artanh(m); artanh(m)/m -> 1 as m -> 0
        ratio = np.where(m > 1e-12, np.arctanh(m) / np.where(m > 1e-12, m, 1), 1.0)
        return g - (0.5 * np.log1p(-m * m) + (est @ r) * ratio)

    return _run_blocks(ns, explore, g, after, n_traj)


def nearest_reflection(T: np.ndarray) -> np.ndarray:
    """Nearest (Frobenius) orthogonal matrices with determinant -1 to a stack of 3 x 3 matrices."""
    U, _, Vt = np.linalg.svd(T)                              # singular values descending: flip the smallest if needed
    U = U.copy(); U[..., :, 2] *= -np.sign(np.linalg.det(U @ Vt))[..., None]
    return U @ Vt


def _entangled_unknown(ns, n_traj, rng, F, explore):
    rw, g, l = _isotropic(F); T = rw * PHI_T
    sums, count = np.zeros((n_traj, 3, 3)), np.zeros((3, 3))

    def after(k):
        i, j = divmod(k % 9, 3)
        sums[:, i, j] += np.where(rng.random(n_traj) < (1 + T[i, j]) / 2, 1, -1); count[i, j] += 1
        if k < 8:
            return np.full(n_traj, g)
        overlap = (1 + np.einsum("ij,kij->k", PHI_T, nearest_reflection(sums / count))) / 4   # Tr(P P_hat)
        return (1 - overlap) * rw * l

    return _run_blocks(ns, explore, g, after, n_traj)


def _known(ns, n_traj, rng, p):
    lo, hi = KNOWN_CLIP
    if not lo <= p <= hi:
        raise ValueError("p outside the clipping interval of policy K")
    ns = np.asarray(ns, np.int64); where = {int(n): j for j, n in enumerate(ns)}
    if len(where) != len(ns):
        raise ValueError("duplicate horizons")
    out = np.zeros((n_traj, len(ns))); total = np.full(n_traj, p * np.log(2 * p) + (1 - p) * np.log(2 * (1 - p)))
    hits = np.zeros(n_traj)
    for t in range(1, int(ns.max()) + 1):
        if t > 1:                                              # the bet of round t uses outcomes of rounds 1 .. t-1 only
            q = np.clip(hits / (t - 1), lo, hi)
            total += p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
        if t in where:
            out[:, where[t]] = total
        hits += rng.random(n_traj) < p
    return out


def _halfspace(ns, n_traj, r):
    """S = {sigma : Tr(sigma Z) <= 0}. Certifies that E0 = I + r_z Z stays optimal for the tilted state, then returns
    the certified upper bound on its regret (weak duality: g_S(rho) <= growth of the best bet against one G in S)."""
    r = np.asarray(r, float); z = r[2]
    X, Y, Z = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])
    rho, E0 = (np.eye(2) + r[0] * X + r[1] * Y + z * Z) / 2, np.eye(2) + z * Z
    G = dlog(E0, rho)
    if not (z > 0 and np.linalg.eigvalsh(G)[0] > 0 and abs(np.trace(G).real - 1) < 1e-10 and abs(np.trace(G @ Z).real) < 1e-10):
        raise ValueError("invalid state, or the numerical optimality certificate failed")
    per_round = growth(rho, optimal_bet_simple(rho, G)) - growth(rho, E0)
    return np.tile(per_round * np.asarray(ns, float), (n_traj, 1))


def regret(kind: str, ns, n_traj: int, seed: int, **kw) -> np.ndarray:
    """Cumulative expected-log-wealth regret, shape (n_traj, len(ns))."""
    rng = np.random.default_rng(seed)
    if kind == "direction":
        return _direction(ns, n_traj, rng, kw["r"], kw.get("explore", 1.0))
    if kind == "entangled" and not kw["known"]:
        return _entangled_unknown(ns, n_traj, rng, kw["F"], kw.get("explore", 1.0))
    if kind == "entangled":
        return _known(ns, n_traj, rng, kw["F"])
    if kind == "known_axis":
        return _known(ns, n_traj, rng, kw["p"])
    if kind == "halfspace":
        return _halfspace(ns, n_traj, kw["r"])
    raise ValueError(kind)


def false_alarms(kind: str, alpha: float, n: int, n_traj: int, seed: int, F: float = 0.9) -> int:
    """Number of trajectories whose wealth ever reaches 1/alpha within n rounds when the null is true (c = 1).

    mixed: policy D, source I/2.  separable_adversarial: policy E; in each round the source picks a product state with
    overlap exactly 1/2 with the projector being bet on (one exists for every maximally entangled projector), which
    makes the bet exactly fair; the wealth law then does not depend on which projector the policy has learned.
    """
    rng = np.random.default_rng(seed); explore = set(exploration_rounds(n, 1.0).tolist())
    logw, hit, bar = np.zeros(n_traj), np.zeros(n_traj, bool), np.log(1 / alpha) - 1e-12  # rounding slack: can only add alarms
    sums, count, k = np.zeros((n_traj, 3)), np.zeros(3), 0
    if kind not in ("mixed", "separable_adversarial"):
        raise ValueError(kind)
    for t in range(1, n + 1):
        if t in explore:                                       # payoff 1: wealth unchanged
            sums[:, k % 3] += rng.choice([-1, 1], n_traj); count[k % 3] += 1; k += 1
            continue
        if kind == "mixed":
            est = sums / np.maximum(count, 1)
            m = np.minimum(1, np.linalg.norm(est, axis=1)) * (1 - 1 / np.sqrt(k))
            logw += np.log1p(rng.choice([-1, 1], n_traj) * m)
        elif k >= 9:
            logw += np.where(rng.random(n_traj) < 0.5, np.log(2 * F), np.log(2 * (1 - F)))
        hit |= logw >= bar
    return int(hit.sum())
