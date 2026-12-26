"""Proposition 2 for rank-one projections: null = {sigma : diag(sigma) in Q} with Q a segment.

Checks that the claimed optimum diag(p / q*) is legal, that its optimality certificate lies in the null set, and that no
sampled legal bet grows faster. Competitors are made legal with a rigorous upper bound: for diag(sigma) = q,
Tr(sigma E) <= f(q) = sum_ij sqrt(q_i q_j) |E_ij|, and on a subinterval of Q the function f is at most its value at the
componentwise maximum of the two end points.
"""
import numpy as np
from scipy.optimize import minimize_scalar

GRID = np.linspace(0, 1, 201)


def random_state(rng, d):
    G = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    r = G @ G.conj().T
    return 0.98 * r / np.trace(r).real + 0.02 * np.eye(d) / d


def legal_bound(E, q1, q2):
    """Upper bound of max over sigma in the null set of Tr(sigma E)."""
    q = np.outer(1 - GRID, q1) + np.outer(GRID, q2)
    s = np.sqrt(np.maximum(q[:-1], q[1:]))
    return np.einsum("ki,ij,kj->k", s, np.abs(E), s).max()


def test_bound():
    """Midpoint between grid points: the grid maximum alone would be too small here."""
    E, q1, q2 = np.array([[1, 0.5], [0.5, 1]]), np.array([0.09, 0.91]), np.array([0.89, 0.11])
    assert legal_bound(E, q1, q2) >= 1.5


def main():
    test_bound()
    rng = np.random.default_rng(5)
    worst, best = np.zeros(4), -np.inf
    for _ in range(600):
        d = int(rng.integers(2, 5))
        rho = random_state(rng, d)
        p = np.diag(rho).real
        q1, q2 = rng.dirichlet(np.ones(d) * 2, 2) * 0.96 + 0.04 / d
        cost = lambda s: -(p * np.log((1 - s) * q1 + s * q2)).sum()
        s = minimize_scalar(cost, bounds=(0, 1), method="bounded", options={"xatol": 1e-12}).x
        s = min((0.0, 1.0, s), key=cost)
        q = (1 - s) * q1 + s * q2
        e = p / q
        gap = np.subtract.outer(e, e)
        same = np.abs(gap) < 1e-9
        quotient = np.where(same, 1 / np.sqrt(np.outer(e, e)), np.subtract.outer(np.log(e), np.log(e)) / np.where(same, 1, gap))
        G = rho * quotient                                       # certificate D log[E*](rho)
        worst = np.maximum(worst, [-np.linalg.eigvalsh(G)[0], np.abs(np.diag(G).real - q).max(), max(q1 @ e, q2 @ e) - 1,
                                   abs(np.trace(rho / e[:, None]).real - 1)])
        g = (p * np.log(e)).sum()
        for _ in range(60):
            H = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
            H = (H + H.conj().T) * rng.choice([1e-3, 1e-2, 0.1, 0.5])
            w, V = np.linalg.eigh(np.diag(np.log(e)) + H)
            E = (V * np.exp(w)) @ V.conj().T
            growth = np.trace(rho @ (V * w) @ V.conj().T).real - np.log(legal_bound(E, q1, q2))
            best = max(best, growth - g)
    print("largest violations: positivity, diagonal, legality of E*, Tr rho/E* - 1 =", worst)
    print("best competitor minus claimed optimum (must be negative):", best)
    assert worst.max() < 1e-6 and best < 0


if __name__ == "__main__":
    main()
