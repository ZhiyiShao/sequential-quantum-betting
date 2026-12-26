"""Exact single-round quantities for betting tests.

Conventions: natural logarithms; states and bets are Hermitian matrices; a bet E is legal against a null set S if
E >= 0 and Tr(sigma E) <= 1 for every sigma in S. Growth of a bet: Tr(rho log E).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm_frechet
from scipy.optimize import root

LEGAL_TOL = 1e-9        # slack allowed in Tr(sigma E) <= 1
KKT_TOL = 1e-9          # residual allowed in the optimality equation
BLOCK_TOL = 1e-9        # eigenvalues of the optimal bet closer than this (relative) are treated as one spectral block
RESOLVED_TOL = 1e-6     # gaps between BLOCK_TOL and this are ambiguous: lemma5_sides refuses them


def _log(M: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(M)
    if w[0] <= 0:
        raise ValueError("matrix logarithm needs a positive definite matrix")
    return (V * np.log(w)) @ V.conj().T


def dlog(E: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Frechet derivative D log[E](H) for positive definite E."""
    w, V = np.linalg.eigh(E)
    if w[0] <= 0:
        raise ValueError("dlog needs a positive definite matrix")
    hi, lo = np.maximum(w[:, None], w[None]), np.minimum(w[:, None], w[None])
    t = (hi - lo) / lo                                      # divided difference = log1p(t) / (t lo), symmetric in the pair
    K = np.where(t > 0, np.log1p(t) / np.where(t > 0, t, 1), 1.0) / lo
    return V @ (K * (V.conj().T @ H @ V)) @ V.conj().T


def _hermitian_basis(d: int) -> np.ndarray:
    """Orthonormal (Hilbert-Schmidt) real basis of the d x d Hermitian matrices."""
    out = []
    for i in range(d):
        M = np.zeros((d, d), complex); M[i, i] = 1; out.append(M)
        for j in range(i + 1, d):
            for z in (1, 1j):
                M = np.zeros((d, d), complex); M[i, j] = z; M[j, i] = np.conj(z); out.append(M / np.sqrt(2))
    return np.array(out)


def growth(rho: np.ndarray, E: np.ndarray) -> float:
    return float(np.trace(rho @ _log(E)).real)


def optimal_bet_simple(rho: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Unique optimal bet against the simple null {sigma}: the solution of D log[E](rho) = sigma.

    Solved for L = log E in the equivalent form D exp[L](sigma) = rho; both states must be full rank.
    """
    rho, sigma = np.asarray(rho, complex), np.asarray(sigma, complex)
    B = _hermitian_basis(len(rho))
    coords = lambda M: np.einsum("kij,ji->k", B, M).real
    target = coords(rho)
    residual = lambda p: coords(expm_frechet(np.tensordot(p, B, 1), sigma, compute_expm=False)) - target
    sol = root(residual, coords(_log(rho) - _log(sigma)), tol=1e-13)
    if not np.abs(sol.fun).max() <= KKT_TOL:                # also rejects NaN
        raise RuntimeError(f"optimal bet not found: residual {np.abs(sol.fun).max():.1e}")
    w, V = np.linalg.eigh(np.tensordot(sol.x, B, 1))
    E = (V * np.exp(w)) @ V.conj().T
    E /= np.trace(sigma @ E).real
    if not np.abs(dlog(E, rho) - sigma).max() <= 1e-7 * max(1, 1 / np.linalg.eigvalsh(E)[0]):
        raise RuntimeError("optimality equation violated after normalisation")
    return E


def optimal_bet_isotropic(F: float, P: np.ndarray) -> np.ndarray:
    """Optimal bet against all separable two-qubit states for F P + (1-F)(I-P)/3, P maximally entangled, F > 1/2."""
    if not 0.5 < F < 1:
        raise ValueError("need 1/2 < F < 1")
    return 2 * F * P + 2 * (1 - F) * (np.eye(4) - P)


def _probabilities(state, M):
    return np.array([np.trace(state @ m).real for m in M])


def _check_action(d, M, x):
    if len(M) != len(x) or not np.isfinite(x).all():
        raise ValueError("payoffs and POVM elements do not match")
    for m in M:
        if m.shape != (d, d) or not np.allclose(m, np.conj(m).T, rtol=0, atol=1e-10) or np.linalg.eigvalsh(m)[0] < -1e-10 or np.trace(m).real <= 0:
            raise ValueError("POVM elements must be non-zero and positive semidefinite")
    if not np.allclose(sum(M), np.eye(d), rtol=0, atol=1e-9):
        raise ValueError("POVM elements do not sum to the identity")


def action_loss(rho: np.ndarray, sigma: np.ndarray, M, x) -> float:
    """Growth lost by the action (POVM M, payoffs x) relative to the optimal bet against {sigma}."""
    x = np.asarray(x, float)
    _check_action(len(rho), M, x)
    if (x < 0).any() or x @ _probabilities(sigma, M) > 1 + LEGAL_TOL:
        raise ValueError("illegal bet")
    if (x == 0).any():                    # rho is full rank, so every non-zero element has positive probability
        return np.inf
    return growth(rho, optimal_bet_simple(rho, sigma)) - float(_probabilities(rho, M) @ np.log(x))


def lemma5_sides(rho, sigma, M, x, X, theta) -> tuple[float, float]:
    """Both sides of the information bound (Lemma 7 of the paper) for rho' = rho + theta X (so Y = 0): (KL divergence, bound).

    Spectral blocks are decided numerically: eigenvalues of the optimal bet within BLOCK_TOL (relative) count as equal and
    gaps up to RESOLVED_TOL are refused. For a true gap below BLOCK_TOL the constant is that of the merged blocks.
    """
    loss = action_loss(rho, sigma, M, x)                    # validates the action, also when theta = 0
    A = optimal_bet_simple(rho, sigma)
    lam, V = np.linalg.eigh(A)
    steps = np.diff(lam) / lam[-1]
    if ((steps > BLOCK_TOL) & (steps < RESOLVED_TOL)).any():
        raise ValueError("spectral blocks of the optimal bet are not numerically resolved")
    block = np.r_[0, np.cumsum(steps > BLOCK_TOL)]
    if not np.allclose(X, np.conj(X).T, rtol=0, atol=1e-10) or abs(np.trace(X)) > 1e-10:
        raise ValueError("X must be Hermitian and traceless")
    if block[-1] == 0:
        raise ValueError("the optimal bet has a single spectral block: no hidden direction exists")
    XV = V.conj().T @ X @ V
    if np.abs(XV[block[:, None] == block[None]]).max() > 1e-8:
        raise ValueError("X is not hidden")
    a, B = np.linalg.eigvalsh(rho)[0], 1 / np.linalg.eigvalsh(sigma)[0]
    if np.linalg.eigvalsh(rho + theta * X)[0] < a / 2 - 1e-12:
        raise ValueError("theta too large: need rho' >= (a/2) I")
    eta = np.diff(lam)[np.diff(block) > 0].min() / (2 * B)
    C1 = 1 / (a * (eta - np.log1p(eta) if eta > 1e-4 else eta ** 2 / 2 - eta ** 3 / 3))
    p, q = _probabilities(rho, M), _probabilities(rho + theta * X, M)
    scale = theta ** 2 * np.linalg.norm(X, 2) ** 2
    bound = 0.0 if scale == 0 else 20 / a * scale * C1 * loss   # convention 0 * inf = 0
    return float(p @ np.log(p / q)), float(bound)
