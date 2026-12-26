"""Expected log-wealth of the strategy that learns the entanglement direction, F = 0.9, c = 1, after n = 1000 copies,
without Monte Carlo error: enumeration of the nine binomial counts after each exploration (2,917,149 combinations).
The value depends slightly on how ties in the matrix projection are resolved (NumPy's singular vectors)."""
import sys
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qresearch.betting.simulate import PHI_T, nearest_reflection  # noqa: E402

F, N_COPIES = 0.9, 1000


def expected_log_wealth() -> float:
    w, mean, total, count = (4 * F - 1) / 3, PHI_T.ravel() * (4 * F - 1) / 3, 0.0, 0
    for k in range(9, 32):                                       # explorations take place in rounds 1, 4, 9, ..., 961
        m = [k // 9 + (j < k % 9) for j in range(9)]
        prob = [np.array([comb(mj, h) * ((1 + mean[j]) / 2) ** h * ((1 - mean[j]) / 2) ** (mj - h) for h in range(mj + 1)]) for j, mj in enumerate(m)]
        weight = np.array([1.0])
        for q in prob:
            weight = np.multiply.outer(weight, q).ravel()
        T = np.stack(np.meshgrid(*[(2 * np.arange(mj + 1) - mj) / mj for mj in m], indexing="ij"), -1).reshape(-1, 3, 3)
        count += len(T)
        success = sum(weight[a:a + 200000] @ ((1 + w * np.einsum("ij,kij->k", PHI_T, nearest_reflection(T[a:a + 200000]))) / 4)
                      for a in range(0, len(T), 200000))
        total += min(2 * k, N_COPIES - k * k) * (success * np.log(2 * F) + (1 - success) * np.log(2 * (1 - F)))
    assert count == 2917149
    return float(total)


if __name__ == "__main__":
    print(f"expected log-wealth {expected_log_wealth():.4f} nats")
