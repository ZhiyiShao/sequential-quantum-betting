# Criteria fixed before the recorded run

English translation of the relevant part of the internal specification of 25 December 2026.

## Runs
Each cell has 2,000 trajectories. Horizons run from 1e3 to 1e8 with four points per decade (to 1e5 for a known direction).

| Label | Content | Parameters |
|---|---|---|
| R1 | qubit, unknown Bloch vector | length 0.3, 0.6, 0.9, along z and along (3,4,-2); c = 0.5, 1, 2 and c* |
| R2 | known axis, unknown probability | p = 0.65, 0.8, 0.95 |
| R3 | isotropic two-qubit state, unknown and known direction | F = 0.6, 0.75, 0.9; c = 1 and c* |
| R4 | false rejection | alpha = 0.05, 0.01; maximally mixed and adversarial separable source; 20,000 runs of 2,000 rounds |
| R3s | as R3, horizons 10 to 1e5 | descriptive only, not part of the decision |

## Decision rule
The numerics count as consistent with the theory only if **all** of the following hold:
- all acceptance tests pass;
- for every parameter set of R1 and R3 with c = 1, the growth exponent between 1e7 and 1e8 lies in 0.50 +/- 0.03 and the regret at 1e8 differs from the predicted leading term by at most 10%;
- for every parameter set of R2, the slope against ln n lies in 0.50 +/- 0.06;
- in R4 every number of false rejections is positive and at most alpha N + 3 sqrt(alpha (1-alpha) N).

If any item fails, the outcome is "not consistent"; parameters are not changed and no trajectories are added to repair it.

## Outcome
**Not met: 14 of the 16 deciding cells pass.** The two qubit cells with r = 0.9 and c = 1 fail both the exponent and the 10% criterion. The paper reports this and gives the next-order term of the expansion, which was not part of the criteria.

## What "fixed before" means here
- The specification and the acceptance tests were committed to a private repository (commit 252843a, 25 December 2026, 19:29:19 -0500), the implementation in the next commit (9efa22a, 19:31:08), and the recorded run started at 19:31:22 (00:31:22 UTC on 26 December) from that commit with a clean working tree.
- These are local git timestamps. They were not registered with a third party.
- Smaller smoke tests preceded the recorded run. After one of them the descriptive run R3s was added, because its original grid started too late to show where the two costs separate. The decision rule was not changed.
