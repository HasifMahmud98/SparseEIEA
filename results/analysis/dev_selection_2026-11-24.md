# Selection of τ and k on the development split (24 Nov 2026)

Development split: FB15K-YAGO15K 50% (5,600 test pairs), EIEA's fused scores at its last evaluation (epoch 69, `final.npy`), visual modality excluded. Runs: `compare_FB_YAGO_0.5_withname_dev_20261124_105255.json` and `compare_FB_YAGO_0.5_noname_dev_20261124_110029.json` (code commit `bc7ac1c`, RTX 3060). No other split had been run with `compare_assign.py` when these values were fixed.

Rule (Section III of the paper): τ is the value in {0.002, 0.005, 0.01, 0.02} with the best dense Hits@1; k is the smallest union k in {50, 100, 200, 500, 1000} whose Hits@1 does not differ from dense at that τ (McNemar's exact test, p > 0.05, unadjusted).

## Dense Sinkhorn, Hits@1 (%)

| τ | 0.002 | 0.005 | 0.01 | 0.02 |
|---|---|---|---|---|
| w/ Name | 97.36 | 97.41 | **97.43** | 97.12 |
| w/o Name | 81.04 | 81.18 | 81.57 | **81.73** |

## SparseEIEA (union) against dense at the chosen τ

Δ: SparseEIEA minus dense, Hits@1 points, paired bootstrap 95% interval (2,000 resamples, seed 0). b / c: entities correct only under dense / only under SparseEIEA. Recall: share of test entities whose gold match is in the candidate set.

| Setting (τ) | k | Hits@1 | Δ [95% CI] | b / c | McNemar p | Recall |
|---|---|---|---|---|---|---|
| w/ Name (0.01) | **50** | 97.27 | −0.16 [−0.34, +0.02] | 17 / 8 | 0.108 | 99.46 |
| | 100 | 97.41 | −0.02 [−0.12, +0.09] | 6 / 5 | 1.000 | 99.55 |
| | 200 | 97.39 | −0.04 [−0.12, +0.05] | 4 / 2 | 0.688 | 99.61 |
| | 500 | 97.39 | −0.04 [−0.09, +0.00] | 2 / 0 | 0.500 | 99.75 |
| | 1000 | 97.43 | +0.00 [+0.00, +0.00] | 0 / 0 | 1.000 | 99.80 |
| w/o Name (0.02) | **50** | 81.80 | +0.07 [−0.16, +0.30] | 23 / 27 | 0.672 | 95.48 |
| | 100 | 81.80 | +0.07 [−0.12, +0.29] | 15 / 19 | 0.608 | 96.88 |
| | 200 | 81.77 | +0.04 [−0.11, +0.18] | 8 / 10 | 0.815 | 97.82 |
| | 500 | 81.82 | +0.09 [+0.00, +0.18] | 1 / 6 | 0.125 | 98.82 |
| | 1000 | 81.73 | +0.00 [−0.07, +0.07] | 2 / 2 | 1.000 | 99.38 |

All 48 runs converged to a column marginal error below 10⁻³ except SparseEIEA w/ Name at τ = 0.002 with k ≤ 200 (error 1.1–1.4 × 10⁻³ after 5,000 iterations; not used).

## Frozen values

| Setting | τ | k |
|---|---|---|
| w/ Name (structure + name + attribute) | 0.01 | 50 |
| w/o Name (structure + attribute) | 0.02 | 50 |

Notes for the paper:
- k = 50 is the smallest value of the grid, and τ = 0.02 (w/o Name) the largest; a reviewer may ask about values beyond the grid. The rule was fixed before the runs, so the grid is kept.
- w/ Name at k = 50 is the closest call (17 / 8 discordant, p = 0.108). The 20% splits have up to 1.8 times as many test pairs, so a significant gap there at k = 50 is possible; the k sweep (50–1000) on every split reports this either way.
- τ = 0.02 is EIEA's own Sinkhorn temperature (`eps = 0.02` in `run_0.2.py`).

## Check: the saved matrix reproduces EIEA's own evaluation

On the development split, dense Sinkhorn at EIEA's temperature (τ = 0.02) on `final.npy` gives 97.12 (w/ Name) and 81.73 (w/o Name); EIEA's own evaluation at the same epoch gives 97.14 and 81.77. The small difference is expected: EIEA stops Sinkhorn after at most 100 iterations, `compare_assign.py` after convergence (at most 5,000).

## EIEA: our runs against EIEA's Table 1 (Hits@1, %)

Ours: last evaluation (epoch 69) and best evaluation over epochs (selected on the test set, as EIEA's `max_hit0`), released RoBERTa-based scores, no visual modality. Reported: EIEA-L w/ CSP, EIEA Table 1.

| Split | w/o Name: ours last / best / reported | w/ Name: ours last / best / reported |
|---|---|---|
| FB15K-DB15K 20% | 74.73 / 75.27 / 76.1 | 93.79 / 94.47 / 99.5 |
| FB15K-DB15K 50% | 85.74 / 86.81 / 87.1 | 97.70 / 98.15 / 99.8 |
| FB15K-DB15K 80% | 95.45 / 95.80 / 96.9 | 99.53 / 99.73 / 100.0 |
| FB15K-YAGO15K 20% | 76.77 / 79.29 / 82.6 | 96.63 / 97.30 / 99.5 |
| FB15K-YAGO15K 50% | 81.77 / 83.45 / 87.2 | 97.14 / 98.21 / 99.7 |
| FB15K-YAGO15K 80% | 87.00 / 88.79 / 91.5 | 98.75 / 99.24 / 99.9 |

Our runs are 0.5 to 5.8 points below the reported values (last evaluation). Likely causes, not yet separated: the released matrices use a RoBERTa encoder, whereas EIEA-Q and EIEA-L in Table 1 use other encoders, which EIEA itself reports to be stronger (FB15K-DB15K 20%, w/ Name: 97.21 with RoBERTa against 99.5 for EIEA-L w/ CSP; ours: 93.79); the visual modality is left out; the last rather than the best evaluation is used; a single run. Table I should therefore show "EIEA (our run)" next to SparseEIEA on the same scores, and mark the published EIEA rows as reported with their own encoders.
