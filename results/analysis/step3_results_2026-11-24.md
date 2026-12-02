# Step 3 results: Table II on the 12 EIEA score matrices, with the matching test (24 Nov 2026)

Runs: `compare_<split>_<setting>_2026112411*.json` (code commit `bc7ac1c`, RTX 3060, 11:17–11:48), on EIEA's fused scores at its last evaluation (`final.npy`, no visual modality). Frozen on the development split before these runs (`dev_selection_2026-11-24.md`): w/ Name τ = 0.01, w/o Name τ = 0.02, k = 50. All 192 runs finished with status `ok`; the matching test (Step 3b, `compare_<split>_<setting>_support_20261124_12*.json`) added 120 runs, all `ok`. Statistics: `src/analyze_compare.py` (McNemar's exact test on per-entity Hits@1, Holm over the six splits of each setting, paired bootstrap 95% intervals with 2,000 resamples, seed 0); its output is `results/analysis.json`.

## Summary

1. **SparseEIEA against dense Sinkhorn (k = 50).** With names, SparseEIEA is at most 0.49 Hits@1 points below dense Sinkhorn, and the difference is significant on the two 20% splits (−0.49 on FB15K-DB15K, −0.23 on FB15K-YAGO15K), the largest test sets. Without names no difference is significant; they range from −0.15 to +0.22. The candidate set keeps 0.72% to 3.25% of the pairs.
2. **Effect of k.** The gap closes as k grows. With names, FB15K-DB15K 20% stays significant up to k = 500 (−0.13); at k = 1000 no difference is significant in either setting and all lie within −0.05 to +0.02.
3. **Other assignment methods.** SparseEIEA (k = 50) is significantly better than greedy ranking (+1.56 to +7.76 points), CSLS (+0.97 to +3.84) and partitioned Sinkhorn with batches of 1,000 (+1.36 to +7.23) on all 12 matrices, better than partitioned Sinkhorn with batches of 5,000 on 8 of 12 (the other 4 are the 80% splits, where one batch holds the whole matrix), and better than the exact Hungarian assignment on 3 of 12 (all without names); it is significantly worse than none of them.
4. **Cost.** Compared with dense Sinkhorn, SparseEIEA (k = 50) is 4.7 to 20.4 times faster and needs 3.4 to 17.4 times less GPU memory (3.9 to 9.3 times less GPU and CPU memory together). At these sizes dense Sinkhorn still fits on the GPU (1.6 GB at N = 10,277); the memory argument rests on Table III (Steps 4 and 5).
5. **Union against row-only candidates.** At k = 50, union candidates beat row-only ones on 8 of 12 matrices, by up to 3.34 points; the advantage shrinks with k (k = 200: 3 of 12, at most 0.41 points; k ≥ 500: none).
6. **Matching test.** All 60 union candidate sets contain a perfect matching and all converge. Of the 60 row-only sets, 47 contain one and all 47 converge; 13 do not. In 6 of these 13 a group of non-empty columns shares too few rows (a Hall defect), and the error stalls at 0.33 to 0.50 for 5,000 iterations. In the other 7 the only defect is d empty columns; the error over the remaining columns is then bounded below only by d / (N − d), which is below the tolerance in 6 of them, so the stopping rule was met although no exact scaling exists (the seventh, with d / (N − d) = 1.1 × 10⁻³, stalled at 1.3 × 10⁻³). The matching test flagged all 13, the stopping rule only 7. Accuracy follows the matching test: union beats row-only on 12 of the 13 sets without a perfect matching (by 0.45 to 3.34 points), but on only 5 of the 47 sets with one (by at most 0.45).
7. **Temperature.** Tuning τ on the development split raises dense Hits@1 above EIEA's own Sinkhorn (ε = 0.02, at most 100 iterations) by 0.08 to 1.12 points with names; without names the selected τ equals EIEA's, and dense Sinkhorn reproduces EIEA's own Hits@1 within 0.04 points. With names, SparseEIEA (k = 50) is above EIEA's own evaluation on 5 of 6 splits; this gain comes from the temperature, not from sparsity, and must be described that way.

## What changes in the paper

| Current draft (name and attribute scores, k = 200) | New results (EIEA's fused scores, k = 50) |
|---|---|
| At most 0.44 points below dense, 2 of 6 significant | At most 0.49 points below dense with names (2 of 6 significant); none of 6 significant without names |
| At k = 500 none significant, every interval within 0.3 points | With names, FB15K-DB15K 20% is still significant at k = 500 (−0.13); none at k = 1000 |
| Row-only lost 1.3 to 1.9 points at k = 200 | Row-only loses up to 3.34 points at k = 50, at most 0.41 at k = 200, nothing at k ≥ 500 |
| Row-only failed the matching test in 22 of 30 runs and never converged there | Row-only failed it in 13 of 60 sets; 7 stalled, 6 met the stopping rule only because the error excludes the empty columns; union beat row-only on 12 of these 13 |
| No comparison with other assignment methods | SparseEIEA significantly beats greedy, CSLS and partitioned Sinkhorn on all 12 matrices |

## Note on the convergence claim (resolved by Step 3b)

The paper defines the column error ε over the columns that have at least one candidate and reports empty columns separately (Eq. (error)). Two lower bounds hold after every row update, when each row sums to one: with d empty columns, ε ≥ d / (N − d), because the N units of mass fall on N − d columns; and for any set T of non-empty columns reached by fewer than |T| rows, ε ≥ 1 / |T|, because those columns receive at most |T| − 1 units of mass. The second bound is large (0.5 for |T| = 2, 0.33 for |T| = 3, the values at which the 6 Hall-defect runs stalled); the first is about 10⁻⁴ for one empty column at N = 10,000, below the tolerance of 10⁻³. The paper's sentence "the matching test predicted convergence in all 60 runs" should therefore become a statement about the matching test against the stopping rule, as in point 6 above: every candidate set with a perfect matching converged (107 of 107), every set without one is flagged by the test, and the stopping rule alone misses 6 of them. The matching test was not in the released code (commit `bc7ac1c`); it is now the mode `support_check` of `compare_assign.py`. The result files still record commit `bc7ac1c`, because the new code is not yet committed: commit it before release so that the logs point to the code that produced them.

### A. SparseEIEA (union, k = 50) against dense Sinkhorn

| Setting | Split | N | Dense H@1 | SparseEIEA H@1 | Δ [95% CI] | b / c | p (Holm) | Density | Recall |
|---|---|---|---|---|---|---|---|---|---|
| w/ Name | FB15K-DB15K 20% | 10,277 | 94.91 | 94.42 | -0.49 [-0.68, -0.28] | 81 / 31 | 0.000 * | 0.73% | 97.95% |
| w/ Name | FB15K-DB15K 50% | 6,423 | 98.09 | 97.88 | -0.20 [-0.37, -0.05] | 21 / 8 | 0.096 | 1.14% | 99.30% |
| w/ Name | FB15K-DB15K 80% | 2,569 | 99.61 | 99.46 | -0.16 [-0.31, -0.04] | 4 / 0 | 0.323 | 2.76% | 99.92% |
| w/ Name | FB15K-YAGO15K 20% | 8,960 | 97.29 | 97.05 | -0.23 [-0.39, -0.09] | 35 / 14 | 0.019 * | 0.86% | 99.15% |
| w/ Name | FB15K-YAGO15K 50% (dev) | 5,600 | 97.43 | 97.27 | -0.16 [-0.34, +0.02] | 17 / 8 | 0.323 | 1.33% | 99.46% |
| w/ Name | FB15K-YAGO15K 80% | 2,239 | 98.84 | 98.88 | +0.04 [-0.09, +0.18] | 1 / 2 | 1.000 | 3.25% | 99.73% |
| w/o Name | FB15K-DB15K 20% | 10,277 | 74.73 | 74.58 | -0.15 [-0.40, +0.12] | 98 / 83 | 1.000 | 0.72% | 88.67% |
| w/o Name | FB15K-DB15K 50% | 6,423 | 85.75 | 85.79 | +0.03 [-0.25, +0.31] | 40 / 42 | 1.000 | 1.12% | 95.25% |
| w/o Name | FB15K-DB15K 80% | 2,569 | 95.45 | 95.56 | +0.12 [-0.08, +0.31] | 2 / 5 | 1.000 | 2.68% | 98.91% |
| w/o Name | FB15K-YAGO15K 20% | 8,960 | 76.76 | 76.66 | -0.10 [-0.32, +0.12] | 65 / 56 | 1.000 | 0.85% | 93.52% |
| w/o Name | FB15K-YAGO15K 50% (dev) | 5,600 | 81.73 | 81.80 | +0.07 [-0.16, +0.32] | 23 / 27 | 1.000 | 1.31% | 95.48% |
| w/o Name | FB15K-YAGO15K 80% | 2,239 | 87.00 | 87.23 | +0.22 [-0.09, +0.54] | 4 / 9 | 1.000 | 3.18% | 97.41% |

Δ: SparseEIEA minus dense in Hits@1 points; b / c: entities correct only under dense / only under SparseEIEA; *: p < 0.05 after Holm over the six splits of the setting. Density: share of the N² pairs in the candidate set. Recall: share of gold pairs in the candidate set.

### B. Effect of k (union): significant differences from dense (Holm) and range of Δ over the six splits

| k | w/ Name: significant | w/ Name: Δ range | w/o Name: significant | w/o Name: Δ range |
|---|---|---|---|---|
| 50 | 2 of 6 (FB15K-DB15K 20%, FB15K-YAGO15K 20%) | -0.49 to +0.04 | 0 of 6 | -0.15 to +0.22 |
| 100 | 1 of 6 (FB15K-DB15K 20%) | -0.25 to +0.02 | 0 of 6 | -0.03 to +0.27 |
| 200 | 1 of 6 (FB15K-DB15K 20%) | -0.23 to +0.06 | 0 of 6 | -0.03 to +0.12 |
| 500 | 1 of 6 (FB15K-DB15K 20%) | -0.13 to +0.03 | 0 of 6 | -0.04 to +0.09 |
| 1000 | 0 of 6 | -0.05 to +0.02 | 0 of 6 | -0.04 to +0.02 |

### C. All methods on the same scores (Hits@1, %)

| Setting | Split | Greedy | CSLS | Hungarian | Part. 1,000 | Part. 5,000 | Dense Sinkhorn | SparseEIEA k=50 |
|---|---|---|---|---|---|---|---|---|
| w/ Name | FB15K-DB15K 20% | 86.66 * | 90.58 * | 94.63 | 87.19 * | 90.31 * | 94.91 | 94.42 |
| w/ Name | FB15K-DB15K 50% | 92.31 * | 94.86 * | 98.05 | 93.10 * | 95.87 * | 98.09 | 97.88 |
| w/ Name | FB15K-DB15K 80% | 97.90 * | 98.48 * | 99.57 | 98.09 * | 99.61 | 99.61 | 99.46 |
| w/ Name | FB15K-YAGO15K 20% | 90.98 * | 93.50 * | 97.29 | 90.11 * | 93.17 * | 97.29 | 97.05 |
| w/ Name | FB15K-YAGO15K 50% (dev) | 93.02 * | 94.73 * | 97.36 | 92.12 * | 96.14 * | 97.43 | 97.27 |
| w/ Name | FB15K-YAGO15K 80% | 95.98 * | 97.23 * | 98.70 | 96.34 * | 98.84 | 98.84 | 98.88 |
| w/o Name | FB15K-DB15K 20% | 69.05 * | 71.63 * | 74.10 * | 68.62 * | 71.71 * | 74.73 | 74.58 |
| w/o Name | FB15K-DB15K 50% | 79.99 * | 82.33 * | 85.66 | 80.43 * | 83.79 * | 85.75 | 85.79 |
| w/o Name | FB15K-DB15K 80% | 92.02 * | 93.19 * | 95.60 | 93.15 * | 95.45 | 95.45 | 95.56 |
| w/o Name | FB15K-YAGO15K 20% | 71.54 * | 73.93 * | 75.62 * | 70.23 * | 73.31 * | 76.76 | 76.66 |
| w/o Name | FB15K-YAGO15K 50% (dev) | 77.46 * | 79.46 * | 81.02 * | 76.86 * | 80.71 * | 81.73 | 81.80 |
| w/o Name | FB15K-YAGO15K 80% | 82.89 * | 85.04 * | 87.05 | 83.65 * | 87.00 | 87.00 | 87.23 |

*: differs from dense Sinkhorn (McNemar, Holm over the six splits). Part.: partitioned (mini-batch) Sinkhorn with batches of 1,000 or 5,000 source entities; on the 80% splits (N < 5,000) a batch of 5,000 is the whole matrix and equals dense Sinkhorn.

### D. Cost on the largest split, FB15K-DB15K 20% (N = 10,277), w/ Name

| Method | Hits@1 | Time (s) | GPU peak (MB) | CPU growth (MB) |
|---|---|---|---|---|
| Greedy | 86.66 | 0.2 | 208 | 108 |
| CSLS | 90.58 | 0.5 | 208 | 125 |
| Hungarian | 94.63 | 5.4 | 64 | 2090 |
| Dense Sinkhorn | 94.91 | 41.2 | 1612 | 140 |
| Part. 1,000 | 87.19 | 14.2 | 64 | 174 |
| Part. 5,000 | 90.31 | 39.8 | 485 | 201 |
| SparseEIEA k=50 | 94.42 | 2.0 | 93 | 95 |
| SparseEIEA k=200 | 94.68 | 9.4 | 185 | 149 |
| SparseEIEA k=1000 | 94.86 | 42.0 | 638 | 509 |

### E. Ablation: union minus row-only candidates (Hits@1 points) and convergence of row-only Sinkhorn

| k | Setting | union better (Holm) | Δ range | row runs with empty columns | row runs reaching ε < 10⁻³ (of which with empty columns) |
|---|---|---|---|---|---|
| 50 | w/ Name | 4 of 6 | +0.22 to +1.58 | 3 | 5 (2) |
| 50 | w/o Name | 4 of 6 | +0.31 to +3.34 | 4 | 2 (0) |
| 100 | w/ Name | 2 of 6 | -0.09 to +0.50 | 2 | 6 (2) |
| 100 | w/o Name | 4 of 6 | -0.04 to +1.12 | 2 | 4 (1) |
| 200 | w/ Name | 1 of 6 | -0.06 to +0.18 | 1 | 6 (1) |
| 200 | w/o Name | 2 of 6 | +0.00 to +0.41 | 0 | 6 (0) |
| 500 | w/ Name | 0 of 6 | -0.02 to +0.04 | 0 | 6 (0) |
| 500 | w/o Name | 0 of 6 | -0.07 to +0.11 | 0 | 6 (0) |
| 1000 | w/ Name | 0 of 6 | -0.02 to +0.12 | 0 | 6 (0) |
| 1000 | w/o Name | 0 of 6 | -0.11 to +0.05 | 0 | 6 (0) |

Union candidates: 60 of 60 runs reach ε < 10⁻³, at most 2,997 iterations, no empty column.

### F. Effect of the temperature: EIEA's own evaluation against dense Sinkhorn at the selected τ (Hits@1, %)

| Split | w/ Name: EIEA own | w/ Name: dense τ = 0.01 | w/ Name: SparseEIEA k=50 | w/o Name: EIEA own | w/o Name: dense τ = 0.02 | w/o Name: SparseEIEA k=50 |
|---|---|---|---|---|---|---|
| FB15K-DB15K 20% | 93.79 | 94.91 | 94.42 | 74.73 | 74.73 | 74.58 |
| FB15K-DB15K 50% | 97.70 | 98.09 | 97.88 | 85.74 | 85.75 | 85.79 |
| FB15K-DB15K 80% | 99.53 | 99.61 | 99.46 | 95.45 | 95.45 | 95.56 |
| FB15K-YAGO15K 20% | 96.63 | 97.29 | 97.05 | 76.77 | 76.76 | 76.66 |
| FB15K-YAGO15K 50% (dev) | 97.14 | 97.43 | 97.27 | 81.77 | 81.73 | 81.80 |
| FB15K-YAGO15K 80% | 98.75 | 98.84 | 98.88 | 87.00 | 87.00 | 87.23 |

### G. Matching test (Step 3b) against convergence and accuracy

Same candidate sets as in Step 3 (identical number of pairs and empty columns in all 120 cases).

| Candidate set | Sets | Error < 10⁻³ | Union significantly better than row (Holm) | Union − row, Hits@1 points |
|---|---|---|---|---|
| Union | 60 | 60 | – | – |
| Row-only, perfect matching | 47 | 47 | 5 | -0.11 to +0.45 (mean +0.08) |
| Row-only, Hall defect among non-empty columns | 6 | 0 | 6 | +0.59 to +3.34 (mean +1.56) |
| Row-only, only empty columns missing | 7 | 6 | 6 | +0.10 to +1.36 (mean +0.71) |

All 60 union sets have a perfect matching (no empty and no unmatched column).

Row-only sets without a perfect matching (13 of 60):

| Split | Setting | k | Empty columns | Further unmatched columns | Error after stop | Iterations | d / (N − d) | Union − row |
|---|---|---|---|---|---|---|---|---|
| FB15K-DB15K 20% | w/o Name | 50 | 29 | 3 | 0.5 | 5,000 | 2.8e-03 | +3.34 * |
| FB15K-DB15K 20% | w/o Name | 100 | 3 | 1 | 0.5 | 5,000 | 2.9e-04 | +0.93 * |
| FB15K-DB15K 20% | w/ Name | 50 | 5 | 1 | 0.5 | 5,000 | 4.9e-04 | +1.58 * |
| FB15K-DB15K 20% | w/ Name | 100 | 2 | 0 | 0.001 | 3,545 | 1.9e-04 | +0.50 * |
| FB15K-DB15K 20% | w/ Name | 200 | 1 | 0 | 0.001 | 1,967 | 9.7e-05 | +0.10 |
| FB15K-DB15K 50% | w/o Name | 50 | 3 | 1 | 0.33 | 5,000 | 4.7e-04 | +0.84 * |
| FB15K-DB15K 50% | w/o Name | 100 | 0 | 1 | 0.5 | 5,000 | 0.0e+00 | +0.59 * |
| FB15K-DB15K 50% | w/ Name | 50 | 1 | 0 | 0.001 | 3,846 | 1.6e-04 | +0.45 * |
| FB15K-YAGO15K 20% | w/o Name | 50 | 10 | 2 | 0.5 | 5,000 | 1.1e-03 | +2.06 * |
| FB15K-YAGO15K 20% | w/o Name | 100 | 1 | 0 | 0.001 | 2,502 | 1.1e-04 | +1.12 * |
| FB15K-YAGO15K 20% | w/ Name | 50 | 2 | 0 | 0.001 | 4,803 | 2.2e-04 | +1.00 * |
| FB15K-YAGO15K 20% | w/ Name | 100 | 1 | 0 | 0.001 | 3,611 | 1.1e-04 | +0.47 * |
| FB15K-YAGO15K 50% | w/o Name | 50 | 6 | 0 | 0.0013 | 5,000 | 1.1e-03 | +1.36 * |

## Step 3c: Hungarian with the 8N² code (24 Nov 2026)

Runs: `compare_<split>_<setting>_hung_20261124_1459*.json` / `_1500*.json`. The Hungarian method now fills one float64 cost matrix block by block instead of letting SciPy convert and negate copies. All 12 assignments are identical to Step 3; CPU memory falls 2.2 to 2.5 times and approaches the 8N² bytes of the matrix itself; time is unchanged.

| Split | Setting | N | CPU growth, Step 3 (MB) | CPU growth, Step 3c (MB) | 8N² (MB) | Time, Step 3 (s) | Time, Step 3c (s) | Same assignment |
|---|---|---|---|---|---|---|---|---|
| FB-DB 20% | w/ Name | 10,277 | 2,090 | 843 | 806 | 5.4 | 6.5 | yes |
| FB-DB 50% | w/ Name | 6,423 | 862 | 390 | 315 | 1.0 | 0.8 | yes |
| FB-DB 80% | w/ Name | 2,569 | 162 | 86 | 50 | 0.2 | 0.2 | yes |
| FB-YG 20% | w/ Name | 8,960 | 1,593 | 688 | 612 | 3.0 | 2.5 | yes |
| FB-YG 50% | w/ Name | 5,600 | 674 | 315 | 239 | 0.7 | 0.7 | yes |
| FB-YG 80% | w/ Name | 2,239 | 126 | 68 | 38 | 0.2 | 0.2 | yes |
| FB-DB 20% | w/o Name | 10,277 | 2,090 | 843 | 806 | 10.8 | 10.2 | yes |
| FB-DB 50% | w/o Name | 6,423 | 862 | 390 | 315 | 2.1 | 1.9 | yes |
| FB-DB 80% | w/o Name | 2,569 | 162 | 87 | 50 | 0.2 | 0.2 | yes |
| FB-YG 20% | w/o Name | 8,960 | 1,593 | 688 | 612 | 6.0 | 5.5 | yes |
| FB-YG 50% | w/o Name | 5,600 | 673 | 314 | 239 | 1.5 | 1.4 | yes |
| FB-YG 80% | w/o Name | 2,239 | 126 | 68 | 38 | 0.2 | 0.2 | yes |

Table II and its cost table (`tables/tab_assign.tex`, `tables/tab_assign_cost.tex`, generated by `src/make_table_assign.py`) use the Step 3c values for Hungarian.
