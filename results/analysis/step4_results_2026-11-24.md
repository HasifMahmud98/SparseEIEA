# Steps 4 and 4b: OpenEA 100K, a real dataset where dense assignment does not fit (24 Nov 2026)

Data: OpenEA v1.1 (the release whose DBpedia URIs keep the entity names), datasets EN_FR_100K_V1 and EN_DE_100K_V1, test pairs of fold 1 (70,000 each). Scores: S = (1 + cos) / 2 between LaBSE embeddings of the entity names taken from the URIs. τ = 0.01 and k = 50 are the frozen w/ Name values from the development split (FB15K-YAGO15K 50%), reused without retuning; k = 200 shows a larger memory budget. Hardware: the same RTX 3060 PC as Steps 1–3. Runs: `compare_EN_FR_100K_V1_20261124_131610.json`, `compare_EN_DE_100K_V1_20261124_132510.json` (code commit `bc7ac1c` plus the uncommitted changes of kit v12–v14). Statistics: `src/analyze_compare.py` (section `large` of `results/analysis_step4_2026-11-24.json`).

## Summary

1. **Dense assignment does not fit at this size.** At N = 70,000, dense Sinkhorn would need about 73 GiB of GPU memory and the Hungarian method about 40 GiB of RAM (8N², float64); the PC has 12 GB and 32 GB. Both are recorded as not run, from their memory requirement, without attempting the allocation. SparseEIEA runs with a GPU peak of 548 MB in under 30 s at k = 50.
2. **SparseEIEA beats every method that fits.** At the frozen k = 50, it is 3.41 to 6.04 Hits@1 points above greedy ranking, CSLS and partitioned Sinkhorn on both datasets, all significant (McNemar, Holm; p below 10⁻¹⁵).
3. **Partitioned Sinkhorn is limited by its batches.** 12% to 13% of the gold pairs fall into different batches and cannot be found, so it ends at or below greedy ranking (86.36 to 87.44 against 86.65 and 87.77), and its batches did not reach the tolerance within 5,000 iterations in three of four runs.
4. **Union against row-only candidates.** Row-only candidates at k = 50 leave 9 (EN–FR) and 23 (EN–DE) columns empty, do not converge (ε = 0.5 after 5,000 iterations), and lose 2.04 and 5.40 points to SparseEIEA; at k = 200 they still lose 0.36 and 1.61 points. On the MMKG matrices the row-only penalty had almost vanished at k = 200; at 70,000 entities it has not.
5. **k = 50 leaves a small margin at this size; k = 200 reaches the plateau.** SparseEIEA at k = 200 is 0.27 and 0.28 points better than at k = 50 (significant), consistent with the MMKG finding that the gap grows with the test set. Step 4b shows that k = 500 and 1000 add nothing further (no significant difference among k = 200, 500, 1000), so the frozen k = 50 is 0.28 points below the best that SparseEIEA reaches here, and the matching test explains the row-only failures (section below).

## Notes for the paper

- State that v1.1 is used and why: the v2.0 release encodes the DBpedia URIs to remove the name bias, which the OpenEA authors recommend for evaluating attribute-based alignment methods. Here every method receives the same name-based scores, so the comparison is between assignment strategies at a real size, not a leaderboard result.
- Hits@1 of SparseEIEA cannot be compared with dense Sinkhorn on this dataset, because dense Sinkhorn does not fit; the comparison with dense is the MMKG table, and this table compares with what fits.
- Memory: report GPU peak and, for dense Sinkhorn and Hungarian, the requirement (73 GiB and 40 GiB). CPU growth is the same 615 MB for every method (loading the embeddings) and is not informative here.

## Tables

### EN FR 100K (V1): N = 70,000 test pairs

LaBSE encoding of both sides: 50.5 s; identical names (case-insensitive): 58.0%.

| Method | H@1 | H@10 | MRR | Δ H@1 of SparseEIEA (k = 50) [95% CI] | Time (s) | GPU peak (MB) | Converged | Recall of the candidate set |
|---|---|---|---|---|---|---|---|---|
| Greedy ranking | 87.77 | 93.02 | 89.67 | +5.28 [+5.10, +5.46] * | 1.7 | 628 | – | – |
| CSLS | 89.32 | 94.23 | 91.11 | +3.72 [+3.56, +3.89] * | 6.7 | 628 | – | – |
| Partitioned Sinkhorn, batches of 1,000 | 87.01 | 87.44 | 87.21 | +6.04 [+5.86, +6.22] * | 50.5 | 555 | no (ε = 0.0016 after 5,000 it.) | 87.5% of gold pairs in one batch |
| Partitioned Sinkhorn, batches of 5,000 | 87.44 | 88.01 | 87.69 | +5.60 [+5.42, +5.79] * | 168.3 | 910 | yes (4,371 it.) | 88.2% of gold pairs in one batch |
| Row top-k, k = 50 | 91.01 | 94.25 | 92.30 | +2.04 [+1.91, +2.16] * | 37.4 | 548 | no (ε = 0.5 after 5,000 it.); 9 empty columns | 95.1% |
| Row top-k, k = 200 | 92.68 | 95.23 | 93.63 | +0.36 [+0.28, +0.45] * | 72.2 | 548 | yes (2,602 it.) | 96.2% |
| **SparseEIEA, k = 50 (frozen)** | 93.05 | 95.58 | 94.00 | reference | 29.5 | 548 | yes (2,511 it.) | 96.2% |
| SparseEIEA, k = 200 | 93.33 | 96.00 | 94.31 | -0.28 [-0.35, -0.21] * | 92.2 | 548 | yes (2,251 it.) | 97.1% |
| Dense Sinkhorn | – | – | – | – | – | – | – | not run: needs about 73.0 GiB (GPU), 12.0 GiB on the GPU |
| Hungarian | – | – | – | – | – | – | – | not run: needs about 40.2 GiB (RAM), 16.1 GiB of free RAM |

### EN DE 100K (V1): N = 70,000 test pairs

LaBSE encoding of both sides: 48.0 s; identical names (case-insensitive): 61.6%.

| Method | H@1 | H@10 | MRR | Δ H@1 of SparseEIEA (k = 50) [95% CI] | Time (s) | GPU peak (MB) | Converged | Recall of the candidate set |
|---|---|---|---|---|---|---|---|---|
| Greedy ranking | 86.65 | 91.78 | 88.52 | +5.11 [+4.93, +5.31] * | 1.7 | 628 | – | – |
| CSLS | 88.35 | 93.10 | 90.09 | +3.41 [+3.24, +3.57] * | 6.7 | 628 | – | – |
| Partitioned Sinkhorn, batches of 1,000 | 86.36 | 86.89 | 86.61 | +5.41 [+5.23, +5.59] * | 44.1 | 555 | no (ε = 0.0018 after 5,000 it.) | 86.9% of gold pairs in one batch |
| Partitioned Sinkhorn, batches of 5,000 | 86.67 | 87.38 | 86.98 | +5.10 [+4.91, +5.28] * | 167.7 | 913 | no (ε = 0.0014 after 5,000 it.) | 87.6% of gold pairs in one batch |
| Row top-k, k = 50 | 86.36 | 91.44 | 88.31 | +5.40 [+5.22, +5.58] * | 37.6 | 548 | no (ε = 0.5 after 5,000 it.); 23 empty columns | 93.6% |
| Row top-k, k = 200 | 90.15 | 93.45 | 91.40 | +1.61 [+1.50, +1.73] * | 65.0 | 548 | yes (2,342 it.); 1 empty column | 94.8% |
| **SparseEIEA, k = 50 (frozen)** | 91.76 | 94.44 | 92.80 | reference | 27.2 | 548 | yes (2,306 it.) | 95.2% |
| SparseEIEA, k = 200 | 92.04 | 94.83 | 93.08 | -0.27 [-0.34, -0.21] * | 77.0 | 548 | yes (1,905 it.) | 96.1% |
| Dense Sinkhorn | – | – | – | – | – | – | – | not run: needs about 73.0 GiB (GPU), 12.0 GiB on the GPU |
| Hungarian | – | – | – | – | – | – | – | not run: needs about 40.2 GiB (RAM), 16.0 GiB of free RAM |

Δ: Hits@1 of SparseEIEA (k = 50) minus the method's, in points, with a paired bootstrap 95% interval; *: significant under McNemar's test after Holm over the two datasets. A negative Δ means the method is better than SparseEIEA at k = 50. MRR of the candidate-set methods is a lower bound. CPU memory is not compared here: every run, including the two that were not run, grew by about 615 MB while loading the two 70,000 × 768 embedding matrices, and only SparseEIEA at k = 200 went beyond that (729 and 735 MB).

## Step 4b: larger k and the matching test (24 Nov 2026)

Runs: `compare_<dataset>_ksweep_20261124_14*.json` (SparseEIEA, union, k = 500 and 1000) and `compare_<dataset>_support_20261124_14*.json` (matching test, row and union, k = 50 to 1000), on the Step 4 embeddings.

### Effect of k (union candidates)

| Dataset | k | Hits@1 | Δ from k = 50 [95% CI] | Recall | Candidate pairs | Share of N² | Iterations | Time (s) | CPU growth (MB) |
|---|---|---|---|---|---|---|---|---|---|
| EN–FR | 50 | 93.05 | – | 96.18% | 5,067,807 | 0.10% | 2,511 | 29 | 616 |
| EN–FR | 200 | 93.33 | +0.28 [+0.21, +0.35] * | 97.07% | 19,815,363 | 0.40% | 2,251 | 92 | 729 |
| EN–FR | 500 | 93.32 | +0.28 [+0.21, +0.35] * | 97.50% | 48,715,366 | 0.99% | 2,028 | 343 | 1724 |
| EN–FR | 1000 | 93.32 | +0.28 [+0.21, +0.35] * | 97.76% | 96,090,247 | 1.96% | 2,034 | 512 | 3353 |
| EN–DE | 50 | 91.76 | – | 95.18% | 5,070,832 | 0.10% | 2,306 | 27 | 616 |
| EN–DE | 200 | 92.04 | +0.27 [+0.20, +0.34] * | 96.11% | 19,995,407 | 0.41% | 1,905 | 77 | 735 |
| EN–DE | 500 | 92.06 | +0.29 [+0.22, +0.37] * | 96.60% | 49,487,059 | 1.01% | 1,881 | 369 | 1750 |
| EN–DE | 1000 | 92.05 | +0.28 [+0.21, +0.36] * | 96.94% | 98,153,979 | 2.00% | 1,871 | 517 | 3424 |

*: significant (McNemar, Holm over the two datasets). Between k = 200, 500 and 1000 no difference is significant on either dataset (all p ≥ 0.2; at most 0.02 points apart), so Hits@1 has reached its plateau by k = 200, 0.27 to 0.29 points above k = 50. CPU growth includes the 615 MB taken by loading the embeddings; GPU peak was 548 MB in every run.

### Matching test and union against row-only candidates

| Dataset | k | Row: empty columns | Row: further unmatched | Row: perfect matching | Row: ε after stop | Union: perfect matching | Union − row, Hits@1 (same k) | Recall union / row |
|---|---|---|---|---|---|---|---|---|
| EN–FR | 50 | 9 | 1 | NO | 0.5 (5,000 it.) | yes | +2.04 * | 96.18% / 95.08% |
| EN–FR | 200 | 0 | 0 | yes | 0.001 (2,602 it.) | yes | +0.64 * | 97.07% / 96.25% |
| EN–FR | 500 | 0 | 0 | yes | not run | yes | not run | not run |
| EN–FR | 1000 | 0 | 0 | yes | not run | yes | not run | not run |
| EN–DE | 50 | 23 | 64 | NO | 0.5 (5,000 it.) | yes | +5.40 * | 95.18% / 93.60% |
| EN–DE | 200 | 1 | 0 | NO | 0.001 (2,342 it.) | yes | +1.88 * | 96.11% / 94.82% |
| EN–DE | 500 | 0 | 0 | yes | not run | yes | not run | not run |
| EN–DE | 1000 | 0 | 0 | yes | not run | yes | not run | not run |

*: McNemar p < 0.05 (p below 10⁻⁶⁰ in all four cases). Row-only Sinkhorn was run at k = 50 and 200 only (Step 4); at k = 500 and 1000 only the matching test was run.

Findings:

- **Union candidates always pass the matching test** (8 of 8 sets) and converge; row-only candidates fail it at k = 50 on both datasets and at k = 200 on EN–DE. EN–DE at k = 50 has 23 empty columns and 64 further columns that a maximum matching cannot cover (Hall defects); its error stalls at 0.5.
- **The stopping rule misses one failure again.** EN–DE at k = 200 has a single empty column: no perfect matching exists, yet the error over the other columns met the tolerance after 2,342 iterations (one column's mass spread over 69,999 others is about 1.4 × 10⁻⁵). The matching test flags it.
- **Column candidates help beyond convergence.** EN–FR at k = 200 passes the matching test and converges with row-only candidates, yet union candidates are still 0.64 points better, because they add gold pairs that no row's top-k contains (recall 97.07% against 96.25%). On the MMKG matrices this effect was small (union better on 5 of 47 sets with a perfect matching, by at most 0.45); on 70,000 entities with many near-duplicate names it is larger.
- **The cost of the frozen k.** k = 50 is 0.28 points below the plateau and 3 to 19 times faster than k = 200 to 1000 (28 s against 77 to 517 s). For a 70,000-entity problem the paper can present k as a budget: k = 200 reaches the plateau in about 1.5 minutes.

