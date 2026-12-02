# Results

Every number in the paper can be traced to a file here. Score matrices (`.npy`) are not included; Step 1 of `docs/REPRODUCE.md` regenerates them.

| Folder | Contents | Used for |
|---|---|---|
| `compare/` | one `compare_<tag>_<time>.json` per call of `compare_assign.py`, with `logs/` (one `.log` and `.cfg.json` per run) and `ranks/` (rank of the gold target for every test entity, one file per run) | everything below |
| `eiea_runs/` | EIEA's own `eval_log.json` for each of the 12 runs (Hits@1, Hits@10, MRR at every evaluation), and the console logs in `logs/` | "EIEA (our run)" in Table I; reproduction check |
| `openea/` | `meta.json` of the two OpenEA embeddings (pairs read, share of identical names, model) | Section IV-A |
| `analysis/` | `analysis_2026-11-24.json` (all significance tests and intervals for Tables I–III), `scaling_2026-12-02.json` (Table IV and its tests and slopes) and the reports of each step (`dev_selection_*.md`, `step3_results_*.md`, `step4_results_*.md`) | the text of Section IV |
| `published/` | `reported_eiea_table1.json`: published results, transcribed from EIEA's Table 1 and checked against the original papers (sources and corrections inside) | Table I |
| `paper/` | the generated tables (`tab_compare_mmea.tex`, `tab_assign.tex`, `tab_assign_cost.tex`, `tab_scaling.tex`) and figures (`fig_k.pdf`, `fig_matching.pdf`, `fig_overview.pdf`) | the paper |
| `v2_runs/` | the earlier runs: on EIEA's released matrices with equal-weight fusion, the first synthetic scaling runs (RTX 3060), and their tables and figures (`v2_runs/paper/`) | earlier version of the paper; the same Hits@1 as Table IV |

## Tags in `compare/`

| Tag | Step | Methods |
|---|---|---|
| `FB_YAGO_0.5_{withname,noname}_dev` | 2 | dense Sinkhorn and SparseEIEA over the τ and k grid (the two earliest `withname_dev` files are crashed first attempts and are not used) |
| `FB_{DB,YAGO}_{0.2,0.5,0.8}_{withname,noname}` | 3 | greedy, CSLS, Hungarian, dense Sinkhorn, partitioned Sinkhorn, row top-k and SparseEIEA at k = 50 to 1000 |
| `..._support` | 3b | matching test of row and union candidates at k = 50 to 1000 |
| `..._hung` | 3c | Hungarian with one float64 matrix (its time and memory are the ones reported) |
| `EN_{FR,DE}_100K_V1` | 4 | every method that fits on OpenEA 100K; dense Sinkhorn and Hungarian recorded as `not run` |
| `EN_{FR,DE}_100K_V1_support`, `..._ksweep` | 4b | matching test; SparseEIEA at k = 500 and 1000 |
| `synthetic_n<N>_d128_noise2.25` | 5 | greedy, CSLS, partitioned Sinkhorn, SparseEIEA at k = 50 and 200, dense Sinkhorn up to its first OOM, Hungarian up to 50,000 entities (Linux workstation) |

When a tag has several files, the analysis uses the newest.

## Fields of a run in `compare_*.json`

`results` holds one entry per run: `mode`, its settings (`tau`, `k`, `support`, `part_size`, ...), `status` (`ok`, `not run: ...`, `OOM (GPU)` or `OOM (CPU)`, `timeout ...`, `crashed ...`), `hits@1`, `hits@10`, `mrr` (`mrr_is_lower_bound` is true when a gold entity can fall outside the candidate set), `recall_support` (share of gold pairs among the candidates), `method_s` (time of the method, without loading), `gpu_peak_mb`, `cpu_delta_mb` (growth of the process's peak memory over its baseline), and for Sinkhorn runs `iters` and `col_marginal_err`. Matching-test runs add `perfect_matching`, `matching_size`, `empty_cols`, `unmatched_cols` and `unmatched_nonempty_cols`; partitioned runs add `alignment_loss` (share of gold pairs split across batches). `meta` records the command line, the Python and NumPy versions and the commit of the code.

Paths inside the logs are those of the machine that ran them.
