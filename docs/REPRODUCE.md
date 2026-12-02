# Reproducing the experiments

This guide runs every experiment of the paper, in the order in which they were run. Each step lists its command, what it should print, how long it took on our machine, and where its results go. The results we obtained are already in `results/`; to rebuild the tables and figures from them without running anything, see "Regenerating the tables and figures" in the main README.

Times were measured on a Windows PC with an RTX 3060 (12 GB) and 32 GB of RAM. Step 5 was run on a Linux lab PC.

## Folder layout

EIEA's code and this repository sit side by side; every command below is run from the folder it names.

```text
<parent>/
├── EIEA/          https://github.com/Bubble-bubble77/EIEA, with its data; Step 1 writes dump/ here
└── SparseEIEA/    this repository
```

## Step 0. Self-test

```bash
cd SparseEIEA/src
python compare_assign.py selftest --device cuda:0
```

Seven checks per device, ending with `SELFTEST PASSED`: greedy ranking, CSLS, partitioned Sinkhorn (one batch equals dense; several batches lose only the split pairs), Hungarian (same assignment as on the full matrix), the matching test (identity matrix has a perfect matching; a Hall defect is found) and SparseEIEA with k = N (equals dense). The PyTorch warning about a non-writable NumPy array is harmless.

## Step 1. Run EIEA and save its fused scores

SparseEIEA has to run on EIEA's own scores: the mean of its learned structure score and its name, attribute and visual scores, which EIEA passes to Sinkhorn.

1. **Data.** Put EIEA's `MMEA-data` and `ECS_results` in `EIEA/data` (layout in `data/README.md`).
2. **Patch EIEA.** From `EIEA/src`:

   ```bash
   patch -p0 < ../../SparseEIEA/eiea_patch/eiea_sparseeiea.patch
   cp ../../SparseEIEA/eiea_patch/check_eiea_setup.py ../../SparseEIEA/eiea_patch/run_eiea_all.* ../../SparseEIEA/eiea_patch/quick_test_eiea.bat .
   ```

   On Windows without `patch`, use `git apply --ignore-whitespace ..\..\SparseEIEA\eiea_patch\eiea_sparseeiea.patch` or apply it in an editor. `eiea_patch/README.md` describes every change.
3. **Check, quick test, run** (from `EIEA/src`):

   ```bash
   python check_eiea_setup.py
   quick_test_eiea.bat          # Windows; 10 epochs on FB15K-YAGO15K 80%
   run_eiea_all.bat             # Windows; or: bash run_eiea_all.sh
   ```

The 12 runs are 6 splits (FB15K-DB15K and FB15K-YAGO15K at 20%, 50% and 80% seeds) × 2 settings:

- `withname`: structure + name + attribute (`EIEA_EXCLUDE=V`);
- `noname`: structure + attribute (`EIEA_EXCLUDE=V,N`).

Each full run of 70 epochs took 17 to 22 minutes; all 12 took 3 h 48 min. A run with a `done.txt` is skipped when the script is started again. Each run writes `EIEA/dump/<split>_<setting>/`:

- `final.npy`: the fused matrix at the last evaluation (epoch 69). **All experiments use this one**, which involves no selection on the test set.
- `best.npy`: the matrix at the evaluation with the highest test Hits@1, which EIEA's code tracks; kept only for reference.
- `eval_log.json`: EIEA's Hits@1, Hits@10 and MRR at every evaluation (copied to `results/eiea_runs/`).

The `.npy` files total about 4 GB and are not in the repository.

## Step 2. Choose τ and k on the development split

From `SparseEIEA/src`:

```bash
python compare_assign.py run --matrix ../../EIEA/dump/FB_YAGO_0.5_withname/final.npy --tag FB_YAGO_0.5_withname_dev --modes dense_sinkhorn sparse_sinkhorn --supports union --tau 0.002 0.005 0.01 0.02 --k_values 50 100 200 500 1000 --max_iters 5000 --device cuda:0
python compare_assign.py run --matrix ../../EIEA/dump/FB_YAGO_0.5_noname/final.npy --tag FB_YAGO_0.5_noname_dev --modes dense_sinkhorn sparse_sinkhorn --supports union --tau 0.002 0.005 0.01 0.02 --k_values 50 100 200 500 1000 --max_iters 5000 --device cuda:0
```

Rule: τ gives dense Sinkhorn its best Hits@1; k is the smallest union k whose Hits@1 does not differ from dense under McNemar's test (p > 0.05). Result (`results/analysis/dev_selection_2026-11-24.md`):

| Setting | τ | k | Dense Hits@1 | SparseEIEA Hits@1 |
|---|---|---|---|---|
| with names | 0.01 | 50 (p = 0.108) | 97.43 | 97.27 |
| without names | 0.02 (EIEA's value) | 50 (p = 0.672) | 81.73 | 81.80 |

These values were frozen before Steps 3 to 5. As a check, dense Sinkhorn at EIEA's own temperature (0.02) reproduces EIEA's own Hits@1 at the same epoch within 0.04 points (97.12 against 97.14; 81.73 against 81.77).

Matrices saved column-major by an earlier version of the patch are converted to row-major order once, in place and with identical values, before the first measured run.

## Step 3. All methods on the 12 EIEA matrices (Tables I and II, Fig. 2a, b)

From `SparseEIEA/src`:

```bash
..\scripts\windows\run_compare_all.bat        # Windows
bash ../scripts/linux/run_compare_all.sh      # Linux
```

For each matrix: greedy ranking, CSLS, Hungarian, dense Sinkhorn, partitioned Sinkhorn (batches of 1,000 and 5,000), and row top-k and SparseEIEA (union) at k = 50, 100, 200, 500 and 1000. 192 runs, 31 minutes, all `ok`. A matrix with a result file is skipped on restart. Row top-k runs that stop after 5,000 iterations with a column error above 10⁻³ are the expected failure of row-only candidates, not a crash.

## Step 3b. Matching test on the 12 matrices (Fig. 3)

```bash
..\scripts\windows\run_support_check.bat
```

Mode `support_check`: the candidate set and a maximum bipartite matching, no Sinkhorn. One line per set, for example `support_check  k=50 row  empty=  5 unmatched=  7 perfect=NO`. 120 runs, 5 minutes. Results: `compare_<split>_<setting>_support_*.json`.

## Step 3c. Hungarian with one float64 matrix (cost table)

```bash
..\scripts\windows\run_hungarian_rerun.bat
```

The Hungarian method builds one float64 N × N cost matrix (8N² bytes). The assignment is identical to Step 3 (checked by `analyze_compare.py`); only its time and memory change. Results: `compare_<split>_<setting>_hung_*.json`.

## Step 4. OpenEA 100K (Table II, cost table)

1. **Data.** OpenEA **v1.1**, not v2.0, unzipped so that `SparseEIEA/data/OpenEA_dataset_v1.1/EN_FR_100K_V1/721_5fold/1/test_links` exists. Download links are in the [OpenEA repository](https://github.com/nju-websoft/OpenEA) (figshare: version 2 of the "OpenEA dataset v1.1" article; version 3 is v2.0).
2. **Packages.** `pip install -r requirements-openea.txt` (pinned versions that work with PyTorch 2.4.1).
3. **Run** (from `SparseEIEA/src`):

   ```bash
   ..\scripts\windows\run_openea.bat
   ```

It downloads LaBSE once into `SparseEIEA/models/LaBSE` (`get_labse.py`; about 1.9 GB, from `hf-mirror.com` or `huggingface.co`, and checks that the folder is the complete sentence-transformers model), encodes the names of the 70,000 test pairs of each dataset (`embed_openea.py`; it prints three example pairs and the share of identical names: 58.0% for EN-FR, 61.6% for EN-DE), and runs greedy ranking, CSLS, partitioned Sinkhorn, row top-k and SparseEIEA at k = 50 and 200, with the frozen τ = 0.01. Dense Sinkhorn and Hungarian are recorded as `not run: needs about 73.0 GiB (GPU)` and `needs about 40.2 GiB (RAM)` without allocating the memory. About 18 minutes after the download.

## Step 4b. OpenEA: matching test and larger k (Fig. 2c)

```bash
..\scripts\windows\run_openea_extra.bat
```

The matching test at k = 50 to 1000, and SparseEIEA (union) at k = 500 and 1000, which need up to 3.4 GB of RAM and about 8.5 minutes per dataset at k = 1000. Results: `compare_<dataset>_support_*.json` and `compare_<dataset>_ksweep_*.json`.

## Step 5. Synthetic scaling (Table IV)

Run on Linux; see [LINUX.md](LINUX.md) for the environment. From the repository root:

```bash
bash scripts/linux/run_step5.sh
```

It records the hardware, runs the self-test, and then runs eight sizes from 10,000 to 1,000,000 entities (noise 2.25, τ = 0.005, SparseEIEA at k = 50 and 200) with greedy ranking, CSLS, partitioned Sinkhorn, SparseEIEA, dense Sinkhorn until its first out-of-memory error, and Hungarian up to 50,000 entities when the RAM allows. Expect about 3 hours on a 24 GB GPU.

Our run took about 3 hours on an RTX A5000 with two Xeon Gold 6230R (30 Nov 2026). Hits@1 does not depend on the machine: at 10,000 entities it is exactly dense 92.01, SparseEIEA 91.98 (k = 50) and 92.01 (k = 200), as in the earlier runs on the RTX 3060 (`results/v2_runs/`). Table IV comes from `make_table_scaling.py` (Step 6).

## Step 6. Analysis, tables and figures

From `SparseEIEA/src`, after any step:

```bash
python analyze_compare.py --compare_dir ../results/compare --out_json ../results/analysis/analysis.json --k_frozen 50
python make_table_mmea.py --reported ../results/published/reported_eiea_table1.json --dump_root ../../EIEA/dump --compare_dir ../results/compare --out ../results/paper/tab_compare_mmea.tex
python make_table_assign.py --compare_dir ../results/compare --out_dir ../results/paper
python make_figures_compare.py --analysis ../results/analysis/analysis.json --out_dir ../results/paper
python make_table_scaling.py --compare_dir ../results/compare --noise 2.25 --out_tex ../results/paper/tab_scaling.tex --out_json ../results/analysis/scaling.json
```

`analyze_compare.py` uses the newest result file of each tag, runs McNemar's exact test with Holm correction over the splits of each block, and computes paired bootstrap 95% intervals (2,000 resamples, seed 0). Without the EIEA dump, use `--dump_root ../results/eiea_runs`.

`collect_results.py` packs the result files (without `.npy`) into `../share.zip`, to move them between machines.

## Troubleshooting

| Message | Cause | Fix |
|---|---|---|
| `FileNotFoundError ... final.npy` | Step 1 has not produced the matrix | run Step 1; read `EIEA/dump/log_<split>.txt` |
| `[FAIL] ... missing` in `check_eiea_setup.py` | data or patched files not in `EIEA` | follow the fix printed under the list |
| `TypeError: expected TensorOptions(dtype=__int64 ...)` | 32-bit integers on Windows | fixed by the patch |
| a run prints `crashed` | any other error | read `results/compare/logs/<run>.log` |
| `CANNOT FIND ...test_links` | OpenEA unzipped elsewhere | edit `set OPENEA=...` at the top of `run_openea.bat` |
| `STOP: (almost) no identical names` | OpenEA v2.0 instead of v1.1 | download v1.1 |
| `PyTorch >= 2.6 is required` or `NameError: name 'nn' is not defined` | `transformers` too new for PyTorch 2.4.1 | `pip install -r requirements-openea.txt` |
| `DOWNLOAD FAILED from every endpoint` | Python cannot reach Hugging Face or its mirror | download the listed files in a browser into `models/LaBSE`, then run again |
| `CHECK FAILED: this folder is not the complete LaBSE model` | a file or subfolder is missing (often `modules.json`, `1_Pooling` or `2_Dense`) | add the missing files |
| `GLIBC_2.28' not found` (Linux) | Python from Anaconda's default channel on an old system | create the environment from conda-forge ([LINUX.md](LINUX.md)) |
