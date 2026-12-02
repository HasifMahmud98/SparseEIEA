# SparseEIEA: Sparse Sinkhorn Assignment for Multimodal Entity Alignment at Scale

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-EE4C2C.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code, logs and results for the paper *SparseEIEA: Sparse Sinkhorn Assignment for Multimodal Entity Alignment at Scale* (Hasif Mahmud Mahim and Tiexin Wang, Nanjing University of Aeronautics and Astronautics; manuscript, 2026).

Assignment-based entity alignment methods such as [EIEA](https://doi.org/10.1145/3711896.3736948) decode the alignment with the Sinkhorn algorithm over a dense N × N score matrix. Our dense implementation needs about 16 bytes per matrix entry: 1.7 GB for the 10,277 test entities of FB15K-DB15K, but about 73 GiB for the 70,000 test entities of an OpenEA 100K dataset. SparseEIEA keeps EIEA's scores and changes only the assignment step:

1. **Candidate-Set Construction (CSC).** Keep, for every source entity, its k best targets *and*, for every target entity, its k best sources (union of row and column top-k). The score matrix is read one block of rows at a time, so it is never held in memory.
2. **Matching test.** Compute a maximum bipartite matching on the candidate set (Hopcroft–Karp). By the Sinkhorn–Knopp theorem, Sinkhorn on the restricted kernel converges to a doubly stochastic limit only if the candidate set contains a perfect matching. Row-only candidates can fail this test, and a stopping rule based on the column error does not always notice.
3. **Sparse Sinkhorn in the log domain.** Sparse matrix–vector scaling with the absorption of Schmitzer (2019), stable at small temperatures.
4. **Recall-Bound Diagnostic (RBD).** Report the share of gold pairs inside the candidate set, an upper bound on Hits@1, with the column error, the iteration count and the result of the matching test.

<p align="center"><img src="docs/overview.png" width="100%" alt="Overview of SparseEIEA"/></p>

## Main results

All numbers below come from `results/analysis/analysis_2026-11-24.json` and the result files it reads. SparseEIEA uses k = 50, chosen on the development split (FB15K-YAGO15K 50%) and frozen before the other runs. Significance: McNemar's exact test with Holm correction.

| | FB15K-DB15K, FB15K-YAGO15K (EIEA's scores; 6 splits × 2 settings; N = 2,239–10,277) | OpenEA 100K EN-FR, EN-DE (LaBSE name scores; N = 70,000) |
|---|---|---|
| Hits@1, SparseEIEA minus dense Sinkhorn | −0.49 to +0.22 points; significant on 2 of 12 matrices (both 20% splits, with names); none at k = 1000 | dense Sinkhorn does not fit (≈ 73 GiB of GPU memory) |
| Hits@1, SparseEIEA minus greedy ranking / CSLS / partitioned Sinkhorn (batches of 1,000) | +1.56 to +7.76 / +0.97 to +3.84 / +1.36 to +7.23; significant on all 12 | +5.28, +5.11 / +3.72, +3.41 / +6.04, +5.41; all significant |
| Exact Hungarian assignment | never significantly better than SparseEIEA; worse on 3 of 12 | does not fit (≥ 36.5 GiB of RAM) |
| Cost of SparseEIEA | 4.7 to 20.4 times faster than dense Sinkhorn, 3.4 to 17.4 times less GPU memory | 27–30 s, GPU peak 548 MB |
| Row-only candidates (ablation) | 13 of 60 sets fail the matching test; 6 of these still met the stopping rule | fail at k = 50 (both) and k = 200 (EN-DE) |

On synthetic graphs with a planted alignment (RTX A5000, 24 GB; Table IV), dense Sinkhorn ran out of GPU memory at 50,000 entities and the Hungarian method needed 20.1 GB and 281 s there, against 1.2 GB and 9.4 s for SparseEIEA. SparseEIEA reached one million entities with 4.0 GB at k = 50 and 10.2 GB at k = 200, and was significantly more accurate than greedy ranking, CSLS, partitioned Sinkhorn and the Hungarian method at every size.

Table and figure sources for the paper are in `results/paper/`. The figure below shows the effect of k (`results/paper/fig_k.pdf`).

<p align="center"><img src="docs/effect_of_k.png" width="90%" alt="Effect of k"/></p>

## Repository layout

```text
SparseEIEA/
├── src/                     Python code (run every script from this folder)
│   ├── sparse_eiea_v2.py    SparseEIEA core: score sources, candidate sets, log-domain sparse Sinkhorn, memory measurement
│   ├── compare_assign.py    all assignment methods on the same scores, matching test, self-test (fresh process per run)
│   ├── analyze_compare.py   McNemar (Holm) tests and paired bootstrap intervals
│   ├── make_table_mmea.py   Table I (comparison with published multimodal EA methods)
│   ├── make_table_assign.py Table II and the cost table (assignment strategies)
│   ├── make_figures_compare.py  Fig. 2 (effect of k) and Fig. 3 (matching test)
│   ├── embed_openea.py      LaBSE name embeddings for OpenEA 100K
│   ├── get_labse.py         downloads and checks the LaBSE model
│   ├── collect_results.py   packs result files (no .npy) into a zip
│   ├── recover_vis.py       audit and recovery of EIEA's released visual matrices
│   ├── make_table_scaling.py    Table IV (synthetic scaling, Step 5) with its significance tests
│   ├── analyze_results.py   tables of the earlier runs (results/v2_runs)
│   └── sparse_eiea.py, util.py, dataset.py, ...   first version and helpers, kept for the earlier runs
├── eiea_patch/              changes to EIEA's code that save its fused score matrix (diff, setup check, run scripts)
├── scripts/
│   ├── windows/             Steps 3 to 4b as .bat files (run from src/)
│   └── linux/               the same comparison as .sh, and Step 5 (synthetic scaling)
├── results/                 every result behind the paper (see results/README.md)
├── docs/                    REPRODUCE.md (step by step), LINUX.md (lab PC setup), figures for this README
├── data/                    datasets (see data/README.md)
├── requirements.txt         core packages
└── requirements-openea.txt  extra packages for the OpenEA experiment
```

## Installation

Python 3.10 with the versions used for the paper:

```bash
conda create -n sparseeiea python=3.10 -y
conda activate sparseeiea
pip install -r requirements.txt
```

`requirements.txt` installs `torch==2.4.1`. For a specific CUDA build, install PyTorch first from its index, for example `pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118`. On older Linux systems (glibc below 2.28, such as Ubuntu 18.04), create the environment from conda-forge; see [docs/LINUX.md](docs/LINUX.md).

The OpenEA experiment also needs `pip install -r requirements-openea.txt` (sentence-transformers and transformers versions that work with PyTorch 2.4.1).

Check the installation (about one minute; must end with `SELFTEST PASSED`):

```bash
cd src
python compare_assign.py selftest --device cuda:0     # or --device cpu
```

## Quick start

All commands are run from `src/`. Results go to `results/compare/`: one `compare_<tag>_<time>.json` per call, with a log, a config and the per-entity ranks of every run.

**Your own score matrix.** A float32 N × N `.npy` file in which source entity i is aligned with target entity i (gold pairs on the diagonal):

```bash
python compare_assign.py run --matrix scores.npy --tag mydata \
    --modes sparse_sinkhorn dense_sinkhorn greedy --supports union --k_values 50 --tau 0.01 --device cuda:0
```

**Embeddings.** A folder with `e1.npy` and `e2.npy`, row i of each aligned; the score is (1 + cos) / 2:

```bash
python compare_assign.py run --emb_dir ../data/my_emb --modes sparse_sinkhorn --supports union --k_values 50 --tau 0.01 --device cuda:0
```

**Synthetic graphs** with a planted alignment (no input file; the setting of Table IV):

```bash
python compare_assign.py run --synthetic 10000 100000 --noise 2.25 --tau 0.005 \
    --modes sparse_sinkhorn --supports union --k_values 50 200 --device cuda:0
```

**Matching test only** (no Sinkhorn): `--modes support_check --supports row union`.

Other modes: `csls`, `hungarian`, `partition_sinkhorn` (with `--part_sizes`). Before running a method that would not fit, the script estimates its memory and records `not run: needs about ... GiB` instead of allocating it.

## Reproducing the paper

The full procedure, with expected outputs and run times, is in [docs/REPRODUCE.md](docs/REPRODUCE.md). In short:

| Paper | Step | What runs | Results |
|---|---|---|---|
| — | 1 | EIEA, patched to save its fused scores, on 6 splits × {with names, without names} (`eiea_patch/`) | `results/eiea_runs/` |
| τ and k | 2 | dense Sinkhorn and SparseEIEA on the development split | `results/compare/compare_FB_YAGO_0.5_*_dev_*.json` |
| Table I, Table II, Fig. 2(a, b) | 3 | all methods on the 12 EIEA matrices (`scripts/windows/run_compare_all.bat`) | `results/compare/compare_FB_*.json` |
| Fig. 3 | 3b | matching test on the 12 matrices (`run_support_check.bat`) | `compare_*_support_*.json` |
| Cost table | 3c | Hungarian rerun with the memory-saving code (`run_hungarian_rerun.bat`) | `compare_*_hung_*.json` |
| Table II (OpenEA), cost table, Fig. 2(c) | 4, 4b | OpenEA 100K (`run_openea.bat`, `run_openea_extra.bat`) | `compare_EN_*.json`, `results/openea/` |
| Table IV | 5 | synthetic scaling on the Linux workstation (`scripts/linux/run_step5.sh`) | `compare_synthetic_*_noise2.25_*.json`, `results/analysis/scaling_2026-12-02.json` |

### Regenerating the tables and figures from the released results (no GPU)

```bash
cd src
python analyze_compare.py --compare_dir ../results/compare --out_json ../results/analysis/analysis.json --k_frozen 50
python make_table_mmea.py --reported ../results/published/reported_eiea_table1.json \
    --dump_root ../results/eiea_runs --compare_dir ../results/compare --out ../results/paper/tab_compare_mmea.tex
python make_table_assign.py --compare_dir ../results/compare --out_dir ../results/paper
python make_figures_compare.py --analysis ../results/analysis/analysis.json --out_dir ../results/paper
python make_table_scaling.py --compare_dir ../results/compare --noise 2.25 \
    --out_tex ../results/paper/tab_scaling.tex --out_json ../results/analysis/scaling.json
```

From a clean copy of this repository, these commands reproduce `analysis_2026-11-24.json`, Tables I, II and IV and the cost table byte for byte.

## Data

- **MMKG** (FB15K-DB15K, FB15K-YAGO15K) with EIEA's released correlation matrices (`name.npy`, `Attr1.npy`, `Vis.npy` per split). See [data/README.md](data/README.md) for the download and folder layout.
- **OpenEA 100K, release v1.1** (EN_FR_100K_V1, EN_DE_100K_V1, fold 1). Release v2.0 encodes the DBpedia URIs and carries no names; `embed_openea.py` stops if it is given v2.0.
- **Synthetic graphs** are generated from a fixed seed; nothing to download.

**Visual matrices.** The released visual score matrices do not cover every split, and two files are corrupted; one of them repeats a block and is recovered exactly by `src/recover_vis.py`. The experiments of the paper therefore leave out the visual modality (`EIEA_EXCLUDE=V`). In EIEA's own ablation, removing it changes Hits@1 by at most 0.01 points.

## Measurement protocol

- Every method runs in a fresh process. Memory is the GPU peak (`torch.cuda.max_memory_allocated`) plus the growth of the process's CPU memory (peak resident set on Linux, peak working set on Windows).
- All methods share the kernel exp(S/τ), the stopping rule (column error below 10⁻³ or 5,000 iterations) and the ranking code.
- A gold entity outside the candidate set counts as a miss, so Hits@1 and Hits@10 are exact for k ≥ 10 and MRR is a lower bound.
- Tables I and II and the cost table were measured on one Windows PC (RTX 3060 with 12 GB, 32 GB of RAM). Table IV was measured on a Linux workstation with no other GPU jobs (RTX A5000 with 24 GB, two Xeon Gold 6230R, 125 GB of RAM; `results/compare/logs/hardware_*_20261130_155634.txt`).
- On Linux, the GPU libraries add about 1.6 GB of resident memory to every process, whatever the method. Step 5 therefore loads them before the memory baseline (`--warmup_libs`) and records their size as `cpu_libs_mb`.

## Citation

```bibtex
@misc{mahim2026sparseeiea,
  title  = {{SparseEIEA}: Sparse Sinkhorn Assignment for Multimodal Entity Alignment at Scale},
  author = {Hasif Mahmud Mahim and Tiexin Wang},
  year   = {2026},
  note   = {Manuscript}
}
```

An earlier version, *SparseEIEA: A Memory-Efficient Approach for Multi-Modal Entity Alignment via Top-k Sparsification*, was prepared for the 14th International Academic Conference for Graduates, NUAA; its code is `src/sparse_eiea.py` and its results are in `results/v2_runs/`.

## Acknowledgments

SparseEIEA builds on EIEA. We thank its authors for releasing their code and score matrices:

> L. Wang, C. Zhou, and B. Qin, "Explicit-Implicit Entity Alignment Method in Multi-modal Knowledge Graphs," in *Proc. 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '25)*, 2025, pp. 2996–3007.

## Contact

- Hasif Mahmud Mahim — [hasifmahmud98@gmail.com](mailto:hasifmahmud98@gmail.com)
- Tiexin Wang — [tiexin.wang@nuaa.edu.cn](mailto:tiexin.wang@nuaa.edu.cn)

## License

MIT; see [LICENSE](LICENSE). EIEA's code is not included; `eiea_patch/` holds only a diff against it.
