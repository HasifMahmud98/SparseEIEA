# Changes to EIEA

SparseEIEA runs on EIEA's own fused score matrix. These files make EIEA ([code](https://github.com/Bubble-bubble77/EIEA)) save that matrix; EIEA's code itself is not included here.

| File | Purpose |
|---|---|
| `eiea_sparseeiea.patch` | all changes to EIEA's `src/run_0.2.py`, `src/util.py`, `src/model.py` and `src/gcn_layer.py`, as one diff |
| `check_eiea_setup.py` | checks packages, CUDA, data and the patched files before the runs |
| `quick_test_eiea.bat` | 10 epochs on FB15K-YAGO15K 80% (about 8 to 34 minutes) |
| `run_eiea_all.bat`, `run_eiea_all.sh` | the 12 runs (6 splits × with and without names) |

Apply from `EIEA/src` (Linux, or Git Bash on Windows):

```bash
patch -p0 < ../../SparseEIEA/eiea_patch/eiea_sparseeiea.patch
```

The patched EIEA files keep EIEA's Windows (CRLF) line endings.

## What the patch changes

`run_0.2.py` gains three environment variables; without them it behaves like the original:

- `EIEA_EXCLUDE`: modalities to leave out, for example `V` (visual) or `V,N` (visual and name).
- `EIEA_DUMP_DIR`: saves the fused matrix that EIEA passes to Sinkhorn as `final.npy` (last evaluation) and `best.npy` (evaluation with the highest test Hits@1), in row-major order, with EIEA's own metrics of every evaluation in `eval_log.json`.
- `EIEA_EPOCHS`: shortens a run for a quick test (default 70).

It also reads only `name.npy`, `Attr1.npy` and `Vis.npy` from a score folder, so other `.npy` files there are not added to the scores.

Fixes needed on Windows and with fewer modalities:

- indices are converted to 64-bit integers (Windows NumPy uses 32-bit ones, which `torch.LongTensor` refuses in PyTorch 2);
- the pseudo-label sets of the second to fourth side modality start empty, so a run with fewer than three side modalities no longer stops with a `NameError` at epoch 9;
- an empty set of new pseudo-pairs no longer crashes.

`util.py`, `model.py` and `gcn_layer.py` run without `pymetis`, `tabulate`, `torch_geometric` and `torch_scatter`: the first three are imported but not used on this path, and the one `torch_scatter` function used (`scatter_sum` in the GNN layer) is replaced by the same sum in plain PyTorch (`index_add_`). If a package is installed, the original is used.
