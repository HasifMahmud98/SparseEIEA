#!/usr/bin/env python
"""
check_eiea_setup.py -- run from EIEA\\src before run_eiea_all.bat. Checks everything the 12 EIEA runs need
and prints what to fix. Exit code 0 = ready.

    cd EIEA\\src
    python check_eiea_setup.py
"""

import importlib
import os
import sys

import numpy as np

DATASETS = {"FB_DB": "FB15K-DB15K", "FB_YAGO": "FB15K-YAGO15K"}
RATIOS = ["0.2", "0.5", "0.8"]
problems = []


def report(ok, what, fix=None):
    print(f"  [{'ok' if ok else 'FAIL'}] {what}")
    if not ok:
        problems.append((what, fix))


def npy_shape(path):
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        return read(f)[0]


def count_lines(path):
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


print("1. Patched EIEA files")
src = open("run_0.2.py", encoding="utf-8").read() if os.path.exists("run_0.2.py") else ""
report("EIEA_DUMP_DIR" in src and "new_pair_2, new_pair_3, new_pair_4 = set()" in src, "run_0.2.py in this folder is the patched version (v3)",
       "copy eiea_patch\\run_0.2.py from the kit into EIEA\\src (run this script from EIEA\\src)")
def read(fn):
    return open(fn, encoding="utf-8").read() if os.path.exists(fn) else ""


patched = {
    "util.py": "pymetis = None" in read("util.py"),
    "model.py": "SparseEIEA comparison patch" in read("model.py"),
    "gcn_layer.py": "SparseEIEA comparison patch" in read("gcn_layer.py"),
}
for fn, ok in patched.items():
    report(ok, f"{fn} in this folder is the patched version (runs without the optional packages)",
           f"copy eiea_patch\\{fn} from the kit into EIEA\\src")
pymetis_optional = patched["util.py"]
optional_ok = {"pymetis": patched["util.py"], "tabulate": patched["model.py"],
               "torch_geometric": patched["model.py"], "torch_scatter": patched["gcn_layer.py"] and patched["model.py"]}

print("2. Python packages")
pyg_index = "https://data.pyg.org/whl/torch-<your torch version>+<cuXXX>.html"
try:
    import torch as _t
    _base, _, _cuda = _t.__version__.partition("+")
    _maj, _min = _base.split(".")[:2]
    pyg_index = f"https://data.pyg.org/whl/torch-{_maj}.{_min}.0+{_cuda or 'cpu'}.html"
except Exception:                                            # noqa: BLE001
    pass
fixes = {"torch": "install PyTorch with CUDA for your GPU",
         "torch_scatter": f"pip install torch_scatter -f {pyg_index}",
         "torch_geometric": "pip install torch_geometric",
         "tabulate": "pip install tabulate",
         "pymetis": "conda install -c conda-forge pymetis   (pip often fails on Windows)",
         "networkx": "pip install networkx", "pandas": "pip install pandas", "tqdm": "pip install tqdm",
         "scipy": "pip install scipy"}
for mod, fix in fixes.items():
    try:
        m = importlib.import_module(mod)
        report(True, f"{mod} {getattr(m, '__version__', '')}")
    except Exception as e:                                   # noqa: BLE001 - show any import failure
        if optional_ok.get(mod):
            print(f"  [ok] {mod} not installed - not needed (the patched files fall back to plain PyTorch or skip it)")
            continue
        report(False, f"{mod}: {type(e).__name__}: {e}", fix)
try:
    import torch
    cuda = torch.cuda.is_available()
    report(cuda, "CUDA available" + (f" ({torch.cuda.get_device_name(0)}, "
                                     f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB)" if cuda else ""),
           "EIEA uses cuda:0; install a CUDA build of PyTorch")
except Exception:                                            # noqa: BLE001
    pass

print("3. Data (paths as EIEA's code expects them, relative to EIEA\\src)")
for short, ds in DATASETS.items():
    for r in RATIOS:
        mdir = os.path.join("..", "data", "MMEA-data", f"seed{r}", ds)
        edir = os.path.join("..", "data", "ECS_results", f"seed{r}", ds)
        need = ["triples_1_", "triples_2_", "sup_ent_ids", "dev_ent_ids"]
        missing = [f for f in need if not os.path.exists(os.path.join(mdir, f))]
        report(not missing, f"{mdir}" + (f" missing {missing}" if missing else ""),
               "copy EIEA's MMEA-data (Google Drive) into EIEA\\data\\MMEA-data, keeping the seed0.2/... layout")
        if missing:
            continue
        n_test = count_lines(os.path.join(mdir, "dev_ent_ids"))
        if os.path.isdir(edir):
            extra = sorted(f for f in os.listdir(edir) if f.endswith(".npy") and f not in ("name.npy", "Attr1.npy", "Vis.npy"))
            if extra:
                print(f"  [info] {edir}: {extra} will be ignored (the patched loader reads only name.npy, Attr1.npy, Vis.npy)")
        for fn in ("name.npy", "Attr1.npy"):
            p = os.path.join(edir, fn)
            if not os.path.exists(p):
                report(False, f"{p} missing", "copy name.npy and Attr1.npy from SparseEIEA\\data\\ECS_results (see docs/REPRODUCE.md in the SparseEIEA repository, Step 1)")
                continue
            shape = npy_shape(p)
            report(shape == (n_test, n_test), f"{p} shape {shape}, test pairs {n_test}",
                   "this matrix does not match the split; regenerate or re-download it")

print("4. Output folder")
try:
    os.makedirs(os.path.join("..", "dump"), exist_ok=True)
    report(True, os.path.abspath(os.path.join("..", "dump")))
except OSError as e:
    report(False, f"cannot create ..\\dump: {e}", "run from EIEA\\src in a folder you can write to")

print()
if problems:
    print(f"{len(problems)} problem(s). Fix these, then run this check again:")
    for what, fix in problems:
        print(f"  - {what}\n      -> {fix}")
    sys.exit(1)
print("All checks passed: run run_eiea_all.bat")
