#!/usr/bin/env python
"""
SparseEIEA v2 -- sparse end to end, with one measurement protocol for every method.

What changed relative to src/sparse_eiea.py (each item answers a review finding):
  1. The sparse path never builds an N x N matrix: P stays in CSR through evaluation.
  2. Correlation matrices are read in row blocks with plain file reads, so they are
     never fully resident (and page-cache pages are not counted as process RSS).
  3. Candidate support is row top-k, or row top-k UNION column top-k (no empty columns).
  4. Sparse Sinkhorn uses fast sparse mat-vecs with log-domain absorption (stable for small
     tau), and stops on the marginal error, which is logged.
  5. Dense and sparse share the same kernel exp(S/tau), the same direction (KG1 -> KG2)
     and the same ranking rule, so sparsity is the only difference between them.
  6. Every configuration runs in a fresh subprocess; peak CPU RSS and peak GPU memory are
     measured, never estimated.
  7. A shape mismatch between a correlation matrix and the test set is an error
     (the old code silently cropped or zero-padded).
  8. Gold-in-support recall (the accuracy ceiling) and per-entity ranks are saved,
     for the recall table and for significance tests.
  9. A synthetic planted-alignment source measures scaling without any N x N input.

Gold convention (unchanged from the original code): entity i of KG1 aligns with entity i of KG2,
i.e. row i / column i of each correlation matrix follow the order of dev_ent_ids.

Ranking rule: rank = number of candidates scoring strictly higher than the gold one (ties are
resolved optimistically, identically for every method). In sparse modes a gold entity outside
the support counts as a miss, so Hits@1 and Hits@10 are exact (for k >= 10) and MRR is a lower bound.

Usage
-----
Real data, full grid in one command (works in cmd, PowerShell and bash):
  python sparse_eiea_v2.py run --data_dir ../data --dataset FB15K-DB15K FB15K-YAGO15K --ratio 0.2 0.5 0.8 --k_values 50 100 200 500 1000 --supports row union --device cuda:0

Synthetic scaling (no N x N matrix exists anywhere in the sparse path):
  python sparse_eiea_v2.py run --synthetic 100000 --dim 128 --noise 2.5 --modes sparse_sinkhorn dense_sinkhorn --k_values 50 --supports union --device cuda:0
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import scipy.sparse as sp

RESULT_MARKER = "RESULT_JSON "


# =====================================================================================
# Memory measurement
# =====================================================================================
def cpu_peak_mb():
    """Peak resident memory of this process so far, in MB.
    Linux/macOS: ru_maxrss.  Windows: peak working set (psutil), the Windows equivalent."""
    if sys.platform == "win32":
        try:
            import psutil
        except ImportError:
            raise SystemExit("On Windows this script needs psutil:  pip install psutil")
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 1024.0


# =====================================================================================
# Compute backend: numpy on CPU, torch on GPU (only used for block scoring, top-k, dense)
# =====================================================================================
class Backend:
    def __init__(self, device):
        self.torch = None
        self.device = device
        if device.startswith("cuda"):
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but not available")
            self.torch = torch
            torch.zeros(1, device=device)          # create the CUDA context before the baseline
            torch.cuda.reset_peak_memory_stats(device)

    def to(self, a):
        return a if self.torch is None else self.torch.from_numpy(np.ascontiguousarray(a)).to(self.device)

    def np(self, a):
        return a if self.torch is None else a.detach().cpu().numpy()

    def topk(self, x, k, axis):
        """Unsorted top-k along an axis -> (values, indices)."""
        if self.torch is not None:
            v, i = self.torch.topk(x, k, dim=axis, sorted=False)
            return v, i
        m = x.shape[axis]
        if k >= m:
            idx = np.broadcast_to(np.arange(m).reshape((-1, 1) if axis == 0 else (1, -1)), x.shape).copy()
        else:  # partition so the k largest sit at the end (no negated copy of the block)
            idx = np.take(np.argpartition(x, m - k, axis=axis), np.arange(m - k, m), axis=axis)
        return np.take_along_axis(x, idx, axis=axis), idx

    def cat(self, xs, axis):
        return self.torch.cat(xs, dim=axis) if self.torch is not None else np.concatenate(xs, axis=axis)

    def gather(self, x, idx, axis):
        return self.torch.gather(x, axis, idx) if self.torch is not None else np.take_along_axis(x, idx, axis=axis)

    def gpu_peak_mb(self):
        return 0.0 if self.torch is None else self.torch.cuda.max_memory_allocated(self.device) / 2**20


# =====================================================================================
# Score sources: anything that can return a block of rows of S (values in [0, 1])
# =====================================================================================
class NpyRowReader:
    """Reads row ranges of a C-ordered 2-D .npy file without loading or memory-mapping it."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            version = np.lib.format.read_magic(f)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
            else:
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
            self.offset = f.tell()
        if fortran or len(shape) != 2:
            raise ValueError(f"{path}: expected a C-ordered 2-D array, got shape={shape}, fortran={fortran}")
        self.shape, self.dtype = shape, np.dtype(dtype)
        self.row_bytes = shape[1] * self.dtype.itemsize

    def rows(self, r0, r1):
        with open(self.path, "rb") as f:
            f.seek(self.offset + r0 * self.row_bytes)
            a = np.frombuffer(f.read((r1 - r0) * self.row_bytes), dtype=self.dtype)
        return a.reshape(r1 - r0, self.shape[1]).astype(np.float32, copy=False)


def count_pairs(path):
    n = 0
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2 and all(p.lstrip("-").isdigit() for p in parts):
                n += 1
    return n


class ECSSource:
    """Averages the pre-computed EIEA correlation matrices (name, attribute, visual, ...)."""

    def __init__(self, data_dir, dataset, ratio, block_mb, modalities=None):
        dev_file = os.path.join(data_dir, "MMEA-data", f"seed{ratio}", dataset, "dev_ent_ids")
        ecs_dir = os.path.join(data_dir, "ECS_results", f"seed{ratio}", dataset)
        n_test = count_pairs(dev_file)
        present = sorted(f for f in os.listdir(ecs_dir) if f.endswith(".npy"))
        if modalities:
            wanted = [m if m.endswith(".npy") else m + ".npy" for m in modalities]
            missing = [w for w in wanted if w not in present]
            if missing:
                raise FileNotFoundError(f"{ecs_dir} is missing {missing}; present: {present}")
            self.files = sorted(wanted)
        else:
            self.files = present
        if not self.files:
            raise FileNotFoundError(f"no .npy files in {ecs_dir}")
        self.readers, self.norm = [], []
        for fn in self.files:
            r = NpyRowReader(os.path.join(ecs_dir, fn))
            if r.shape != (n_test, n_test):
                raise ValueError(f"{fn} has shape {r.shape} but the test set has {n_test} pairs. "
                                 "Refusing to crop or pad: regenerate this matrix for this split.")
            self.readers.append(r)
        self.n1 = self.n2 = n_test
        self.block_rows = max(1, int(block_mb * 2**20 // (4 * self.n2)))
        # Same normalisation as the original code, computed in one blockwise pass:
        # name.npy -> global min-max; others -> divide by max if max > 1.5.
        for fn, r in zip(self.files, self.readers):
            lo, hi = np.inf, -np.inf
            for r0 in range(0, self.n1, self.block_rows):
                b = r.rows(r0, min(self.n1, r0 + self.block_rows))
                lo, hi = min(lo, float(b.min())), max(hi, float(b.max()))
            if fn == "name.npy":
                self.norm.append((lo, 1.0 / (hi - lo + 1e-8)))
            elif hi > 1.5:
                self.norm.append((0.0, 1.0 / hi))
            else:
                self.norm.append((0.0, 1.0))
        self.description = {"source": "ecs", "dataset": dataset, "ratio": ratio,
                            "modalities": self.files, "normalisation": self.norm}

    def block(self, r0, r1, be):
        acc = None
        for r, (shift, scale) in zip(self.readers, self.norm):
            b = (r.rows(r0, r1) - shift) * scale
            acc = b if acc is None else acc + b
        return be.to(acc / len(self.readers))


class SyntheticSource:
    """Planted alignment: E1 = normalise(E2 + noise); S = (1 + cos) / 2. No N x N input exists."""

    def __init__(self, n, dim, noise, seed, block_mb, be):
        rng = np.random.default_rng(seed)
        e2 = rng.standard_normal((n, dim), dtype=np.float32)
        e2 /= np.linalg.norm(e2, axis=1, keepdims=True)
        e1 = e2 + (noise / np.sqrt(dim)) * rng.standard_normal((n, dim), dtype=np.float32)
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        self.e1, self.e2 = be.to(e1), be.to(e2)
        self.n1 = self.n2 = n
        self.block_rows = max(1, int(block_mb * 2**20 // (4 * self.n2)))
        self.block_rows_t = max(1, int(block_mb * 2**20 // (4 * self.n1)))
        self.description = {"source": "synthetic", "n": n, "dim": dim, "noise": noise, "seed": seed}

    def block(self, r0, r1, be):
        return (self.e1[r0:r1] @ self.e2.T + 1.0) * 0.5

    def block_t(self, c0, c1, be):
        """Rows c0:c1 of S transposed (KG2 entities against all KG1 entities)."""
        return (self.e2[c0:c1] @ self.e1.T + 1.0) * 0.5


# =====================================================================================
# Candidate support
# =====================================================================================
def _topk_csr(idx, val, n_rows, n_cols):
    """CSR with exactly k sorted entries per row; data = value + 1 in float64 (never zero, exact)."""
    kk = idx.shape[1]
    return sp.csr_matrix((val.astype(np.float64).ravel() + 1.0, idx.ravel(),
                          np.arange(0, n_rows * kk + 1, kk, dtype=np.int64)), shape=(n_rows, n_cols))


def _sorted_rows(j, v):
    order = np.argsort(j, axis=1, kind="stable")
    return np.take_along_axis(j, order, 1), np.take_along_axis(v, order, 1)


def extract_support(src, k, support, be):
    """Returns (S_support as CSR float32, stats). Memory: O(block * N + N * k), int32 indices."""
    n1, n2 = src.n1, src.n2
    k_row, k_col = min(k, n2), min(k, n1)
    R_idx = np.empty((n1, k_row), dtype=np.int32)
    R_val = np.empty((n1, k_row), dtype=np.float32)
    two_pass = support == "union" and hasattr(src, "block_t")
    col_v = col_i = None
    gold_in_row_topk = 0
    for r0 in range(0, n1, src.block_rows):
        r1 = min(n1, r0 + src.block_rows)
        blk = src.block(r0, r1, be)
        v, j = be.topk(blk, k_row, axis=1)
        j_np, v_np = be.np(j).astype(np.int32), be.np(v).astype(np.float32)
        gold_in_row_topk += int(np.any(j_np == np.arange(r0, r1)[:, None], axis=1).sum())
        R_idx[r0:r1], R_val[r0:r1] = _sorted_rows(j_np, v_np)
        if support == "union" and not two_pass:          # running column top-k (matrix-file sources)
            cv, ci = be.topk(blk, min(k_col, r1 - r0), axis=0)
            ci = ci + r0
            if col_v is not None:
                cv, ci = be.cat([col_v, cv], 0), be.cat([col_i, ci], 0)
            if cv.shape[0] > k_col:
                cv, sel = be.topk(cv, k_col, axis=0)
                ci = be.gather(ci, sel, 0)
            col_v, col_i = cv, ci
        del blk, v, j
    S = _topk_csr(R_idx, R_val, n1, n2)
    del R_idx, R_val
    if support == "union":
        if two_pass:                                      # column top-k = row top-k of S transposed
            C_idx = np.empty((n2, k_col), dtype=np.int32)
            C_val = np.empty((n2, k_col), dtype=np.float32)
            for c0 in range(0, n2, src.block_rows_t):
                c1 = min(n2, c0 + src.block_rows_t)
                blk = src.block_t(c0, c1, be)
                v, i = be.topk(blk, k_col, axis=1)
                C_idx[c0:c1], C_val[c0:c1] = _sorted_rows(be.np(i).astype(np.int32), be.np(v).astype(np.float32))
                del blk, v, i
        else:
            C_idx, C_val = _sorted_rows(np.ascontiguousarray(be.np(col_i).T).astype(np.int32),
                                        np.ascontiguousarray(be.np(col_v).T).astype(np.float32))
            del col_v, col_i
        C = _topk_csr(C_idx, C_val, n2, n1).T.tocsr()
        del C_idx, C_val
        S = S.maximum(C)                                   # union of supports; equal values on overlaps
        del C
    S.sort_indices()
    S = sp.csr_matrix(((S.data - 1.0).astype(np.float32), S.indices, S.indptr), shape=(n1, n2))
    stats = {
        "nnz": int(S.nnz),
        "density_pct": 100.0 * S.nnz / (n1 * n2),
        "recall_row_topk": gold_in_row_topk / n1,
        "empty_rows": int((np.diff(S.indptr) == 0).sum()),
        "empty_cols": int((np.bincount(S.indices, minlength=n2) == 0).sum()),
    }
    return S, stats


def assemble_dense(src, be):
    blocks = [src.block(r0, min(src.n1, r0 + src.block_rows), be) for r0 in range(0, src.n1, src.block_rows)]
    return be.cat(blocks, 0)


# =====================================================================================
# Sinkhorn: identical kernel K = exp(S / tau) and identical stopping rule in both variants
# =====================================================================================
def sparse_sinkhorn(S, tau, max_iters, tol, absorb_at=1e50):
    """Sinkhorn on the candidate support only, log-stabilised by absorption.

    Iterations are plain sparse mat-vecs (fast); whenever a scaling vector leaves
    [1/absorb_at, absorb_at] it is folded into log-potentials f, g and the kernel is rebuilt
    in place. The transpose is a CSC view of the same arrays, so no second copy is stored.
    Mathematically identical to log-domain Sinkhorn; returns a CSR matrix of log P on the support."""
    S = S.tocsr()
    n1, n2 = S.shape
    indptr, cols = S.indptr, S.indices
    counts = np.diff(indptr)
    rows = np.repeat(np.arange(n1, dtype=np.int32), counts)
    logK = S.data.astype(np.float64) / tau
    row_ok, col_ok = counts > 0, np.bincount(cols, minlength=n2) > 0
    f, g = np.zeros(n1), np.zeros(n2)
    if row_ok.any():   # one global shift: keeps the kernel in range and the iterates identical
        f[row_ok] = -logK.max()   # to log-domain Sinkhorn started from f = 0 (as the dense code is)
    K = sp.csr_matrix((np.empty_like(logK), cols, indptr), shape=(n1, n2))

    def rebuild():                                         # K.data = exp(logK + f[rows] + g[cols])
        np.add(logK, f[rows], out=K.data)
        K.data += g[cols]
        np.exp(K.data, out=K.data)

    rebuild()
    Kt = K.T                                               # CSC view sharing K.data
    u, v = np.where(row_ok, 1.0, 0.0), np.zeros(n2)
    ktu, it, err, absorptions = Kt @ u, 0, np.inf, 0
    lo = 1.0 / absorb_at
    for it in range(1, max_iters + 1):
        v = np.divide(1.0, ktu, out=np.zeros(n2), where=col_ok & (ktu > 0))
        kv = K @ v
        u = np.divide(1.0, kv, out=np.zeros(n1), where=row_ok & (kv > 0))
        ktu = Kt @ u
        err = float(np.max(np.abs(v[col_ok] * ktu[col_ok] - 1.0))) if col_ok.any() else 0.0
        if err < tol:
            break
        uo, vo = u[row_ok], v[col_ok]
        if uo.max() > absorb_at or uo.min() < lo or vo.max() > absorb_at or vo.min() < lo:
            f[row_ok] += np.log(uo)
            g[col_ok] += np.log(vo)
            rebuild()
            u = np.where(row_ok, 1.0, 0.0)
            ktu = Kt @ u
            absorptions += 1
    safe_log = lambda x: np.log(np.where(x > 0, x, 1.0))
    np.add(logK, (f + safe_log(u))[rows], out=K.data)    # reuse the kernel buffer for log P
    K.data += (g + safe_log(v))[cols]
    del logK, rows, Kt
    return K, {"iters": it, "col_marginal_err": err, "absorptions": absorptions}


def dense_sinkhorn_scores(S, tau, max_iters, tol, be):
    """Log-domain dense Sinkhorn. Returns logK + g (row-wise ranking of P is identical)."""
    if be.torch is not None:
        lse = lambda x, ax: be.torch.logsumexp(x, dim=ax)
        exp, amax = be.torch.exp, lambda x: float(be.torch.max(be.torch.abs(x)))
        logK = S / tau
        f = be.torch.zeros(S.shape[0], device=be.device)
    else:
        from scipy.special import logsumexp
        lse = lambda x, ax: logsumexp(x, axis=ax)
        exp, amax = np.exp, lambda x: float(np.max(np.abs(x)))
        logK = S / np.float32(tau)
        f = np.zeros(S.shape[0], dtype=np.float32)
    lse_col, it, err = lse(logK + f[:, None], 0), 0, np.inf
    for it in range(1, max_iters + 1):
        g = -lse_col
        f = -lse(logK + g[None, :], 1)
        lse_col = lse(logK + f[:, None], 0)
        err = amax(exp(g + lse_col) - 1.0)
        if err < tol:
            break
    return logK + g[None, :], {"iters": it, "col_marginal_err": err}


# =====================================================================================
# Evaluation (one rule for every method)
# =====================================================================================
def ranks_dense(score, be, batch=1024):
    n = score.shape[0]
    out = np.empty(n, dtype=np.int64)
    for r0 in range(0, n, batch):
        r1 = min(n, r0 + batch)
        blk = score[r0:r1]
        idx = np.arange(r0, r1)
        if be.torch is not None:
            ti = be.torch.from_numpy(idx).to(be.device)
            gold = blk[be.torch.arange(r1 - r0, device=be.device), ti]
            out[r0:r1] = be.np((blk > gold[:, None]).sum(1))
        else:
            gold = blk[np.arange(r1 - r0), idx]
            out[r0:r1] = (blk > gold[:, None]).sum(1)
    return out


def ranks_sparse(P):
    """-1 marks a gold entity outside the candidate support."""
    n = P.shape[0]
    row_ids = np.repeat(np.arange(n, dtype=np.int32), np.diff(P.indptr))
    is_gold = P.indices == row_ids
    present = np.zeros(n, dtype=bool)
    present[row_ids[is_gold]] = True
    gold_val = np.zeros(n, dtype=P.dtype)
    gold_val[row_ids[is_gold]] = P.data[is_gold]
    higher = np.bincount(row_ids[P.data > gold_val[row_ids]], minlength=n)
    return np.where(present, higher, -1)


def metrics(ranks):
    hit = ranks >= 0
    return {"hits@1": float(np.mean(hit & (ranks < 1))),
            "hits@10": float(np.mean(hit & (ranks < 10))),
            "mrr": float(np.mean(np.divide(1.0, ranks + 1.0, out=np.zeros(len(ranks)), where=hit))),
            "recall_support": float(np.mean(hit))}


# =====================================================================================
# One configuration (runs inside a fresh subprocess)
# =====================================================================================
def run_config(cfg, be):
    t = {}
    t0 = time.perf_counter()
    if cfg.get("synthetic"):
        src = SyntheticSource(cfg["synthetic"], cfg["dim"], cfg["noise"], cfg["seed"], cfg["block_mb"], be)
    else:
        src = ECSSource(cfg["data_dir"], cfg["dataset"], cfg["ratio"], cfg["block_mb"], cfg.get("modalities"))
    t["load_s"] = time.perf_counter() - t0
    res = {"n": src.n1, **src.description}
    mode = cfg["mode"]

    t0 = time.perf_counter()
    if mode.startswith("dense"):
        S = assemble_dense(src, be)
        res.update({"nnz": src.n1 * src.n2, "density_pct": 100.0})
    else:
        S, st = extract_support(src, cfg["k"], cfg["support"], be)
        res.update(st)
    t["scores_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    if mode == "dense_sinkhorn":
        S, info = dense_sinkhorn_scores(S, cfg["tau"], cfg["max_iters"], cfg["tol"], be)
        res.update(info)
    elif mode == "sparse_sinkhorn":
        S, info = sparse_sinkhorn(S, cfg["tau"], cfg["max_iters"], cfg["tol"])
        res.update(info)
    t["assign_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    ranks = ranks_dense(S, be) if mode.startswith("dense") else ranks_sparse(S)
    t["eval_s"] = time.perf_counter() - t0
    res.update(metrics(ranks))
    res["mrr_is_lower_bound"] = mode.startswith("sparse")
    res.update(t)
    return res, ranks


def worker(cfg):
    be = Backend(cfg["device"])
    cpu_base = cpu_peak_mb()
    t0 = time.perf_counter()
    out = dict(cfg)
    try:
        res, ranks = run_config(cfg, be)
        out.update(res)
        out["status"] = "ok"
        if cfg.get("ranks_path"):
            os.makedirs(os.path.dirname(cfg["ranks_path"]), exist_ok=True)
            np.savetxt(cfg["ranks_path"], ranks, fmt="%d")
    except MemoryError:
        out["status"] = "OOM (CPU)"
    except RuntimeError as e:
        if "out of memory" not in str(e).lower():
            raise
        out["status"] = "OOM (GPU)"
    out["total_s"] = time.perf_counter() - t0
    out["cpu_baseline_mb"] = cpu_base
    out["cpu_peak_mb"] = cpu_peak_mb()
    out["cpu_delta_mb"] = out["cpu_peak_mb"] - cpu_base
    out["gpu_peak_mb"] = be.gpu_peak_mb()
    print(RESULT_MARKER + json.dumps(out), flush=True)


# =====================================================================================
# Driver
# =====================================================================================
def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or None
    except OSError:
        return None


def fmt_row(r):
    def f(key, spec):
        v = r.get(key)
        return format(v, spec) if isinstance(v, (int, float)) and v is not None else "-"
    return (f"{r['mode']:<16} {str(r.get('k') or '-'):>5} {str(r.get('support') or '-'):>6} "
            f"{str(r.get('tau') or '-'):>5} {str(r.get('max_iters') or '-'):>5} "
            f"{f('hits@1', '.4f'):>7} {f('hits@10', '.4f'):>7} {f('mrr', '.4f'):>7} "
            f"{f('recall_support', '.4f'):>7} {f('density_pct', '.2f'):>7} {f('empty_cols', 'd'):>6} "
            f"{f('iters', 'd'):>5} {f('col_marginal_err', '.1e'):>8} {f('cpu_delta_mb', '.1f'):>9} "
            f"{f('gpu_peak_mb', '.1f'):>9} {f('total_s', '.1f'):>8}  {r['status']}")


HEADER = (f"{'mode':<16} {'k':>5} {'supp':>6} {'tau':>5} {'maxIt':>5} {'H@1':>7} {'H@10':>7} {'MRR':>7} {'recall':>7} "
          f"{'dens%':>7} {'emptyC':>6} {'iters':>5} {'colErr':>8} {'CPU+ MB':>9} {'GPU MB':>9} {'time s':>8}  status")


def run(args):
    if args.synthetic:
        sizes, noises = args.synthetic, args.noise
        for nz in noises:
            for n in sizes:
                args.synthetic, args.noise = n, nz
                run_one(args, None, None)
        args.synthetic, args.noise = sizes, noises
        return
    for dataset in args.dataset:
        for ratio in args.ratio:
            run_one(args, dataset, ratio)


def run_one(args, dataset, ratio):
    tag = (f"synthetic_n{args.synthetic}_d{args.dim}_noise{args.noise}" if args.synthetic
           else f"{dataset}_{ratio}" + ("_" + "+".join(args.modalities) if args.modalities else ""))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.abspath(args.results_dir)
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    base = {k: getattr(args, k) for k in ("data_dir", "synthetic", "dim", "noise",
                                          "seed", "device", "tol", "block_mb", "modalities")}
    base.update({"dataset": dataset, "ratio": ratio})
    configs = []
    sweeps = [(t, i) for t in args.tau for i in args.max_iters]
    for mode in args.modes:
        if mode.startswith("dense") and args.synthetic and args.max_dense_n and args.synthetic > args.max_dense_n:
            continue
        cells = [(None, None)] if mode.startswith("dense") else [(k, s) for k in args.k_values for s in args.supports]
        hp = sweeps if mode.endswith("sinkhorn") else [(None, None)]   # argmax modes ignore tau/iters
        for k, supp in cells:
            for tau, iters in hp:
                configs.append({**base, "mode": mode, "k": k, "support": supp, "tau": tau, "max_iters": iters})

    results = []
    print(f"\n=== {tag} ===")
    print(HEADER)
    for cfg in configs:
        name = (f"{tag}_{cfg['mode']}" + (f"_k{cfg['k']}_{cfg['support']}" if cfg["k"] else "")
                + (f"_tau{cfg['tau']}_it{cfg['max_iters']}" if cfg["tau"] is not None else ""))
        cfg["ranks_path"] = os.path.join(out_dir, "ranks", f"{name}_{stamp}.txt")
        cfg_path = os.path.join(out_dir, "logs", f"{name}_{stamp}.cfg.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        proc = subprocess.run([sys.executable, os.path.abspath(__file__), "worker", "--config_file", cfg_path],
                              capture_output=True, text=True, encoding="utf-8", errors="replace",
                              env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        with open(os.path.join(out_dir, "logs", f"{name}_{stamp}.log"), "w", encoding="utf-8") as f:
            f.write(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
        line = next((l for l in proc.stdout.splitlines() if l.startswith(RESULT_MARKER)), None)
        r = json.loads(line[len(RESULT_MARKER):]) if line else {**cfg, "status": f"crashed (rc={proc.returncode})"}
        results.append(r)
        print(fmt_row(r), flush=True)

    meta = {"tag": tag, "timestamp": stamp, "git_commit": git_commit(), "argv": sys.argv,
            "python": sys.version.split()[0], "numpy": np.__version__}
    with open(os.path.join(out_dir, f"v2_{tag}_{stamp}.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "results": results}, f, indent=2)
    with open(os.path.join(out_dir, f"v2_{tag}_{stamp}.txt"), "w", encoding="utf-8") as f:
        f.write(json.dumps(meta) + "\n\n" + HEADER + "\n" + "\n".join(fmt_row(r) for r in results) + "\n")
    print(f"\nSaved: {os.path.join(out_dir, f'v2_{tag}_{stamp}.json')}")


def main():
    ap = argparse.ArgumentParser(description="SparseEIEA v2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--config_file", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data_dir", default="../data")
    r.add_argument("--dataset", nargs="+", default=None, help="one or more dataset names")
    r.add_argument("--ratio", nargs="+", default=["0.5"], help="one or more training ratios ('seed' folder names)")
    r.add_argument("--modalities", nargs="+", default=None,
                   help="which ECS files to average, e.g. name Attr1 Vis (default: every .npy in the folder)")
    r.add_argument("--synthetic", type=int, nargs="+", default=None, help="one or more N for the planted-alignment source")
    r.add_argument("--dim", type=int, default=128)
    r.add_argument("--noise", type=float, nargs="+", default=[2.5], help="one or more planted-alignment noise levels")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--modes", nargs="+", default=["dense_argmax", "dense_sinkhorn", "sparse_argmax", "sparse_sinkhorn"],
                   choices=["dense_argmax", "dense_sinkhorn", "sparse_argmax", "sparse_sinkhorn"])
    r.add_argument("--k_values", type=int, nargs="+", default=[50, 100, 200, 500, 1000])
    r.add_argument("--supports", nargs="+", default=["union"], choices=["row", "union"])
    r.add_argument("--device", default="cpu", help="cpu or cuda:0")
    r.add_argument("--tau", type=float, nargs="+", default=[0.02], help="one or more Sinkhorn temperatures")
    r.add_argument("--max_iters", type=int, nargs="+", default=[100], help="one or more iteration caps")
    r.add_argument("--tol", type=float, default=1e-3, help="stop when max column-marginal error < tol")
    r.add_argument("--block_mb", type=float, default=64, help="size of one score block during top-k")
    r.add_argument("--max_dense_n", type=int, default=None, help="skip dense modes above this synthetic N")
    r.add_argument("--results_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
    args = ap.parse_args()
    if args.cmd == "worker":
        with open(args.config_file, encoding="utf-8") as f:
            worker(json.load(f))
    else:
        if not args.synthetic and not args.dataset:
            ap.error("give --dataset (real data) or --synthetic N")
        run(args)


if __name__ == "__main__":
    main()
