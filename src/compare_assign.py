#!/usr/bin/env python
"""
compare_assign.py -- assignment and decoding methods compared on the SAME score matrix
(SparseEIEA paper: Table II, comparison of assignment strategies, and Table III, scalability).

Every method receives identical scores S (gold pair i <-> i on the diagonal) and is measured with the
protocol of sparse_eiea_v2.py: one fresh process per run, peak GPU allocation plus growth of CPU memory,
and the same ranking rule (rank = number of candidates scoring strictly higher than the gold one).

Methods (--modes)
  greedy              rank every row by the raw score (the decoding of MCLEA, MEAformer, MSNEA, ...).
                      Streams S in row blocks: memory O(block x N).
  csls                CSLS (k = --csls_k, default 10): 2 S_ij - r_row(i) - r_col(j), r = mean of the top-k
                      scores of a row / column. Two streaming passes: memory O(block x N + k x N).
  hungarian           exact one-to-one assignment (scipy linear_sum_assignment on the dense matrix, CPU).
                      Gives Hits@1 only (no ranking); memory 8 N^2 bytes (float64 cost matrix, no extra copy).
  dense_sinkhorn      log-domain Sinkhorn on the full matrix (EIEA's assignment step); memory O(N^2).
  partition_sinkhorn  mini-batch assignment in the style of ClusterEA / LargeEA: source entities are cut
                      into batches of --part_sizes, every target joins the batch of its best-scoring source,
                      and Sinkhorn runs inside each batch. A gold pair split across batches is a miss.
                      Memory O(block x N + batch^2). This is our re-implementation of the assignment
                      strategy on the same scores, not the full ClusterEA or LargeEA systems.
  sparse_sinkhorn     SparseEIEA: Sinkhorn on row top-k (--supports row) or row top-k U column top-k
                      (--supports union) candidates, log-domain absorption.
  support_check       the matching test of SparseEIEA (no Sinkhorn): builds the candidate set for each k and
                      support and computes a maximum bipartite matching on it (Hopcroft-Karp, SciPy).
                      Records empty columns, columns left unmatched and whether the matching is perfect.

Score sources (choose one)
  --matrix PATH       one fused N x N .npy (e.g. final.npy written by the patched EIEA run_0.2.py)
  --ecs DATA_DIR DATASET RATIO   EIEA's released per-modality matrices, averaged as in sparse_eiea_v2.py
                      (optionally --modalities name Attr1)
  --emb_dir DIR       e1.npy and e2.npy (row i of e1 aligned with row i of e2); S = (1 + cos) / 2
  --synthetic N ...   planted alignment, as in sparse_eiea_v2.py

Examples
  python compare_assign.py selftest --device cuda:0
  python compare_assign.py run --matrix ../data/EIEA_fused/seed0.2/FB15K-DB15K/withname/final.npy \
      --tag FB15K-DB15K_0.2_withname --modes greedy csls hungarian dense_sinkhorn partition_sinkhorn \
      sparse_sinkhorn --supports row union --k_values 200 --tau 0.005 --max_iters 5000 \
      --part_sizes 1000 5000 --device cuda:0 --timeout_s 10800
  python compare_assign.py run --synthetic 10000 30000 100000 --modes greedy csls partition_sinkhorn \
      sparse_sinkhorn --supports union --k_values 200 --tau 0.005 --max_iters 5000 --device cuda:0
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sparse_eiea_v2 import (RESULT_MARKER, Backend, ECSSource, NpyRowReader, SyntheticSource,  # noqa: E402
                            cpu_peak_mb, dense_sinkhorn_scores, extract_support, git_commit, metrics,
                            ranks_dense, ranks_sparse, sparse_sinkhorn)

MODES = ["greedy", "csls", "hungarian", "dense_sinkhorn", "partition_sinkhorn", "sparse_sinkhorn", "support_check"]


# =====================================================================================
# Score sources added for the comparison (the others come from sparse_eiea_v2.py)
# =====================================================================================
class MatrixSource:
    """One fused N x N score matrix, gold on the diagonal, used as it is (no renormalisation)."""

    def __init__(self, path, block_mb):
        self.reader = NpyRowReader(path)
        n1, n2 = self.reader.shape
        if n1 != n2:
            raise ValueError(f"{path}: expected a square matrix with gold on the diagonal, got {self.reader.shape}")
        self.n1 = self.n2 = n1
        self.block_rows = max(1, int(block_mb * 2**20 // (4 * n2)))
        self.description = {"source": "matrix", "path": os.path.abspath(path)}

    def block(self, r0, r1, be):
        return be.to(self.reader.rows(r0, r1))


class EmbeddingSource:
    """S = (1 + cos) / 2 between e1.npy and e2.npy; row i of e1 is aligned with row i of e2."""

    def __init__(self, emb_dir, block_mb, be):
        e1 = np.load(os.path.join(emb_dir, "e1.npy")).astype(np.float32)
        e2 = np.load(os.path.join(emb_dir, "e2.npy")).astype(np.float32)
        if e1.shape != e2.shape:
            raise ValueError(f"e1 {e1.shape} and e2 {e2.shape} must have the same shape (gold i <-> i)")
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True) + 1e-12
        e2 /= np.linalg.norm(e2, axis=1, keepdims=True) + 1e-12
        self.e1, self.e2 = be.to(e1), be.to(e2)
        self.n1 = self.n2 = e1.shape[0]
        self.block_rows = max(1, int(block_mb * 2**20 // (4 * self.n2)))
        self.block_rows_t = max(1, int(block_mb * 2**20 // (4 * self.n1)))
        self.description = {"source": "embeddings", "emb_dir": os.path.abspath(emb_dir), "dim": int(e1.shape[1])}

    def block(self, r0, r1, be):
        return (self.e1[r0:r1] @ self.e2.T + 1.0) * 0.5

    def block_t(self, c0, c1, be):
        return (self.e2[c0:c1] @ self.e1.T + 1.0) * 0.5


def make_source(cfg, be):
    if cfg.get("matrix"):
        return MatrixSource(cfg["matrix"], cfg["block_mb"])
    if cfg.get("emb_dir"):
        return EmbeddingSource(cfg["emb_dir"], cfg["block_mb"], be)
    if cfg.get("synthetic"):
        return SyntheticSource(cfg["synthetic"], cfg["dim"], cfg["noise"], cfg["seed"], cfg["block_mb"], be)
    data_dir, dataset, ratio = cfg["ecs"]
    return ECSSource(data_dir, dataset, ratio, cfg["block_mb"], cfg.get("modalities"))


# =====================================================================================
# Small backend helpers (torch on GPU, NumPy on CPU)
# =====================================================================================
def _gold_ranks(blk, r0, be):
    """Rank of the gold column (r0 + row) in each row of a block = number of strictly higher scores."""
    m = blk.shape[0]
    if be.torch is not None:
        rows = be.torch.arange(m, device=be.device)
        gold = blk[rows, rows + r0]
        return be.np((blk > gold[:, None]).sum(1)).astype(np.int64)
    gold = blk[np.arange(m), np.arange(r0, r0 + m)]
    return (blk > gold[:, None]).sum(1).astype(np.int64)


def _col_max(blk, be):
    if be.torch is not None:
        v, i = blk.max(dim=0)
        return be.np(v), be.np(i).astype(np.int64)
    return blk.max(axis=0), blk.argmax(axis=0).astype(np.int64)


def _lse(x, axis, be):
    if be.torch is not None:
        return be.torch.logsumexp(x, dim=axis)
    from scipy.special import logsumexp
    return logsumexp(x, axis=axis)


def _amax_abs(x, be):
    return float(be.torch.max(be.torch.abs(x))) if be.torch is not None else float(np.max(np.abs(x)))


def _exp(x, be):
    return be.torch.exp(x) if be.torch is not None else np.exp(x)


def _zeros(n, be):
    return be.torch.zeros(n, device=be.device) if be.torch is not None else np.zeros(n, dtype=np.float32)


# =====================================================================================
# Methods
# =====================================================================================
def stream_ranks(src, be, transform=None):
    n = src.n1
    out = np.empty(n, dtype=np.int64)
    for r0 in range(0, n, src.block_rows):
        r1 = min(n, r0 + src.block_rows)
        blk = src.block(r0, r1, be)
        if transform is not None:
            blk = transform(blk, r0, r1)
        out[r0:r1] = _gold_ranks(blk, r0, be)
        del blk
    return out


def csls_means(src, k, be):
    """Mean of the k highest scores of every row and of every column, in one streaming pass."""
    n1, n2 = src.n1, src.n2
    r_row = np.empty(n1, dtype=np.float32)
    col_v = None
    for r0 in range(0, n1, src.block_rows):
        r1 = min(n1, r0 + src.block_rows)
        blk = src.block(r0, r1, be)
        v, _ = be.topk(blk, min(k, n2), axis=1)
        r_row[r0:r1] = be.np(v).mean(axis=1)
        cv, _ = be.topk(blk, min(k, r1 - r0), axis=0)
        if col_v is not None:
            cv = be.cat([col_v, cv], 0)
        if cv.shape[0] > k:
            cv, _ = be.topk(cv, k, axis=0)
        col_v = cv
        del blk, v
    return r_row, be.np(col_v).mean(axis=0).astype(np.float32)


def run_csls(src, k, be):
    r_row, r_col = csls_means(src, k, be)
    r_col_b = be.to(r_col)

    def transform(blk, r0, r1):
        return 2.0 * blk - be.to(np.ascontiguousarray(r_row[r0:r1, None])) - r_col_b[None, :]

    return stream_ranks(src, be, transform)


def run_hungarian(src, be):
    """Exact one-to-one assignment maximising the total score.
    Memory: one float64 N x N matrix (8 N^2 bytes, 18.6 GiB at N = 50,000). SciPy works in float64 and, with
    maximize=True, negates a copy; filling a float64 cost matrix with -S block by block avoids both copies
    (2.5 times less memory) and gives exactly the same assignment (the same float64 values reach the solver)."""
    from scipy.optimize import linear_sum_assignment
    n = src.n1
    C = np.empty((n, src.n2), dtype=np.float64)
    for r0 in range(0, n, src.block_rows):
        r1 = min(n, r0 + src.block_rows)
        C[r0:r1] = be.np(src.block(r0, r1, be))
        np.negative(C[r0:r1], out=C[r0:r1])
    _, col = linear_sum_assignment(C)
    del C
    return (col != np.arange(n)).astype(np.int64)        # 0 = correct match, 1 = wrong (Hits@1 only)


def rect_sinkhorn(S, tau, max_iters, tol, be):
    """Log-domain Sinkhorn on an m x c block: every row has mass 1, every column mass m / c."""
    m, c = S.shape
    logc = float(np.log(m / c))
    logK = S / tau
    f = _zeros(m, be)
    lse_col = _lse(logK + f[:, None], 0, be)
    it, err = 0, np.inf
    for it in range(1, max_iters + 1):
        g = logc - lse_col
        f = -_lse(logK + g[None, :], 1, be)
        lse_col = _lse(logK + f[:, None], 0, be)
        err = _amax_abs(_exp(g + lse_col - logc, be) - 1.0, be)
        if err < tol:
            break
    return logK + g[None, :], it, err


def run_partition(src, part, tau, max_iters, tol, be):
    n1, n2 = src.n1, src.n2
    # pass 1: every target joins the batch of its best-scoring source entity
    best_v = np.full(n2, -np.inf, dtype=np.float32)
    best_i = np.zeros(n2, dtype=np.int64)
    for r0 in range(0, n1, src.block_rows):
        r1 = min(n1, r0 + src.block_rows)
        v, i = _col_max(src.block(r0, r1, be), be)
        better = v > best_v
        best_v[better], best_i[better] = v[better], i[better] + r0
    col_batch = best_i // part
    ranks = np.full(n1, -1, dtype=np.int64)
    iters, errs, sizes = [], [], []
    for b, b0 in enumerate(range(0, n1, part)):
        b1 = min(n1, b0 + part)
        cols = np.flatnonzero(col_batch == b)
        sizes.append((b1 - b0, len(cols)))
        if len(cols) == 0:
            continue
        cols_b = be.to(cols)
        pieces = []
        for r0 in range(b0, b1, src.block_rows):
            r1 = min(b1, r0 + src.block_rows)
            blk = src.block(r0, r1, be)
            pieces.append(blk[:, cols_b] if be.torch is not None else blk[:, cols])
            del blk
        Sb = be.cat(pieces, 0)
        del pieces
        score, it, err = rect_sinkhorn(Sb, tau, max_iters, tol, be)
        iters.append(it)
        errs.append(err)
        rows = np.arange(b0, b1)
        loc = np.searchsorted(cols, rows)
        loc_c = np.minimum(loc, len(cols) - 1)
        inb = cols[loc_c] == rows                          # gold target is in this batch
        if inb.any():
            r_loc = np.flatnonzero(inb)
            if be.torch is not None:
                ri, ci = be.to(r_loc), be.to(loc_c[inb])
                sub = score[ri]
                gold = sub[be.torch.arange(len(r_loc), device=be.device), ci]
                ranks[b0 + r_loc] = be.np((sub > gold[:, None]).sum(1)).astype(np.int64)
            else:
                sub = score[r_loc]
                gold = sub[np.arange(len(r_loc)), loc_c[inb]]
                ranks[b0 + r_loc] = (sub > gold[:, None]).sum(1)
        del Sb, score
    in_batch = float(np.mean(ranks >= 0))
    info = {"part_size": part, "n_batches": len(sizes), "gold_in_batch": in_batch,
            "alignment_loss": 1.0 - in_batch, "max_batch_cols": int(max(c for _, c in sizes)),
            "iters_max": int(max(iters)) if iters else 0, "col_marginal_err_max": float(max(errs)) if errs else None}
    return ranks, info


class NotRun(Exception):
    """A method whose memory need clearly exceeds the machine: recorded with its estimate instead of attempted."""

    def __init__(self, where, need_bytes, have_bytes):
        self.info = {"needs_gib": round(need_bytes / 2**30, 1), "available_gib": round(have_bytes / 2**30, 1),
                     "memory_kind": where}
        have_text = "of free RAM" if where == "RAM" else "on the GPU"
        super().__init__(f"not run: needs about {self.info['needs_gib']} GiB ({where}), "
                         f"{self.info['available_gib']} GiB {have_text}")


def available_ram_bytes():
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except ImportError:
        pass
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


DENSE_BYTES_PER_ENTRY = 16.0    # measured peak of dense_sinkhorn on the GPU (15.3 to 16.8 bytes per entry in Step 3)


def memory_guard(mode, n1, n2, be):
    """Skip only what cannot fit: Hungarian above the free RAM (it would swap for hours), dense Sinkhorn above twice
    the GPU memory (Windows can lend the GPU some host memory, as at 30,000 entities; beyond that it would thrash).
    Anything below these limits is attempted, so a real out-of-memory error is still recorded as OOM."""
    if mode == "hungarian":
        need, have = 8.0 * n1 * n2 * 1.1, available_ram_bytes()
        if have is not None and need > have:
            raise NotRun("RAM", need, have)
    elif mode == "dense_sinkhorn":
        need = DENSE_BYTES_PER_ENTRY * n1 * n2
        if be.torch is not None:
            total = be.torch.cuda.get_device_properties(be.device).total_memory
            if need > 2 * total:
                raise NotRun("GPU", need, total)
        else:
            have = available_ram_bytes()
            if have is not None and need > have:
                raise NotRun("RAM", need, have)


def matching_test(S):
    """Matching test on the candidate pattern of S (CSR, n1 x n2): a maximum bipartite matching by
    Hopcroft-Karp. Sinkhorn on S converges (column marginal error -> 0) exactly when the matching is perfect.
    unmatched_cols counts every column a maximum matching leaves unmatched, empty columns included;
    unmatched_nonempty_cols counts the further ones (columns with candidates that still cannot be matched)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import maximum_bipartite_matching
    S = S.tocsr()
    n1, n2 = S.shape
    pattern = sp.csr_matrix((np.ones(S.nnz, dtype=np.int8), S.indices, S.indptr), shape=(n1, n2))
    t0 = time.perf_counter()
    match = maximum_bipartite_matching(pattern, perm_type="column")   # matched column of each row, or -1
    size = int((match >= 0).sum())
    empty = int((np.bincount(S.indices, minlength=n2) == 0).sum())
    return {"matching_size": size, "perfect_matching": bool(size == n1 == n2), "unmatched_cols": n2 - size,
            "unmatched_nonempty_cols": n2 - size - empty, "matching_s": time.perf_counter() - t0}


# =====================================================================================
# One configuration (inside a fresh process)
# =====================================================================================
def run_config(cfg, be):
    t = {}
    t0 = time.perf_counter()
    src = make_source(cfg, be)
    t["load_s"] = time.perf_counter() - t0
    res = {"n": src.n1, **src.description}
    mode = cfg["mode"]
    try:
        memory_guard(mode, src.n1, src.n2, be)
    except NotRun as e:
        e.info["n"] = src.n1
        raise
    t0 = time.perf_counter()
    if mode == "greedy":
        ranks = stream_ranks(src, be)
    elif mode == "csls":
        ranks = run_csls(src, cfg["csls_k"], be)
    elif mode == "hungarian":
        ranks = run_hungarian(src, be)
    elif mode == "dense_sinkhorn":
        S = be.cat([src.block(r0, min(src.n1, r0 + src.block_rows), be)
                    for r0 in range(0, src.n1, src.block_rows)], 0)
        S, info = dense_sinkhorn_scores(S, cfg["tau"], cfg["max_iters"], cfg["tol"], be)
        res.update(info)
        ranks = ranks_dense(S, be)
        del S
    elif mode == "partition_sinkhorn":
        ranks, info = run_partition(src, cfg["part_size"], cfg["tau"], cfg["max_iters"], cfg["tol"], be)
        res.update(info)
    elif mode == "sparse_sinkhorn":
        S, st = extract_support(src, cfg["k"], cfg["support"], be)
        res.update(st)
        P, info = sparse_sinkhorn(S, cfg["tau"], cfg["max_iters"], cfg["tol"])
        res.update(info)
        ranks = ranks_sparse(P)
        del S, P
    elif mode == "support_check":
        S, st = extract_support(src, cfg["k"], cfg["support"], be)
        res.update(st)
        res.update(matching_test(S))
        del S
        t["method_s"] = time.perf_counter() - t0
        res.update(t)
        return res, None
    else:
        raise ValueError(mode)
    t["method_s"] = time.perf_counter() - t0
    m = metrics(ranks)
    if mode == "hungarian":                                # an assignment gives no ranking
        m = {"hits@1": m["hits@1"], "hits@10": None, "mrr": None, "recall_support": None}
    res.update(m)
    res["mrr_is_lower_bound"] = mode in ("sparse_sinkhorn", "partition_sinkhorn")
    res.update(t)
    return res, ranks


def warm_up_libraries(be):
    """Load the GPU math libraries (cuBLAS, top-k and reduction kernels) before the memory baseline.

    On Linux, the first matrix product of a process maps these libraries into its resident memory,
    which adds about 1.7 GB to every run whatever the method (measured in Step 5 without this
    warm-up: greedy ranking at N = 10,000 grew by 1,659 MB). On Windows the peak working set
    grows far less. Used by Step 5 (--warmup_libs); off by default, so the runs of Tables I and II
    keep their original protocol. Returns the growth of the peak resident memory, in MB."""
    if be.torch is None:
        return 0.0
    torch = be.torch
    before = cpu_peak_mb()
    a = torch.randn(256, 256, device=be.device)
    b = a @ a.T
    torch.topk(b, 8, dim=1)
    b.max(dim=1)
    torch.cuda.synchronize(be.device)
    del a, b
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(be.device)
    return cpu_peak_mb() - before


def worker(cfg):
    be = Backend(cfg["device"])
    libs_mb = warm_up_libraries(be) if cfg.get("warmup_libs") else None
    cpu_base = cpu_peak_mb()
    t0 = time.perf_counter()
    out = dict(cfg)
    try:
        res, ranks = run_config(cfg, be)
        out.update(res)
        out["status"] = "ok"
        if cfg.get("ranks_path") and ranks is not None:
            os.makedirs(os.path.dirname(cfg["ranks_path"]), exist_ok=True)
            np.savetxt(cfg["ranks_path"], ranks, fmt="%d")
    except NotRun as e:
        out.update(e.info)
        out["status"] = str(e)
    except MemoryError:
        out["status"] = "OOM (CPU)"
    except RuntimeError as e:
        if "out of memory" not in str(e).lower():
            raise
        out["status"] = "OOM (GPU)"
    out["total_s"] = time.perf_counter() - t0
    out["cpu_baseline_mb"] = cpu_base
    if libs_mb is not None:
        out["cpu_libs_mb"] = libs_mb                      # resident memory of the libraries, not counted below
    out["cpu_peak_mb"] = cpu_peak_mb()
    out["cpu_delta_mb"] = out["cpu_peak_mb"] - cpu_base
    out["gpu_peak_mb"] = be.gpu_peak_mb()
    print(RESULT_MARKER + json.dumps(out), flush=True)


# =====================================================================================
# Driver
# =====================================================================================
def configs_for(args, base):
    out = []
    for mode in args.modes:
        if mode == "sparse_sinkhorn":
            cells = [{"k": k, "support": s, "tau": t, "max_iters": i}
                     for k in args.k_values for s in args.supports for t in args.tau for i in args.max_iters]
        elif mode == "support_check":
            cells = [{"k": k, "support": s} for k in args.k_values for s in args.supports]
        elif mode == "partition_sinkhorn":
            cells = [{"part_size": p, "tau": t, "max_iters": i}
                     for p in args.part_sizes for t in args.tau for i in args.max_iters]
        elif mode == "dense_sinkhorn":
            cells = [{"tau": t, "max_iters": i} for t in args.tau for i in args.max_iters]
        elif mode == "csls":
            cells = [{"csls_k": args.csls_k}]
        else:
            cells = [{}]
        out += [{**base, "mode": mode, **c} for c in cells]
    return out


def cfg_name(tag, c):
    parts = [tag, c["mode"]]
    for key, short in (("k", "k"), ("support", ""), ("part_size", "b"), ("csls_k", "csls"),
                       ("tau", "tau"), ("max_iters", "it")):
        if c.get(key) is not None:
            parts.append(f"{short}{c[key]}")
    return "_".join(str(p) for p in parts)


def fmt(r):
    g = lambda k, s: format(r[k], s) if isinstance(r.get(k), (int, float)) else "-"
    if r["mode"] == "support_check":
        extra = f"k={r.get('k')} {r.get('support')}"
        perfect = {True: "yes", False: "NO"}.get(r.get("perfect_matching"), "-")
        return (f"{r['mode']:<19} {extra:<22} empty={g('empty_cols', 'd'):>5} unmatched={g('unmatched_cols', 'd'):>5} "
                f"perfect={perfect:<4} {g('total_s', '.1f'):>8}  {r['status']}")
    extra = (f"b={r['part_size']} loss={g('alignment_loss', '.4f')}" if r.get("part_size")
             else f"k={r.get('k')} {r.get('support')}" if r["mode"] == "sparse_sinkhorn" else "")
    return (f"{r['mode']:<19} {extra:<22} {g('hits@1', '.4f'):>7} {g('hits@10', '.4f'):>7} {g('mrr', '.4f'):>7} "
            f"{g('cpu_delta_mb', '.0f'):>8} {g('gpu_peak_mb', '.0f'):>8} {g('total_s', '.1f'):>8}  {r['status']}")


def run_grid(args, base, tag, timeout):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.abspath(os.path.join(args.results_dir, "compare"))
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    print(f"\n=== {tag} ===")
    print(f"{'mode':<19} {'setting':<22} {'H@1':>7} {'H@10':>7} {'MRR':>7} {'CPU+MB':>8} {'GPU MB':>8} {'time s':>8}  status")
    results = []
    for cfg in configs_for(args, base):
        name = cfg_name(tag, cfg)
        cfg["ranks_path"] = os.path.join(out_dir, "ranks", f"{name}_{stamp}.txt")
        cfg_path = os.path.join(out_dir, "logs", f"{name}_{stamp}.cfg.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        try:
            proc = subprocess.run([sys.executable, os.path.abspath(__file__), "worker", "--config_file", cfg_path],
                                  capture_output=True, text=True, encoding="utf-8", errors="replace",
                                  env=dict(os.environ, PYTHONIOENCODING="utf-8"), timeout=timeout)
            stdout, stderr, rc = proc.stdout, proc.stderr, proc.returncode
        except subprocess.TimeoutExpired as e:
            stdout, stderr, rc = (e.stdout or ""), (e.stderr or ""), "timeout"
            if isinstance(stdout, bytes):
                stdout, stderr = stdout.decode(errors="replace"), (stderr or b"").decode(errors="replace")
        with open(os.path.join(out_dir, "logs", f"{name}_{stamp}.log"), "w", encoding="utf-8") as f:
            f.write(stdout + "\n--- stderr ---\n" + stderr)
        line = next((l for l in stdout.splitlines() if l.startswith(RESULT_MARKER)), None)
        if line:
            r = json.loads(line[len(RESULT_MARKER):])
        elif rc == "timeout":
            r = {**cfg, "status": f"timeout (>{timeout} s)"}
        else:
            r = {**cfg, "status": f"crashed (rc={rc}): " + (stderr.strip().splitlines() or [""])[-1][:200]}
        results.append(r)
        print(fmt(r), flush=True)
    meta = {"tag": tag, "timestamp": stamp, "git_commit": git_commit(), "argv": sys.argv,
            "python": sys.version.split()[0], "numpy": np.__version__}
    path = os.path.join(out_dir, f"compare_{tag}_{stamp}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "results": results}, f, indent=2)
    print(f"Saved: {path}")
    return results


def npy_header(path):
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        return read(f)                                      # (shape, fortran_order, dtype)


def ensure_row_major(path):
    """EIEA transposes its score matrix before Sinkhorn, so the saved file can be column-major (Fortran order).
    The streaming reader needs row-major order: rewrite the file once, in the parent process, so that the
    conversion is not part of any measured run. The values are unchanged."""
    shape, fortran, dtype = npy_header(path)
    if not fortran:
        return
    print(f"Converting {path} {shape} to row-major order (once; values unchanged) ...", flush=True)
    a = np.ascontiguousarray(np.load(path))
    tmp = path + ".tmp.npy"
    np.save(tmp, a)
    del a
    os.replace(tmp, path)


def check_inputs(args):
    """Stop before launching any run if an input file is missing; make fused matrices row-major."""
    paths = list(args.matrix or []) + ([os.path.join(args.emb_dir, f) for f in ("e1.npy", "e2.npy")]
                                       if args.emb_dir else [])
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise SystemExit("Input not found:\n  " + "\n  ".join(os.path.abspath(p) for p in missing) +
                         "\nFor EIEA matrices: check that Step 1 finished (EIEA\\dump\\<split>\\final.npy exists; "
                         "if not, read EIEA\\dump\\log_<split>.txt).")
    for p in args.matrix or []:
        ensure_row_major(p)


def run(args):
    check_inputs(args)
    base = {k: getattr(args, k) for k in ("device", "tol", "block_mb", "dim", "seed", "modalities", "warmup_libs")}
    base["csls_k"] = args.csls_k
    if args.synthetic:
        for nz in args.noise:
            for n in args.synthetic:
                run_grid(args, {**base, "synthetic": n, "noise": nz},
                         args.tag or f"synthetic_n{n}_d{args.dim}_noise{nz}", args.timeout_s)
    elif args.matrix:
        for path in args.matrix:
            tag = args.tag or os.path.splitext(os.path.basename(path))[0]
            run_grid(args, {**base, "matrix": path}, tag if len(args.matrix) == 1 else
                     f"{tag}_{os.path.basename(os.path.dirname(path))}", args.timeout_s)
    elif args.emb_dir:
        run_grid(args, {**base, "emb_dir": args.emb_dir}, args.tag or os.path.basename(os.path.normpath(args.emb_dir)),
                 args.timeout_s)
    elif args.ecs:
        data_dir, dataset, ratio = args.ecs
        run_grid(args, {**base, "ecs": [data_dir, dataset, ratio]}, args.tag or f"{dataset}_{ratio}_ecs",
                 args.timeout_s)
    else:
        raise SystemExit("give one score source: --matrix, --emb_dir, --ecs or --synthetic")


# =====================================================================================
# Self-test: checks each method against a dense NumPy reference, on CPU and on the chosen device
# =====================================================================================
def selftest(device, n=1200, seed=0):
    from scipy.special import logsumexp
    rng = np.random.default_rng(seed)
    e2 = rng.standard_normal((n, 32)).astype(np.float32)
    e2 /= np.linalg.norm(e2, axis=1, keepdims=True)
    e1 = e2 + 0.35 * rng.standard_normal((n, 32)).astype(np.float32)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    S = ((e1 @ e2.T + 1.0) * 0.5).astype(np.float32)

    def rank_of(score):
        gold = score[np.arange(n), np.arange(n)]
        return (score > gold[:, None]).sum(1)

    ref = {"greedy": rank_of(S)}
    top = lambda x, k, ax: -np.sort(-x, axis=ax).take(range(k), axis=ax)
    ref["csls"] = rank_of(2 * S - top(S, 10, 1).mean(1)[:, None] - top(S, 10, 0).mean(0)[None, :])
    logK = S.astype(np.float64) / 0.05
    f = np.zeros(n)
    for _ in range(300):
        g = -logsumexp(logK + f[:, None], axis=0)
        f = -logsumexp(logK + g[None, :], axis=1)
    ref["sinkhorn"] = rank_of(logK + g[None, :])
    from scipy.optimize import linear_sum_assignment
    ref["hungarian_col"] = linear_sum_assignment(S, maximize=True)[1]

    import tempfile
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "S.npy")
    np.save(path, S)
    ok = True
    for dev in (["cpu"] + ([device] if device != "cpu" else [])):
        be = Backend(dev)
        src = MatrixSource(path, block_mb=0.5)               # several blocks, to test the streaming code
        checks = {
            "greedy": np.array_equal(stream_ranks(src, be), ref["greedy"]),
            "csls": np.mean(run_csls(src, 10, be) == ref["csls"]) > 0.999,
            "partition (one batch = dense)": np.mean(
                run_partition(src, n, 0.05, 300, 1e-9, be)[0] == ref["sinkhorn"]) > 0.995,
            "partition (4 batches) loses only split pairs": True,
            "hungarian (same assignment as on the full matrix)": np.array_equal(
                run_hungarian(src, be), (ref["hungarian_col"] != np.arange(n)).astype(np.int64)),
        }
        r4, info = run_partition(src, n // 4, 0.05, 300, 1e-6, be)
        checks["partition (4 batches) loses only split pairs"] = (info["n_batches"] == 4
                                                                  and abs(np.mean(r4 < 0) - info["alignment_loss"]) < 1e-12)
        import scipy.sparse as sps                              # matching test on known patterns
        eye = sps.identity(5, format="csr", dtype=np.float32)
        two_rows = sps.csr_matrix(               # columns 0-2 reached only by rows 0-1 (Hall defect); column 5 empty
            (np.ones(13, np.float32), [0, 1, 2, 0, 1, 2, 3, 4, 3, 4, 3, 4, 3], [0, 3, 6, 8, 10, 12, 13]), shape=(6, 6))
        mt_eye, mt_two = matching_test(eye), matching_test(two_rows)
        checks["matching test (identity perfect; Hall defect found)"] = (
            mt_eye["perfect_matching"] and mt_eye["unmatched_cols"] == 0 and not mt_two["perfect_matching"]
            and mt_two["unmatched_cols"] == 2 and mt_two["unmatched_nonempty_cols"] == 1)
        Ssp, _ = extract_support(src, n, "union", be)        # full support: SparseEIEA = dense Sinkhorn
        P, _ = sparse_sinkhorn(Ssp, 0.05, 300, 1e-9)
        checks["sparse union, k = N (= dense)"] = np.mean(ranks_sparse(P) == ref["sinkhorn"]) > 0.995
        for name, passed in checks.items():
            print(f"  [{dev}] {name:<46} {'ok' if passed else 'FAILED'}")
            ok &= bool(passed)
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description="Assignment methods on the same scores")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--config_file", required=True)
    t = sub.add_parser("selftest")
    t.add_argument("--device", default="cpu")
    r = sub.add_parser("run")
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument("--matrix", nargs="+", help="one or more fused N x N .npy files (gold on the diagonal)")
    src.add_argument("--ecs", nargs=3, metavar=("DATA_DIR", "DATASET", "RATIO"))
    src.add_argument("--emb_dir")
    src.add_argument("--synthetic", type=int, nargs="+")
    r.add_argument("--tag", default=None)
    r.add_argument("--modalities", nargs="+", default=None)
    r.add_argument("--dim", type=int, default=128)
    r.add_argument("--noise", type=float, nargs="+", default=[2.5])
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    r.add_argument("--k_values", type=int, nargs="+", default=[200])
    r.add_argument("--supports", nargs="+", default=["union"], choices=["row", "union"])
    r.add_argument("--part_sizes", type=int, nargs="+", default=[1000, 5000])
    r.add_argument("--csls_k", type=int, default=10)
    r.add_argument("--tau", type=float, nargs="+", default=[0.005])
    r.add_argument("--max_iters", type=int, nargs="+", default=[5000])
    r.add_argument("--tol", type=float, default=1e-3)
    r.add_argument("--block_mb", type=float, default=64)
    r.add_argument("--device", default="cpu")
    r.add_argument("--timeout_s", type=float, default=None, help="stop a run after this many seconds")
    r.add_argument("--warmup_libs", action="store_true",
                   help="load the GPU libraries before the memory baseline (used by Step 5; see warm_up_libraries)")
    r.add_argument("--results_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
    args = ap.parse_args()
    if args.cmd == "worker":
        with open(args.config_file, encoding="utf-8") as f:
            worker(json.load(f))
    elif args.cmd == "selftest":
        sys.exit(0 if selftest(args.device) else 1)
    else:
        run(args)


if __name__ == "__main__":
    main()
