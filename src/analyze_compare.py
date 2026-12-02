"""Significance tests and summary tables for the comparison runs (Tables I, II and the ablation).

Reads the newest compare_<split>_<setting>_<stamp>.json per split and the per-entity rank files
(rank 0 = correct at Hits@1; -1 = gold outside the candidate set or batch; Hungarian: 0 = correct, 1 = wrong).

For each split and setting it reports every method, and compares SparseEIEA (union) with dense Sinkhorn and
with row top-k at each k: McNemar's exact test on per-entity Hits@1, Holm correction over the six splits of
each setting, and a paired bootstrap 95% interval of the Hits@1 difference (2,000 resamples, fixed seed).

Usage:
  python analyze_compare.py --compare_dir ../results/compare --out_json ../results/analysis.json --k_frozen 50
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import binomtest

SPLITS = [("FB_DB", r) for r in ("0.2", "0.5", "0.8")] + [("FB_YAGO", r) for r in ("0.2", "0.5", "0.8")]
LARGE_TAGS = ("EN_FR_100K_V1", "EN_DE_100K_V1")        # Step 4: OpenEA 100K (v1.1), LaBSE name embeddings;
                                                        # optional <tag>_ksweep and <tag>_support files (Step 4b)
SETTINGS = ("withname", "noname")
K_VALUES = (50, 100, 200, 500, 1000)
N_BOOT = 2000
SEED = 0


def latest(compare_dir, tag):
    files = sorted(glob.glob(os.path.join(compare_dir, f"compare_{tag}_[0-9]*.json")))
    return files[-1] if files else None


def load_hits(compare_dir, r):
    path = os.path.join(compare_dir, "ranks", r["ranks_path"].replace("\\", "/").split("/")[-1])
    ranks = np.loadtxt(path, dtype=np.int64)
    hits = ranks == 0
    assert abs(hits.mean() - r["hits@1"]) < 1e-9, path
    return hits


def mcnemar(a, b):
    """Exact McNemar test on paired binary outcomes; returns (only_a, only_b, p)."""
    only_a = int((a & ~b).sum())
    only_b = int((~a & b).sum())
    n = only_a + only_b
    return only_a, only_b, (binomtest(only_a, n, 0.5).pvalue if n else 1.0)


def bootstrap_ci(a, b, rng):
    """Paired bootstrap 95% interval of mean(b) - mean(a), in Hits@1 points."""
    diff = b.astype(np.float64) - a.astype(np.float64)
    n = len(diff)
    means = np.empty(N_BOOT)
    for i in range(N_BOOT):
        means[i] = diff[rng.integers(0, n, n)].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return 100 * diff.mean(), 100 * lo, 100 * hi


def holm(pvalues):
    """Holm-adjusted p-values, in the input order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adj[idx] = running
    return adj.tolist()


def pick(results, mode, **kw):
    out = [r for r in results if r["mode"] == mode and r.get("status") == "ok"
           and all(r.get(k) == v for k, v in kw.items())]
    assert len(out) <= 1, (mode, kw)
    return out[0] if out else None


def summarise(r):
    if r is None:
        return None
    keep = ("hits@1", "hits@10", "mrr", "mrr_is_lower_bound", "method_s", "cpu_delta_mb", "cpu_peak_mb", "gpu_peak_mb",
            "iters", "col_marginal_err", "empty_rows", "empty_cols", "recall_support", "density_pct", "nnz",
            "alignment_loss", "gold_in_batch", "iters_max", "col_marginal_err_max", "n")
    return {k: r[k] for k in keep if k in r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare_dir", default="../results/compare")
    ap.add_argument("--out_json", default="../results/analysis.json")
    ap.add_argument("--k_frozen", type=int, default=50, help="k chosen on the development split")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    out = {"n_boot": N_BOOT, "seed": SEED, "splits": {}}

    for setting in SETTINGS:
        for ds, ratio in SPLITS:
            tag = f"{ds}_{ratio}_{setting}"
            path = latest(args.compare_dir, tag)
            if path is None:
                print("missing", tag)
                continue
            res = json.load(open(path))["results"]
            dense = pick(res, "dense_sinkhorn")
            entry = {"file": os.path.basename(path), "tau": dense["tau"], "n": dense["n"], "methods": {}}
            for name, r in (("greedy", pick(res, "greedy")), ("csls", pick(res, "csls")),
                            ("hungarian", pick(res, "hungarian")), ("dense_sinkhorn", dense),
                            ("partition_b1000", pick(res, "partition_sinkhorn", part_size=1000)),
                            ("partition_b5000", pick(res, "partition_sinkhorn", part_size=5000))):
                entry["methods"][name] = summarise(r)
            h_dense = load_hits(args.compare_dir, dense)
            for name in ("greedy", "csls", "hungarian", "partition_b1000", "partition_b5000"):
                r = {"greedy": pick(res, "greedy"), "csls": pick(res, "csls"), "hungarian": pick(res, "hungarian"),
                     "partition_b1000": pick(res, "partition_sinkhorn", part_size=1000),
                     "partition_b5000": pick(res, "partition_sinkhorn", part_size=5000)}[name]
                if r is not None:
                    h = load_hits(args.compare_dir, r)
                    a, b, p = mcnemar(h_dense, h)
                    entry["methods"][name]["vs_dense"] = {"delta": 100 * (h.mean() - h_dense.mean()),
                                                          "dense_only": a, "other_only": b, "p": p}
            u_frozen = pick(res, "sparse_sinkhorn", k=args.k_frozen, support="union")
            if u_frozen is not None:                      # SparseEIEA at the frozen k against every other method
                h_sp = load_hits(args.compare_dir, u_frozen)
                for name in ("greedy", "csls", "hungarian", "partition_b1000", "partition_b5000"):
                    r = {"greedy": pick(res, "greedy"), "csls": pick(res, "csls"), "hungarian": pick(res, "hungarian"),
                         "partition_b1000": pick(res, "partition_sinkhorn", part_size=1000),
                         "partition_b5000": pick(res, "partition_sinkhorn", part_size=5000)}[name]
                    if r is not None:
                        h = load_hits(args.compare_dir, r)
                        a, b, p = mcnemar(h, h_sp)
                        entry["methods"][name]["vs_sparse"] = {"k": args.k_frozen,
                                                               "delta_sparse_minus_method": 100 * (h_sp.mean() - h.mean()),
                                                               "method_only": a, "sparse_only": b, "p": p}
            hung_path = latest(args.compare_dir, f"{tag}_hung")  # Step 3c: Hungarian rerun with the 8 N^2 code
            if hung_path:
                rr = pick(json.load(open(hung_path))["results"], "hungarian")
                if rr is not None:
                    old = pick(res, "hungarian")
                    same = bool(np.array_equal(load_hits(args.compare_dir, rr), load_hits(args.compare_dir, old)))
                    entry["methods"]["hungarian"]["rerun"] = {**summarise(rr), "file": os.path.basename(hung_path),
                                                              "same_hits_as_step3": same}
            entry["k"] = {}
            for k in K_VALUES:
                u = pick(res, "sparse_sinkhorn", k=k, support="union")
                w = pick(res, "sparse_sinkhorn", k=k, support="row")
                h_u, h_w = load_hits(args.compare_dir, u), load_hits(args.compare_dir, w)
                a, b, p = mcnemar(h_dense, h_u)
                d, lo, hi = bootstrap_ci(h_dense, h_u, rng)
                a2, b2, p2 = mcnemar(h_w, h_u)
                d2, lo2, hi2 = bootstrap_ci(h_w, h_u, rng)
                entry["k"][k] = {"union": summarise(u), "row": summarise(w),
                                 "union_vs_dense": {"delta": d, "lo": lo, "hi": hi, "dense_only": a,
                                                    "union_only": b, "p": p},
                                 "union_vs_row": {"delta": d2, "lo": lo2, "hi": hi2, "row_only": a2,
                                                  "union_only": b2, "p": p2}}
            out["splits"][tag] = entry

    # matching test (support_check runs, tag <split>_<setting>_support), if present
    for tag, entry in out["splits"].items():
        path = latest(args.compare_dir, f"{tag}_support")
        if path is None:
            continue
        entry["support_file"] = os.path.basename(path)
        for r in json.load(open(path))["results"]:
            if r.get("status") != "ok" or r["mode"] != "support_check" or r["k"] not in entry["k"]:
                continue
            side = entry["k"][r["k"]][r["support"]]
            for key in ("perfect_matching", "unmatched_cols", "unmatched_nonempty_cols", "matching_size"):
                side[key] = r[key]

    # Holm over the six splits of each setting, separately for each comparison and each k
    for setting in SETTINGS:
        tags = [f"{ds}_{r}_{setting}" for ds, r in SPLITS if f"{ds}_{r}_{setting}" in out["splits"]]
        for k in K_VALUES:
            for cmp in ("union_vs_dense", "union_vs_row"):
                adj = holm([out["splits"][t]["k"][k][cmp]["p"] for t in tags])
                for t, a in zip(tags, adj):
                    out["splits"][t]["k"][k][cmp]["p_holm"] = a
        for name in ("greedy", "csls", "hungarian", "partition_b1000", "partition_b5000"):
            for cmp in ("vs_dense", "vs_sparse"):
                ts = [t for t in tags if (out["splits"][t]["methods"].get(name) or {}).get(cmp)]
                adj = holm([out["splits"][t]["methods"][name][cmp]["p"] for t in ts])
                for t, a in zip(ts, adj):
                    out["splits"][t]["methods"][name][cmp]["p_holm"] = a

    # Step 4: SparseEIEA (union, frozen k) against every other method that ran, on each large dataset;
    # Holm over the datasets, separately for each compared method
    out["large"] = {}
    for tag in LARGE_TAGS:
        path = latest(args.compare_dir, tag)
        if path is None:
            continue
        res = json.load(open(path))["results"]
        extra = latest(args.compare_dir, f"{tag}_ksweep")        # Step 4b: SparseEIEA at larger k
        if extra:
            res = res + [r for r in json.load(open(extra))["results"] if r["mode"] == "sparse_sinkhorn"]
        ref = pick(res, "sparse_sinkhorn", k=args.k_frozen, support="union")
        if ref is None:
            continue
        h_ref = load_hits(args.compare_dir, ref)
        entry = {"file": os.path.basename(path), "n": ref["n"], "reference": f"sparse_sinkhorn k={args.k_frozen} union",
                 "methods": {}}
        for r in res:
            name = r["mode"] + (f"_k{r['k']}_{r['support']}" if r["mode"] == "sparse_sinkhorn" else "") + \
                (f"_b{r['part_size']}" if r["mode"] == "partition_sinkhorn" else "")
            m = summarise(r) if r.get("status") == "ok" else {}
            m["status"] = r.get("status")
            for key in ("needs_gib", "available_gib", "memory_kind"):
                if key in r:
                    m[key] = r[key]
            if r.get("status") == "ok" and r is not ref:
                h = load_hits(args.compare_dir, r)
                a, b, p = mcnemar(h, h_ref)
                d, lo, hi = bootstrap_ci(h, h_ref, rng)
                m["vs_reference"] = {"delta_ref_minus_method": d, "lo": lo, "hi": hi, "method_only": a,
                                     "ref_only": b, "p": p}
            entry["methods"][name] = m
        sup = latest(args.compare_dir, f"{tag}_support")         # Step 4b: matching test
        if sup:
            entry["support_file"] = os.path.basename(sup)
            for r in json.load(open(sup))["results"]:
                if r.get("status") != "ok" or r["mode"] != "support_check":
                    continue
                m = entry["methods"].setdefault(f"sparse_sinkhorn_k{r['k']}_{r['support']}", {"status": "matching test only"})
                for key in ("perfect_matching", "unmatched_cols", "unmatched_nonempty_cols", "empty_cols", "nnz"):
                    m.setdefault(key, r.get(key))
                m["perfect_matching"] = r["perfect_matching"]
        if extra:
            entry["ksweep_file"] = os.path.basename(extra)
        out["large"][tag] = entry
    names = sorted({n for e in out["large"].values() for n, m in e["methods"].items() if "vs_reference" in m})
    for name in names:
        tags = [t for t, e in out["large"].items() if "vs_reference" in e["methods"].get(name, {})]
        adj = holm([out["large"][t]["methods"][name]["vs_reference"]["p"] for t in tags])
        for t, a in zip(tags, adj):
            out["large"][t]["methods"][name]["vs_reference"]["p_holm"] = a

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("Saved:", args.out_json)


if __name__ == "__main__":
    main()
