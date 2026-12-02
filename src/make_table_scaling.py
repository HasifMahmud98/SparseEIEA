"""Table IV: scaling on synthetic graphs (Step 5), with significance tests against SparseEIEA (k = 50).

Reads the newest compare_synthetic_n<N>_d128_noise<noise>_<stamp>.json per size N and the per-entity
rank files in <compare_dir>/ranks (rank 0 = correct at Hits@1). For every method that ran, it compares
per-entity Hits@1 with SparseEIEA (union, k = 50): McNemar's exact test, Holm correction over the sizes
of each comparison, and a paired bootstrap 95% interval (2,000 resamples, seed 0). With paired binary
outcomes, resampling the entities is the same as drawing the counts of (+1, -1, 0) differences from a
multinomial, which is what is done here, so that N = 1,000,000 takes seconds.

Memory is the GPU peak plus the growth of the CPU memory of the process, in GiB. Step 5 runs with
--warmup_libs, so the GPU libraries are loaded before the CPU baseline; their size is in cpu_libs_mb.

Usage:
  python make_table_scaling.py --compare_dir ../results/compare --noise 2.25 \
      --out_tex ../results/paper/tab_scaling.tex --out_json ../results/analysis/scaling.json
"""
import argparse
import glob
import json
import os
import re

import numpy as np

from analyze_compare import holm, load_hits, mcnemar

N_BOOT = 2000
SEED = 0
METHODS = [  # key, label, selector
    ("greedy", "Greedy", dict(mode="greedy")),
    ("csls", "CSLS", dict(mode="csls")),
    ("partition", "Part.", dict(mode="partition_sinkhorn")),
    ("hungarian", "Hung.", dict(mode="hungarian")),
    ("dense", "Dense", dict(mode="dense_sinkhorn")),
    ("sparse50", "$k{=}50$", dict(mode="sparse_sinkhorn", k=50, support="union")),
    ("sparse200", "$k{=}200$", dict(mode="sparse_sinkhorn", k=200, support="union")),
]
REF = "sparse50"


def find(results, sel):
    out = [r for r in results if all(r.get(k) == v for k, v in sel.items())]
    assert len(out) <= 1, sel
    return out[0] if out else None


def bootstrap_counts(a, b, rng):
    """Paired bootstrap 95% interval of mean(b) - mean(a) in points, via multinomial counts."""
    n = len(a)
    plus = int((b & ~a).sum())
    minus = int((a & ~b).sum())
    draws = rng.multinomial(n, [plus / n, minus / n, 1 - (plus + minus) / n], size=N_BOOT)
    means = (draws[:, 0] - draws[:, 1]) / n
    lo, hi = np.percentile(means, [2.5, 97.5])
    return 100 * (plus - minus) / n, 100 * lo, 100 * hi


def slope(ns, ys):
    """Least-squares slope of log y on log N."""
    return float(np.polyfit(np.log(ns), np.log(ys), 1)[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare_dir", default="../results/compare")
    ap.add_argument("--noise", default="2.25")
    ap.add_argument("--out_tex", default="../results/paper/tab_scaling.tex")
    ap.add_argument("--out_json", default="../results/analysis/scaling.json")
    args = ap.parse_args()

    files = {}
    for f in glob.glob(os.path.join(args.compare_dir, f"compare_synthetic_n*_d128_noise{args.noise}_[0-9]*.json")):
        n = int(re.search(r"_n(\d+)_", os.path.basename(f)).group(1))
        files[n] = max(files.get(n, f), f)                   # newest file per size
    sizes = sorted(files)
    assert sizes, "no synthetic result files found"

    rows, hits = {}, {}
    for n in sizes:
        d = json.load(open(files[n]))
        rows[n] = {"file": os.path.basename(files[n]), "argv": d["meta"]["argv"]}
        for key, _, sel in METHODS:
            r = find(d["results"], sel)
            if r is None:
                rows[n][key] = {"status": "not run"}
                continue
            e = {"status": r["status"]}
            if r["status"] == "ok":
                e.update({"hits@1": 100 * r["hits@1"], "time_s": r["method_s"],
                          "mem_gib": (r["gpu_peak_mb"] + r["cpu_delta_mb"]) / 1024,
                          "gpu_gib": r["gpu_peak_mb"] / 1024, "cpu_gib": r["cpu_delta_mb"] / 1024,
                          "libs_mb": r.get("cpu_libs_mb"), "recall": r.get("recall_support"),
                          "alignment_loss": r.get("alignment_loss"), "iters": r.get("iters"),
                          "col_marginal_err": r.get("col_marginal_err")})
                hits[(n, key)] = load_hits(args.compare_dir, r)
            rows[n][key] = e

    # tests against the reference, Holm over the sizes of each comparison
    rng = np.random.default_rng(SEED)
    tests = {}
    for key, _, _ in METHODS:
        if key == REF:
            continue
        cmp_sizes = [n for n in sizes if (n, key) in hits and (n, REF) in hits]
        raw = []
        for n in cmp_sizes:
            a, b = hits[(n, key)], hits[(n, REF)]
            only_m, only_ref, p = mcnemar(a, b)
            delta, lo, hi = bootstrap_counts(a, b, rng)
            tests[(n, key)] = {"ref_minus_method": delta, "ci95": [lo, hi], "only_method": only_m,
                               "only_ref": only_ref, "p": p}
            raw.append(p)
        for n, ph in zip(cmp_sizes, holm(raw) if raw else []):
            tests[(n, key)]["p_holm"] = ph
            rows[n][key]["vs_ref"] = tests[(n, key)]

    # log-log slopes of SparseEIEA over N >= 50,000 (where fixed costs no longer dominate)
    big = [n for n in sizes if n >= 50000]
    slopes = {}
    for key in ("sparse50", "sparse200"):
        ok = [n for n in big if rows[n][key]["status"] == "ok"]
        if len(ok) >= 2:
            slopes[key] = {"sizes": ok,
                           "mem": slope(ok, [rows[n][key]["mem_gib"] for n in ok]),
                           "cpu": slope(ok, [rows[n][key]["cpu_gib"] for n in ok]),
                           "time": slope(ok, [rows[n][key]["time_s"] for n in ok])}
    dense_ok = [n for n in sizes if rows[n]["dense"]["status"] == "ok"]
    if len(dense_ok) >= 2:
        slopes["dense"] = {"sizes": dense_ok, "time": slope(dense_ok, [rows[n]["dense"]["time_s"] for n in dense_ok]),
                           "gpu": slope(dense_ok, [rows[n]["dense"]["gpu_gib"] for n in dense_ok])}

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    json.dump({"noise": args.noise, "sizes": sizes, "rows": {str(n): rows[n] for n in sizes}, "slopes": slopes},
              open(args.out_json, "w"), indent=1)

    # ---- LaTeX
    def h1(n, key):
        e = rows[n][key]
        if e["status"] == "ok":
            best = max(rows[n][k]["hits@1"] for k, _, _ in METHODS if rows[n][k]["status"] == "ok")
            s = f"{e['hits@1']:.2f}"
            if e.get("vs_ref", {}).get("p_holm", 1.0) < 0.05:
                s += "$^*$"
            return f"\\textbf{{{s}}}" if abs(e["hits@1"] - best) < 1e-9 else s
        return "OOM" if e["status"].startswith("OOM") else "--"

    def num(v, nd):
        return f"{v:,.{nd}f}" if nd else f"{v:,.0f}"

    def cost(n, key, what):
        e = rows[n][key]
        if e["status"] != "ok":
            return "OOM" if e["status"].startswith("OOM") else "--"
        if what == "time_s":
            if e["time_s"] < 0.05:
                return "$<$0.1"
            return num(e["time_s"], 1 if e["time_s"] < 10 else 0)
        return num(e["mem_gib"], 1)

    tkeys = ["greedy", "partition", "hungarian", "dense", "sparse50", "sparse200"]
    mkeys = ["hungarian", "dense", "sparse50", "sparse200"]
    lab = {k: l for k, l, _ in METHODS}
    ncol = 1 + len(METHODS) + len(tkeys) + len(mkeys)
    a, b = 2, 1 + len(METHODS)
    c, d = b + 1, b + len(tkeys)
    e_, f_ = d + 1, d + len(mkeys)
    L = ["% Generated by make_table_scaling.py from " + ", ".join(rows[n]["file"] for n in sizes),
         "\\begin{tabular}{@{}r" + "r" * (ncol - 1) + "@{}}", "\\toprule",
         f" & \\multicolumn{{{len(METHODS)}}}{{c}}{{Hits@1 (\\%)}} & \\multicolumn{{{len(tkeys)}}}{{c}}{{Time (s)}}"
         f" & \\multicolumn{{{len(mkeys)}}}{{c}}{{Memory (GB)}} \\\\",
         f"\\cmidrule(lr){{{a}-{b}}}\\cmidrule(lr){{{c}-{d}}}\\cmidrule(lr){{{e_}-{f_}}}",
         "$N$ & " + " & ".join(lab[k] for k, _, _ in METHODS) + " & " + " & ".join(lab[k] for k in tkeys)
         + " & " + " & ".join(lab[k] for k in mkeys) + " \\\\", "\\midrule"]
    for n in sizes:
        cells = [f"{n:,}"] + [h1(n, k) for k, _, _ in METHODS] + [cost(n, k, "time_s") for k in tkeys] \
                + [cost(n, k, "mem") for k in mkeys]
        L.append(" & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    os.makedirs(os.path.dirname(os.path.abspath(args.out_tex)), exist_ok=True)
    open(args.out_tex, "w").write("\n".join(L) + "\n")

    # ---- console summary
    print(f"sizes: {sizes}")
    for n in sizes:
        parts = []
        for k, _, _ in METHODS:
            e = rows[n][k]
            if e["status"] != "ok":
                parts.append(f"{k}={e['status']}")
                continue
            t = e.get("vs_ref")
            parts.append(f"{k}={e['hits@1']:.2f}" + (f"(d={t['ref_minus_method']:+.2f},ph={t['p_holm']:.1e})" if t else ""))
        print(n, " ".join(parts))
    print("slopes:", json.dumps(slopes))
    print("wrote", args.out_tex, "and", args.out_json)


if __name__ == "__main__":
    main()
