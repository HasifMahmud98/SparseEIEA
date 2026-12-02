#!/usr/bin/env python
"""
make_table_assign.py -- the comparison of assignment strategies on identical scores (Table II of the paper) and its
cost table, generated from the compare_assign.py result files and per-entity ranks (nothing typed by hand).

  tab_assign.tex       Hits@1 of every method on the 12 EIEA score matrices (w/o Name, w/ Name) and on OpenEA 100K;
                       *: differs from SparseEIEA at the frozen k under McNemar's exact test, Holm over the splits of
                       the block (6 per MMKG setting, 2 for OpenEA); best value of each column in bold.
  tab_assign_cost.tex  time and memory (GPU peak + CPU growth of a fresh process) on the largest MMKG split and on
                       both OpenEA datasets; methods that do not fit show their memory requirement.

Example
  python make_table_assign.py --compare_dir ../results/compare --k 50 --out_dir ../tables
"""
import argparse
import glob
import json
import os

import numpy as np

from analyze_compare import holm, latest, load_hits, mcnemar

MMKG = [("FB_DB", "0.2", "20\\%"), ("FB_DB", "0.5", "50\\%"), ("FB_DB", "0.8", "80\\%"),
        ("FB_YAGO", "0.2", "20\\%"), ("FB_YAGO", "0.5", "50\\%$^\\dagger$"), ("FB_YAGO", "0.8", "80\\%")]
OPENEA = [("EN_FR_100K_V1", "EN-FR"), ("EN_DE_100K_V1", "EN-DE")]
# (label, mode, selector); the reference is SparseEIEA (union) at the frozen k
ROWS = [("Greedy ranking", "greedy", {}), ("CSLS", "csls", {}),
        ("Partitioned ($b{=}1{,}000$)", "partition_sinkhorn", {"part_size": 1000}),
        ("Partitioned ($b{=}5{,}000$)", "partition_sinkhorn", {"part_size": 5000}),
        ("Hungarian", "hungarian", {}), ("Dense Sinkhorn", "dense_sinkhorn", {}),
        ("Row top-$k$ ($k{=}K$)", "sparse_sinkhorn", {"k": "K", "support": "row"}),
        ("\\textbf{SparseEIEA} ($k{=}K$)", "sparse_sinkhorn", {"k": "K", "support": "union"}),
        ("SparseEIEA ($k{=}200$)", "sparse_sinkhorn", {"k": 200, "support": "union"})]


def find(results, mode, sel, k):
    for r in results:
        if r["mode"] != mode:
            continue
        if all(r.get(key) == (k if val == "K" else val) for key, val in sel.items()):
            return r
    return None


def column(compare_dir, tag, k):
    path = latest(compare_dir, tag)
    if path is None:
        raise SystemExit(f"no result file for {tag} in {compare_dir}")
    res = json.load(open(path))["results"]
    extra = latest(compare_dir, f"{tag}_hung")             # Step 3c: Hungarian cost with the 8 N^2 code
    hung = find(json.load(open(extra))["results"], "hungarian", {}, k) if extra else None
    return res, hung


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare_dir", default="../results/compare")
    ap.add_argument("--k", type=int, default=50, help="frozen k (development split)")
    ap.add_argument("--out_dir", default="../tables")
    args = ap.parse_args()
    k = args.k
    blocks = [("w/o Name", [(f"{d}_{r}_noname", lab) for d, r, lab in MMKG]),
              ("w/ Name", [(f"{d}_{r}_withname", lab) for d, r, lab in MMKG]),
              ("OpenEA 100K", [(tag, lab) for tag, lab in OPENEA])]
    cells, sig = {}, {}                                    # (row, tag) -> text; (row, tag) -> p
    raw = {}
    for _, cols in blocks:
        for tag, _ in cols:
            res, _ = column(args.compare_dir, tag, k)
            ref = find(res, "sparse_sinkhorn", {"k": "K", "support": "union"}, k)
            h_ref = load_hits(args.compare_dir, ref)
            for i, (_, mode, sel) in enumerate(ROWS):
                r = find(res, mode, sel, k)
                if r is None or r.get("status") != "ok":
                    raw[(i, tag)] = None
                    cells[(i, tag)] = "--" if r is None else ("\\textsc{n/f}" if str(r.get("status", "")).startswith("not run")
                                                              else "OOM")
                    continue
                raw[(i, tag)] = 100 * r["hits@1"]
                if r is not ref:
                    sig[(i, tag)] = mcnemar(load_hits(args.compare_dir, r), h_ref)[2]
    for _, cols in blocks:                                  # Holm over the splits of each block, per row
        for i in range(len(ROWS)):
            tags = [t for t, _ in cols if (i, t) in sig]
            for t, p in zip(tags, holm([sig[(i, t)] for t in tags])):
                sig[(i, t)] = p
    for _, cols in blocks:
        for tag, _ in cols:
            best = max(v for (i, t), v in raw.items() if t == tag and v is not None)
            for i in range(len(ROWS)):
                v = raw[(i, tag)]
                if v is None:
                    continue
                txt = f"{v:.2f}"
                if abs(v - best) < 0.005:
                    txt = f"\\textbf{{{txt}}}"
                if sig.get((i, tag), 1.0) < 0.05:
                    txt += "$^*$"
                cells[(i, tag)] = txt

    ncol = sum(len(c) for _, c in blocks)
    lines = [r"\begin{tabular}{@{}l" + "c" * ncol + "@{}}", r"\toprule"]
    head, rule, start = [""], [], 2
    for name, cols in blocks:
        head.append(r"\multicolumn{%d}{c}{%s}" % (len(cols), name))
        rule.append(r"\cmidrule(lr){%d-%d}" % (start, start + len(cols) - 1))
        start += len(cols)
    sub, subrule, start = [""], [], 2                       # second header row: dataset of each group of splits
    for name, cols in blocks:
        if len(cols) == 6:
            sub += [r"\multicolumn{3}{c}{FB-DB}", r"\multicolumn{3}{c}{FB-YG}"]
            subrule += [r"\cmidrule(lr){%d-%d}" % (start, start + 2), r"\cmidrule(lr){%d-%d}" % (start + 3, start + 5)]
        else:
            sub += [r"\multicolumn{%d}{c}{($N{=}70{,}000$)}" % len(cols)]
        start += len(cols)
    lines += [" & ".join(head) + r" \\", "".join(rule), " & ".join(sub) + r" \\", "".join(subrule),
              "Method & " + " & ".join(lab for _, cols in blocks for _, lab in cols) + r" \\", r"\midrule"]
    for i, (label, _, _) in enumerate(ROWS):
        lab = label.replace("K", str(k))
        lines.append(lab + " & " + " & ".join(cells[(i, t)] for _, cols in blocks for t, _ in cols) + r" \\")
        if i in (3, 5):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "tab_assign.tex"), "w", encoding="utf-8") as f:
        f.write("% Generated by make_table_assign.py\n" + "\n".join(lines) + "\n")

    # cost table: largest MMKG split (w/ Name) and both OpenEA datasets
    cost_cols = [("FB_DB_0.2_withname", "FB-DB 20\\%"), ("EN_FR_100K_V1", "EN-FR"), ("EN_DE_100K_V1", "EN-DE")]
    data = {t: column(args.compare_dir, t, k) for t, _ in cost_cols}
    gb = lambda mb: f"{mb / 1024:.2f}"
    lines = [r"\begin{tabular}{@{}l" + "rr" * len(cost_cols) + "@{}}", r"\toprule"]
    head, rule = [""], []
    for j, (t, lab) in enumerate(cost_cols):
        head.append(r"\multicolumn{2}{c}{%s}" % lab)
        rule.append(r"\cmidrule(lr){%d-%d}" % (2 + 2 * j, 3 + 2 * j))
    lines += [" & ".join(head) + r" \\", "".join(rule),
              "Method & " + " & ".join(["Time & Mem."] * len(cost_cols)) + r" \\", r"\midrule"]
    for i, (label, mode, sel) in enumerate(ROWS):
        row = [label.replace("K", str(k))]
        for t, _ in cost_cols:
            res, hung = data[t]
            r = hung if (mode == "hungarian" and hung is not None) else find(res, mode, sel, k)
            if r is None:
                row += ["--", "--"]
            elif str(r.get("status", "")).startswith("not run"):
                row += [r"\textsc{n/f}", f"{r['needs_gib']:.0f}$^\\S$"]
            elif r.get("status") != "ok":
                row += [r.get("status"), ""]
            else:
                row += [f"{r['method_s']:.1f}", gb(r["gpu_peak_mb"] + r["cpu_delta_mb"])]
        lines.append(" & ".join(row) + r" \\")
        if i in (3, 5):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(args.out_dir, "tab_assign_cost.tex"), "w", encoding="utf-8") as f:
        f.write("% Generated by make_table_assign.py\n" + "\n".join(lines) + "\n")
    print("wrote tab_assign.tex and tab_assign_cost.tex in", os.path.abspath(args.out_dir))


if __name__ == "__main__":
    main()
