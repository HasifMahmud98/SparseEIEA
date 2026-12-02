#!/usr/bin/env python
"""
make_table_mmea.py -- Table I of the paper: comparison with multi-modal EA methods on FB15K-DB15K and
FB15K-YAGO15K (20/50/80% seeds), in the layout of EIEA's Table 1 (w/o Name and w/ Name groups).

Rows
  * Published methods: copied from reported_eiea_table1.json (EIEA, KDD 2025, Table 1), never edited.
  * EIEA (our run): EIEA's own Sinkhorn (tau 0.02, 100 iterations) on its fused scores, read from the
    eval_log.json written by the patched run_0.2.py (last evaluation, no selection on the test set).
  * Dense Sinkhorn and SparseEIEA: compare_assign.py runs on the same fused scores (final.npy).
Cells without a result print as "?" so that a missing run is visible; nothing is estimated.

Example
  python make_table_mmea.py --reported ../tables/reported_eiea_table1.json --dump_root ../../EIEA/dump \
      --compare_dir ../results/compare --k 50 --out ../tables/tab_compare_mmea.tex
"""

import argparse
import glob
import json
import os

SPLITS = [("FB15K-DB15K", "FB_DB", r) for r in ("0.2", "0.5", "0.8")] + \
         [("FB15K-YAGO15K", "FB_YAGO", r) for r in ("0.2", "0.5", "0.8")]
SETTINGS = {"w/o Name": "noname", "w/ Name": "withname"}
REPORTED = {"w/o Name": ["PoE", "MMEA", "EVA", "MCLEA", "MSNEA", "MEAformer", "DESAlign", "XGEA", "PCMEA",
                         "ASGEA", "IBMEA", "PMF", "EIEA-L w/ CSP"],
            "w/ Name": ["EIEA-L w/ CSP"]}
CITE = {"PoE": "liu2019mmkg", "MMEA": "chen2020mmea", "EVA": "liu2021eva", "MCLEA": "lin2022mclea",
        "MSNEA": "chen2022msnea", "MEAformer": "chen2023meaformer", "DESAlign": "wang2024desalign",
        "XGEA": "xu2023xgea", "PCMEA": "wang2024pcmea", "ASGEA": "luo2024asgea", "IBMEA": "su2024ibmea",
        "PMF": "huang2024pmf", "EIEA-L w/ CSP": "wang2025eiea"}


def latest(pattern):
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


def eiea_own(dump_root, short, ratio, setting):
    path = os.path.join(dump_root, f"{short}_{ratio}_{setting}", "eval_log.json")
    if not os.path.exists(path):
        return None
    ev = json.load(open(path))["evaluations"][-1]                 # last evaluation (epoch 69)
    get = lambda *keys: next((100.0 * float(ev[k]) for k in keys if k in ev), None)
    return {"hits@1": get("hits@1"), "hits@10": get("hits@10"), "mrr": get("MRR", "mrr")}


def compare_cell(compare_dir, short, ratio, setting, mode, k):
    path = latest(os.path.join(compare_dir, f"compare_{short}_{ratio}_{setting}_[0-9]*.json"))
    if not path:
        return None
    for r in json.load(open(path))["results"]:
        if r.get("status") != "ok" or r["mode"] != mode:
            continue
        if mode == "sparse_sinkhorn" and (r.get("k") != k or r.get("support") != "union"):
            continue
        return {m: (100.0 * r[m] if r.get(m) is not None else None) for m in ("hits@1", "hits@10", "mrr")}
    return None


def cells(values):
    out = []
    for ds, short, ratio in SPLITS:
        v = values(ds, short, ratio)
        for m in ("hits@1", "hits@10", "mrr"):
            x = None if v is None else v.get(m)
            out.append("?" if v is None else ("--" if x is None else f"{x:.1f}"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reported", required=True)
    ap.add_argument("--dump_root", default=None)
    ap.add_argument("--compare_dir", default=None)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rep = json.load(open(args.reported))
    by = {(r["group"], r["method"]): r["values"] for r in rep["rows"]}

    lines = [r"\begin{tabular}{@{}ll" + "ccc" * 6 + "@{}}", r"\toprule",
             r" & & \multicolumn{9}{c}{FB15K-DB15K} & \multicolumn{9}{c}{FB15K-YAGO15K} \\",
             r"\cmidrule(lr){3-11}\cmidrule(l){12-20}",
             r" & & " + " & ".join(r"\multicolumn{3}{c}{" + s + "}" for s in ("20\\%", "50\\%", "80\\%") * 2) + r" \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-14}\cmidrule(lr){15-17}\cmidrule(l){18-20}",
             r" & Method & " + " & ".join(["H@1", "H@10", "MRR"] * 6) + r" \\", r"\midrule"]
    for g, (group, setting) in enumerate(SETTINGS.items()):
        rows = []
        for name in REPORTED[group]:
            v = by[(group, name)]
            label = (name.replace(" w/ CSP", r" \cite{" + CITE[name] + "} w/ CSP") if name.startswith("EIEA")
                     else name + r" \cite{" + CITE[name] + "}")
            rows.append((label + (" (reported)" if name.startswith("EIEA") else ""),
                         cells(lambda ds, s, r, v=v: v[f"{ds}_{r}"])))
        if args.dump_root:
            rows.append(("EIEA (our run)", cells(lambda ds, s, r: eiea_own(args.dump_root, s, r, setting))))
        if args.compare_dir:
            rows.append(("Dense Sinkhorn", cells(lambda ds, s, r: compare_cell(args.compare_dir, s, r, setting,
                                                                                "dense_sinkhorn", args.k))))
            rows.append((r"\textbf{SparseEIEA} ($k=" + str(args.k) + "$)",
                         cells(lambda ds, s, r: compare_cell(args.compare_dir, s, r, setting,
                                                             "sparse_sinkhorn", args.k))))
        for i, (label, cs) in enumerate(rows):
            head = (r"\multirow{" + str(len(rows)) + r"}{*}{\rotatebox{90}{" + group + "}}") if i == 0 else ""
            lines.append(f"{head} & {label} & " + " & ".join(cs) + r" \\")
        if g == 0:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("% Generated by make_table_mmea.py. Published rows: " + rep["source"] + "\n")
        f.write("\n".join(lines) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
