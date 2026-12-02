#!/usr/bin/env python
"""
make_figures_compare.py -- the two data figures of the Experiments section, from analyze_compare.py's output.

  fig_k.pdf            effect of k: (a), (b) Hits@1 of SparseEIEA minus dense Sinkhorn on the 12 EIEA score matrices
                       (w/o Name, w/ Name) with paired bootstrap 95% intervals, filled = significant after Holm;
                       (c) Hits@1 of SparseEIEA on OpenEA 100K, where dense Sinkhorn does not fit.
  fig_matching.pdf     for every row-only candidate set, Hits@1 of union minus row-only candidates at the same k, grouped
                       by the matching test (perfect matching / only empty columns / Hall defect); filled = the
                       stopping rule (column error below 1e-3) reported convergence.

Colours: the first two slots of the reference categorical palette (#257de0 blue, #f47230 orange), validated for
colour-vision deficiency; every series also has its own marker, and the legend names it.

  python make_figures_compare.py --analysis ../results/analysis_2026-11-24.json --out_dir ../figs
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#222222", "#d9d9d9"
KS = [50, 100, 200, 500, 1000]
SPLITS = [("FB_DB", "0.2"), ("FB_DB", "0.5"), ("FB_DB", "0.8"), ("FB_YAGO", "0.2"), ("FB_YAGO", "0.5"), ("FB_YAGO", "0.8")]
MARK = {"0.2": "o", "0.5": "s", "0.8": "^"}
COL = {"FB_DB": BLUE, "FB_YAGO": ORANGE}
NAME = {"FB_DB": "FB-DB", "FB_YAGO": "FB-YG"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": "#888888", "axes.linewidth": 0.6,
    "xtick.color": "#555555", "ytick.color": "#555555", "axes.labelcolor": INK, "lines.linewidth": 1.2,
    "pdf.fonttype": 42,
})


def style(ax):
    ax.grid(True, axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xscale("log")
    ax.set_xticks(KS)
    ax.set_xticklabels([str(k) for k in KS])
    ax.minorticks_off()


def fig_k(A, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.05), gridspec_kw={"wspace": 0.32})
    offsets = {s: (i - 2.5) * 0.018 for i, s in enumerate(SPLITS)}       # small horizontal dodge in log space
    for ax, setting, title in ((axes[0], "noname", "(a) w/o Name"), (axes[1], "withname", "(b) w/ Name")):
        ax.axhline(0, color="#888888", linewidth=0.8)
        for ds, r in SPLITS:
            e = A["splits"][f"{ds}_{r}_{setting}"]
            xs, ys, lo, hi, sig = [], [], [], [], []
            for k in KS:
                c = e["k"][str(k)]["union_vs_dense"]
                xs.append(k * 10 ** offsets[(ds, r)])
                ys.append(c["delta"]); lo.append(c["delta"] - c["lo"]); hi.append(c["hi"] - c["delta"])
                sig.append(c["p_holm"] < 0.05)
            ax.errorbar(xs, ys, yerr=[lo, hi], color=COL[ds], linewidth=1.0, elinewidth=0.6, capsize=0, zorder=2)
            for x, y, s in zip(xs, ys, sig):
                ax.plot(x, y, MARK[r], markersize=4.2, color=COL[ds], markerfacecolor=COL[ds] if s else "white",
                        markeredgewidth=0.9, zorder=3)
        ax.set_title(title, loc="left")
        ax.set_xlabel("$k$")
        style(ax)
    axes[0].set_ylabel("Hits@1 of SparseEIEA $-$ dense (points)")
    lims = [min(a.get_ylim()[0] for a in axes[:2]), max(a.get_ylim()[1] for a in axes[:2])]
    for a in axes[:2]:
        a.set_ylim(lims)
    # (c) OpenEA 100K: Hits@1 against k (dense Sinkhorn does not fit)
    ax = axes[2]
    for tag, lab, colr, mk in (("EN_FR_100K_V1", "EN-FR", BLUE, "o"), ("EN_DE_100K_V1", "EN-DE", ORANGE, "s")):
        e = A["large"][tag]["methods"]
        ks = [k for k in KS if f"sparse_sinkhorn_k{k}_union" in e and "hits@1" in e[f"sparse_sinkhorn_k{k}_union"]]
        ys = [100 * e[f"sparse_sinkhorn_k{k}_union"]["hits@1"] for k in ks]
        ax.plot(ks, ys, "-" + mk, color=colr, markersize=4.2, markeredgewidth=0.9, label=lab)
        ax.annotate(lab, (ks[-1], ys[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7,
                    color=INK)
    ax.set_title("(c) OpenEA 100K, union", loc="left")
    ax.set_xlabel("$k$")
    ax.set_ylabel("Hits@1 (%)")
    style(ax)
    ax.set_xlim(40, 1700)
    # legend for (a) and (b): dataset by colour, seed ratio by marker, significance by fill
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=BLUE, marker="o", linestyle="-", markersize=4, label="FB-DB"),
               Line2D([], [], color=ORANGE, marker="o", linestyle="-", markersize=4, label="FB-YG")]
    handles += [Line2D([], [], color="#555555", marker=MARK[r], linestyle="", markerfacecolor="white", markersize=4,
                       label=f"{int(float(r) * 100)}% seeds") for r in ("0.2", "0.5", "0.8")]
    handles += [Line2D([], [], color="#555555", marker="o", linestyle="", markersize=4, label="filled: significant (a, b)")]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02),
               handletextpad=0.4, columnspacing=1.2)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_matching(A, out):
    """Union minus row-only Hits@1 at the same k for every row-only candidate set, grouped by the matching test;
    filled: the stopping rule (column error below 1e-3) reported convergence, hollow: it did not."""
    groups = [("Hall defect", lambda m: not m["perfect_matching"] and m["unmatched_nonempty_cols"] > 0),
              ("only empty columns", lambda m: not m["perfect_matching"] and m["unmatched_nonempty_cols"] == 0),
              ("perfect matching", lambda m: m["perfect_matching"])]
    fig, ax = plt.subplots(figsize=(3.45, 1.85))
    ax.axvline(0, color="#888888", linewidth=0.8)
    counts = []
    for gi, (label, test) in enumerate(groups):
        pts = []
        for setting in ("noname", "withname"):
            for ds, r in SPLITS:
                for k in KS:
                    v = A["splits"][f"{ds}_{r}_{setting}"]["k"][str(k)]
                    if test(v["row"]):
                        pts.append((v["union_vs_row"]["delta"], v["row"]["col_marginal_err"] < 1e-3, "mmkg"))
        for tag in ("EN_FR_100K_V1", "EN_DE_100K_V1"):
            e = A["large"][tag]["methods"]
            for k in (50, 200):
                row, uni = e.get(f"sparse_sinkhorn_k{k}_row", {}), e.get(f"sparse_sinkhorn_k{k}_union", {})
                if "hits@1" in row and "perfect_matching" in row and test(row):
                    pts.append((100 * (uni["hits@1"] - row["hits@1"]), row["col_marginal_err"] < 1e-3, "openea"))
        counts.append(len(pts))
        for j, (d, conv, src) in enumerate(sorted(pts)):
            y = gi + ((j % 5) - 2) * 0.09                          # spread overlapping points vertically
            colr, mk = (BLUE, "o") if src == "mmkg" else (ORANGE, "s")
            ax.plot(d, y, mk, markersize=3.8, color=colr, markerfacecolor=colr if conv else "white",
                    markeredgewidth=0.8, alpha=0.95)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([f"{g} ({n})" for (g, _), n in zip(groups, counts)])
    ax.set_xlabel("Hits@1 of union $-$ row-only candidates, same $k$ (points)")
    ax.grid(True, axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_ylim(-0.5, len(groups) - 0.5)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=BLUE, marker="o", linestyle="", markersize=4, label="FB15K splits"),
               Line2D([], [], color=ORANGE, marker="s", linestyle="", markersize=4, label="OpenEA 100K"),
               Line2D([], [], color="#555555", marker="o", linestyle="", markersize=4, label="stopping rule met"),
               Line2D([], [], color="#555555", marker="o", linestyle="", markerfacecolor="white", markersize=4,
                      label="not met")]
    ax.legend(handles=handles, loc="upper center", frameon=False, ncol=4, handletextpad=0.2, columnspacing=0.7,
              bbox_to_anchor=(0.42, 1.22), fontsize=6.5)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--out_dir", default="../figs")
    args = ap.parse_args()
    A = json.load(open(args.analysis))
    os.makedirs(args.out_dir, exist_ok=True)
    fig_k(A, os.path.join(args.out_dir, "fig_k.pdf"))
    fig_matching(A, os.path.join(args.out_dir, "fig_matching.pdf"))
    print("wrote fig_k.pdf and fig_matching.pdf in", os.path.abspath(args.out_dir))


if __name__ == "__main__":
    main()
