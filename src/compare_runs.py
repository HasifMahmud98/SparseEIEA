#!/usr/bin/env python
"""
compare_runs.py -- check that re-running a configuration reproduces an earlier run.

For every configuration (log name without its timestamp) that has at least two runs in
results/logs, it compares the newest run with the one before it: per-entity ranks,
Hits@1, iteration count and support size. Use it after changing code or device.

Usage (from src/):
  python compare_runs.py --results_dir ../results                     (all repeated configs)
  python compare_runs.py --results_dir ../results --match synthetic_n20000
"""
import argparse
import glob
import json
import os
import re

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="../results")
    ap.add_argument("--match", default="", help="only configurations whose name contains this text")
    args = ap.parse_args()

    runs = {}
    for p in glob.glob(os.path.join(args.results_dir, "logs", "*.log")):
        m = re.match(r"(.+)_(\d{8}_\d{6})\.log$", os.path.basename(p))
        hit = re.search(r"RESULT_JSON (\{.*\})", open(p, encoding="utf-8", errors="replace").read())
        if m and hit and args.match in m.group(1):
            r = json.loads(hit.group(1))
            if r.get("status") == "ok":
                runs.setdefault(m.group(1), []).append((m.group(2), r))

    n_same = n_cmp = 0
    for name in sorted(runs):
        rs = sorted(runs[name], key=lambda x: x[0])
        if len(rs) < 2:
            continue
        (s_old, a), (s_new, b) = rs[-2], rs[-1]
        load = lambda r: np.loadtxt(os.path.join(args.results_dir, "ranks",
                                                 r["ranks_path"].replace("\\", "/").split("/")[-1]), dtype=np.int64)
        ra, rb = load(a), load(b)
        diff = int((ra != rb).sum()) if ra.shape == rb.shape else -1
        same = diff == 0 and a.get("iters") == b.get("iters") and a.get("nnz") == b.get("nnz")
        n_cmp += 1
        n_same += same
        print(f"{'IDENTICAL' if same else 'DIFFERENT':<10} {name}\n"
              f"           {s_old} ({a.get('device')}) vs {s_new} ({b.get('device')}): "
              f"Hits@1 {a['hits@1'] * 100:.2f} vs {b['hits@1'] * 100:.2f}, iterations {a.get('iters')} vs {b.get('iters')}, "
              f"nnz {a.get('nnz')} vs {b.get('nnz')}, entities with a different rank: {diff}")
    print(f"\n{n_same} of {n_cmp} repeated configurations are identical.")


if __name__ == "__main__":
    main()
