#!/usr/bin/env python
"""
check_data.py -- integrity check for every ECS correlation matrix, in every split.

For each dataset/ratio it prints the test-set size (from dev_ent_ids) and, for each .npy file:
  shape and dtype, whether the shape matches the test set, value percentiles (first rows),
  and the share of rows whose diagonal entry is the row max ("argmax") or the row min ("argmin").
A healthy similarity matrix has argmax high and argmin near zero; a distance matrix is the reverse;
a matrix whose rows are not in dev_ent_ids order scores near zero on both.

Usage (from src/):  python check_data.py --data_dir ../data
"""
import argparse
import glob
import os

import numpy as np


def count_pairs(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return sum(1 for line in f if len(line.split()) == 2 and all(p.lstrip("-").isdigit() for p in line.split()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--rows", type=int, default=2000, help="rows sampled per matrix")
    args = ap.parse_args()

    split_dirs = sorted(glob.glob(os.path.join(args.data_dir, "ECS_results", "seed*", "*")))
    print(f"{'split':<24}{'file':<11}{'shape':>14}{'dtype':>9}{'n_test':>8}{'match':>7}"
          f"{'p1':>9}{'p50':>9}{'p99':>9}{'max':>9}{'argmax':>8}{'argmin':>8}")
    for d in split_dirs:
        ratio = os.path.basename(os.path.dirname(d))
        dataset = os.path.basename(d)
        n_test = count_pairs(os.path.join(args.data_dir, "MMEA-data", ratio, dataset, "dev_ent_ids"))
        files = sorted(f for f in os.listdir(d) if f.endswith(".npy"))
        if not files:
            print(f"{ratio + '/' + dataset:<24}(no .npy files)")
        for fn in files:
            a = np.load(os.path.join(d, fn), mmap_mode="r")
            m = min(args.rows, a.shape[0], a.shape[1]) if a.ndim == 2 else 0
            if m == 0:
                print(f"{ratio + '/' + dataset:<24}{fn:<11}{str(a.shape):>14}  (not a 2-D matrix)")
                continue
            block = np.asarray(a[:m], dtype=np.float64)
            p1, p50, p99 = np.percentile(block, [1, 50, 99])
            diag = np.arange(m)
            amax = float(np.mean(np.argmax(block, axis=1) == diag))
            amin = float(np.mean(np.argmin(block, axis=1) == diag))
            match = "yes" if a.shape == (n_test, n_test) else "NO"
            print(f"{ratio + '/' + dataset:<24}{fn:<11}{str(a.shape):>14}{str(a.dtype):>9}{str(n_test):>8}{match:>7}"
                  f"{p1:9.3g}{p50:9.3g}{p99:9.3g}{block.max():9.3g}{amax:8.3f}{amin:8.3f}")
    print("\nargmax/argmin use the first", args.rows, "rows; 'match' compares the shape with dev_ent_ids.")


if __name__ == "__main__":
    main()
