#!/usr/bin/env python
"""
recover_vis.py -- recover missing or invalid Vis.npy files from the visual matrices you already have.

Why this works: in EIEA's recipe, the visual score of a pair (KG1 entity a, KG2 entity b) depends
only on the images of a and b, never on the split. Each released Vis.npy is that score on some set
of entity pairs, min-max scaled. Min-max scaling is unaffected by any earlier linear rescaling, so
cutting the right rows and columns out of a larger matrix and min-max scaling the cut reproduces
EIEA's test-only file exactly.

What it does:
  1. Treats every Vis.npy whose shape matches its split's dev_ent_ids as a trusted source
     (rows/columns follow dev_ent_ids).
  2. For a Vis.npy with the wrong shape, tries candidate orders (ref_ent_ids, sup+dev, dev+sup, ...,
     each also transposed) and accepts one only if the matrix agrees with a trusted file on their shared entities
     up to a linear map (R^2 > 0.99999 on at least 10,000 shared entries).
  3. For every split with a missing or invalid Vis.npy, finds a verified source that contains all of
     its test entities and reports what it would write.
  4. With --write, writes the recovered file and renames any invalid file there to Vis.npy.bak.

Usage (from src/):
  python recover_vis.py --data_dir ../data            (report only, writes nothing)
  python recover_vis.py --data_dir ../data --write    (write the recovered files)
"""
import argparse
import gc
import glob
import os

import numpy as np

R2_MIN, MIN_OVERLAP = 0.99999, 10_000


def read_pairs(path):
    if not os.path.exists(path):
        return None
    out = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) == 2 and all(x.lstrip("-").isdigit() for x in p):
                out.append((int(p[0]), int(p[1])))
    return np.array(out, dtype=np.int64) if out else None


def index_of(ids):
    d = {}
    for i, e in enumerate(ids.tolist()):
        d.setdefault(e, i)
    return d


class Source:
    """A visual matrix with known KG1 and KG2 entities along its axes.
    transposed=False: rows are KG1 entities; transposed=True: rows are KG2 entities."""

    opened = []                                                 # every Source, so all files can be closed

    def __init__(self, label, path, kg1_ids, kg2_ids, transposed=False):
        self.label, self.path, self.t = label, path, transposed
        self.M = np.load(path, mmap_mode="r")
        self.row_of, self.col_of = index_of(kg1_ids), index_of(kg2_ids)   # KG1 / KG2 entity -> axis index
        Source.opened.append(self)

    @classmethod
    def close_all(cls):
        """Release every memory map (Windows cannot rename a file that is still mapped)."""
        for src in cls.opened:
            m, src.M = src.M, None
            mm = getattr(m, "_mmap", None)
            del m
            if mm is not None:
                mm.close()
        cls.opened.clear()
        gc.collect()

    def block(self, kg1, kg2, chunk=1024):
        """Scores for KG1 entities kg1 (rows of the result) against KG2 entities kg2 (columns)."""
        i1 = np.array([self.row_of[e] for e in kg1])
        i2 = np.array([self.col_of[e] for e in kg2])
        ri, ci = (i2, i1) if self.t else (i1, i2)
        order = np.argsort(ri)                                  # read rows in file order (fast on mmap)
        out = np.empty((len(ri), len(ci)), dtype=np.float32)
        for s in range(0, len(ri), chunk):
            sel = order[s:s + chunk]
            out[sel] = np.asarray(self.M[ri[sel]], dtype=np.float32)[:, ci]
        return out.T if self.t else out

    def covers(self, kg1, kg2):
        return (np.mean([e in self.row_of for e in kg1.tolist()]),
                np.mean([e in self.col_of for e in kg2.tolist()]))


def agreement(a, b, rng, n_rows=300, n_cols=400):
    """R^2 and max residual of the best linear map from a's values to b's on shared entities."""
    r = np.array(sorted(set(a.row_of) & set(b.row_of)))
    c = np.array(sorted(set(a.col_of) & set(b.col_of)))
    if len(r) == 0 or len(c) == 0:
        return 0, float("nan"), float("nan")
    r = rng.choice(r, min(n_rows, len(r)), replace=False)
    c = rng.choice(c, min(n_cols, len(c)), replace=False)
    x, y = a.block(r, c).ravel().astype(np.float64), b.block(r, c).ravel().astype(np.float64)
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    ss = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum(resid ** 2) / ss if ss > 0 else float("nan")
    return x.size, r2, float(np.max(np.abs(resid)))


def candidate_orders(data_dir, dataset, n):
    """Plausible orders of length n: one alignment list, or two lists back to back
    (EIEA's Image_ass scripts can append dev_ent_ids twice, giving dev + dev)."""
    base, seen = [], set()
    for split_dir in sorted(glob.glob(os.path.join(data_dir, "MMEA-data", "seed*", dataset))):
        ratio = os.path.basename(os.path.dirname(split_dir))
        for k in ("dev_ent_ids", "sup_ent_ids", "ref_ent_ids"):
            p = read_pairs(os.path.join(split_dir, k))
            if p is None:
                continue
            name = {"dev_ent_ids": "dev", "sup_ent_ids": "sup", "ref_ent_ids": "ref"}[k]
            for nm, q in ((f"{name}({ratio})", p), (f"{name}({ratio}) sorted", p[np.argsort(p[:, 0], kind="stable")])):
                if q.tobytes() not in seen:
                    seen.add(q.tobytes())
                    base.append((nm, q))
    out = [(nm, p) for nm, p in base if len(p) == n]
    out += [(f"{n1} + {n2}", np.vstack([p1, p2])) for n1, p1 in base for n2, p2 in base if len(p1) + len(p2) == n]
    out.sort(key=lambda x: (" sorted" in x[0], x[0].count("+")))   # simplest hypotheses first
    return out


def tiling(path, rng, m=200):
    """For a 2n x 2n matrix: is it one n x n block repeated 2 x 2 (a list written twice)?"""
    M = np.load(path, mmap_mode="r")
    try:
        N = M.shape[0]
        if M.shape[0] != M.shape[1] or N % 2:
            return None
        h = N // 2
        r = np.sort(rng.choice(h, min(m, h), replace=False))
        c = rng.choice(h, min(m, h), replace=False)
        TL = np.array(M[r])[:, c]
        TR = np.array(M[r])[:, c + h]
        BR = np.array(M[r + h])[:, c + h]
        return float(np.max(np.abs(TL - TR))), float(np.max(np.abs(TL - BR)))
    finally:
        mm = getattr(M, "_mmap", None)
        del M
        if mm is not None:
            mm.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    splits = {}
    for d in sorted(glob.glob(os.path.join(args.data_dir, "ECS_results", "seed*", "*"))):
        ratio, dataset = os.path.basename(os.path.dirname(d)), os.path.basename(d)
        dev = read_pairs(os.path.join(args.data_dir, "MMEA-data", ratio, dataset, "dev_ent_ids"))
        vis = os.path.join(d, "Vis.npy")
        shape = None
        if os.path.exists(vis):
            with open(vis, "rb") as f:                          # read the header only; no memory map
                version = np.lib.format.read_magic(f)
                shape = (np.lib.format.read_array_header_1_0(f) if version == (1, 0)
                         else np.lib.format.read_array_header_2_0(f))[0]
        state = "missing" if shape is None else ("valid" if shape == (len(dev), len(dev)) else "invalid")
        splits[(dataset, ratio)] = {"dir": d, "dev": dev, "vis": vis, "shape": shape, "state": state}

    print("1) Visual files")
    for (dataset, ratio), s in splits.items():
        print(f"   {dataset:<15}{ratio:<9}{s['state']:<9}{str(s['shape'] or ''):>16}  test pairs: {len(s['dev'])}")

    trusted = {}
    for (dataset, ratio), s in splits.items():
        if s["state"] == "valid":
            trusted.setdefault(dataset, []).append(Source(f"{ratio} test matrix", s["vis"], s["dev"][:, 0], s["dev"][:, 1]))

    print("\n2) Do the trusted files agree with each other? (same dataset, shared entities)")
    for dataset, srcs in trusted.items():
        for i in range(len(srcs)):
            for j in range(i + 1, len(srcs)):
                n, r2, res = agreement(srcs[i], srcs[j], rng)
                print(f"   {dataset}: {srcs[i].label} vs {srcs[j].label}: {n} shared entries, R^2 = {r2:.8f}, max residual {res:.1e}")

    print("\n3) Order of wrongly-shaped files (each candidate also tried transposed)")
    verified = {d: list(v) for d, v in trusted.items()}
    pending = [(k, s) for k, s in splits.items() if s["state"] == "invalid"]
    for (dataset, ratio), s in pending:
        t = tiling(s["vis"], rng)
        if t is not None:
            dup = t[0] < 1e-6 and t[1] < 1e-6
            print(f"   {dataset} {ratio} {s['shape']}: top-left vs top-right max |diff| {t[0]:.1e}, vs bottom-right {t[1]:.1e}"
                  f"  ->  {'ONE BLOCK WRITTEN TWICE' if dup else 'not a repeated block'}")
    progress = True
    while progress and pending:
        progress = False
        for item in list(pending):
            (dataset, ratio), s = item
            n = s["shape"][0]
            cands = candidate_orders(args.data_dir, dataset, n) if s["shape"][0] == s["shape"][1] else []
            if not cands:
                print(f"   {dataset} {ratio} {s['shape']}: no candidate order of length {n}")
            found = None
            for name, p in cands[:40]:
                for t in (False, True):
                    src = Source(f"{ratio} file, order = {name}{', transposed' if t else ''}", s["vis"], p[:, 0], p[:, 1], transposed=t)
                    res = [(r.label,) + agreement(src, r, rng) for r in verified.get(dataset, [])]
                    usable = [x for x in res if x[1] >= MIN_OVERLAP]
                    ok = bool(usable) and all(x[2] > R2_MIN for x in usable)
                    detail = "; ".join(f"vs {lab}: {cnt} entries, R^2 = {r2:.6f}" for lab, cnt, r2, _ in usable) or "no reference shares enough entities"
                    if ok or name.count("+") == 0 or "dev" in name:
                        print(f"   {dataset} {ratio} order = {src.label.split('order = ')[1]}: {detail}  ->  {'VERIFIED' if ok else 'rejected'}")
                    if ok:
                        found = src
                        break
                if found:
                    break
            if found:
                verified.setdefault(dataset, []).append(found)
                pending.remove(item)
                progress = True
    for (dataset, ratio), s in pending:
        print(f"   {dataset} {ratio}: no verified order")

    print("\n4) Recovery plan for missing or invalid files")
    plan = []
    for (dataset, ratio), s in splits.items():
        if s["state"] == "valid":
            continue
        kg1, kg2 = s["dev"][:, 0], s["dev"][:, 1]
        choice = None
        for src in verified.get(dataset, []):
            c1, c2 = src.covers(kg1, kg2)
            print(f"   {dataset} {ratio}: '{src.label}' covers {c1 * 100:.1f}% of test KG1 and {c2 * 100:.1f}% of test KG2 entities")
            if c1 == 1.0 and c2 == 1.0 and choice is None:
                choice = src
        if choice is None:
            srcs = verified.get(dataset, [])
            u1 = np.mean([any(e in x.row_of for x in srcs) for e in kg1.tolist()]) if srcs else 0
            u2 = np.mean([any(e in x.col_of for x in srcs) for e in kg2.tolist()]) if srcs else 0
            why = (" (together the files contain every test entity, but no file contains the pairs that cross"
                   " between them, so the matrix cannot be completed exactly)") if u1 == 1.0 and u2 == 1.0 else ""
            print(f"   {dataset} {ratio}: NOT recoverable from the files you have{why}")
        else:
            print(f"   {dataset} {ratio}: will extract from '{choice.label}'")
            plan.append((dataset, ratio, s, choice))

    if not args.write:
        print("\nReport only. Run again with --write to create the files above.")
        return
    print("\n5) Writing")
    ready = []
    for dataset, ratio, s, src in plan:                          # 5a: extract everything into memory first
        X = src.block(s["dev"][:, 0], s["dev"][:, 1]).astype(np.float64)
        X = ((X - X.min()) / (X.max() - X.min())).astype(np.float32)          # EIEA: min-max over the test matrix
        ready.append((s, X))
    Source.close_all()                                           # 5b: close every file before touching any
    for s, X in ready:                                           # 5c: rename and write
        diag = np.mean(np.argmax(X, 1) == np.arange(len(X))) * 100
        if os.path.exists(s["vis"]):
            bak = s["vis"] + ".bak"
            k = 2
            while os.path.exists(bak):
                bak, k = f"{s['vis']}.bak{k}", k + 1
            os.replace(s["vis"], bak)
            print(f"   moved the invalid file to {bak}")
        np.save(s["vis"], X)
        print(f"   wrote {s['vis']} {X.shape}; diagonal is the row max for {diag:.1f}% of rows")


if __name__ == "__main__":
    main()
