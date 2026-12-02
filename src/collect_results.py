#!/usr/bin/env python
"""
collect_results.py -- packs the small result files to send back (no .npy score matrices).

    python collect_results.py
    (same as: --eiea_dump ..\\..\\EIEA\\dump --compare_dir ..\\results\\compare --out ..\\share.zip,
     all relative to the folder of this script, i.e. SparseEIEA\\src)

Included: EIEA's eval_log.json of every run (renamed after its folder) and the log_*.txt files; from
compare_assign.py the compare_*.json results, the per-run logs and configs, and the per-entity ranks
(needed for McNemar's test and the bootstrap intervals); for Step 4 the meta.json of each OpenEA embedding.
"""
import argparse
import glob
import os
import zipfile


HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eiea_dump", default=os.path.normpath(os.path.join(HERE, "..", "..", "EIEA", "dump")))
    ap.add_argument("--compare_dir", default=os.path.normpath(os.path.join(HERE, "..", "results", "compare")))
    ap.add_argument("--out", default=os.path.normpath(os.path.join(HERE, "..", "share.zip")))
    args = ap.parse_args()
    for name in ("eiea_dump", "compare_dir"):
        if not os.path.isdir(getattr(args, name)):
            print(f"note: --{name} {getattr(args, name)} not found, skipped")
            setattr(args, name, None)
    files = []                                              # (path on disk, name in the zip)
    if args.eiea_dump:
        for p in sorted(glob.glob(os.path.join(args.eiea_dump, "*", "eval_log.json"))):
            files.append((p, f"eiea/{os.path.basename(os.path.dirname(p))}_eval_log.json"))
        for p in sorted(glob.glob(os.path.join(args.eiea_dump, "log_*.txt"))):
            files.append((p, f"eiea/logs/{os.path.basename(p)}"))
    if args.compare_dir:
        for pattern, sub in (("compare_*.json", ""), (os.path.join("logs", "*"), "logs/"), (os.path.join("ranks", "*.txt"), "ranks/")):
            for p in sorted(glob.glob(os.path.join(args.compare_dir, pattern))):
                files.append((p, f"compare/{sub}{os.path.basename(p)}"))
    for p in sorted(glob.glob(os.path.join(HERE, "..", "data", "OpenEA_emb", "*", "meta.json"))):
        files.append((p, f"openea/{os.path.basename(os.path.dirname(p))}_meta.json"))   # Step 4: encoder, n, time
    files = [(p, a) for p, a in files if not p.endswith(".npy")]
    if not files:
        raise SystemExit("nothing found: check --eiea_dump and --compare_dir")
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for p, a in files:
            z.write(p, a)
    size = os.path.getsize(args.out) / 2**20
    n_eval = sum(a.endswith("_eval_log.json") for _, a in files)
    n_cmp = sum(a.startswith("compare/compare_") for _, a in files)
    print(f"wrote {args.out}: {len(files)} files, {size:.1f} MB "
          f"({n_eval} EIEA eval logs, {n_cmp} comparison result files)")


if __name__ == "__main__":
    main()
