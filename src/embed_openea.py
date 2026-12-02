#!/usr/bin/env python
"""
embed_openea.py -- name embeddings for a real large benchmark (OpenEA 100K), as input to compare_assign.py.

For every test pair of one OpenEA dataset the entity names are taken from the URIs
(http://dbpedia.org/resource/Victor_Hugo -> "Victor Hugo"), encoded with a multilingual sentence encoder
(LaBSE by default, as EIEA uses for DBP15K), L2-normalised and saved so that row i of e1.npy and row i of
e2.npy are a gold pair. compare_assign.py --emb_dir then scores them as S = (1 + cos) / 2.

Input layout (the OpenEA v1.1 release, e.g. OpenEA_dataset_v1.1/EN_FR_100K_V1/):
    ent_links                     all aligned URI pairs (tab separated)
    721_5fold/1/test_links        the test pairs of fold 1 (70% of the pairs)
Use OpenEA v1.1 (figshare article 19258760, version 2): in the v2.0 release the DBpedia and YAGO URIs are
encoded to remove the name bias, so they carry no names; the script stops if it finds (almost) no identical
names. V1 and V2 are the sparse and the dense variant of each dataset; we use V1. Wikidata URIs (D_W) are
Q-numbers and carry no name, so D_W is not supported.

Example
    pip install sentence-transformers
    python embed_openea.py --dataset_dir ../data/OpenEA_dataset_v1.1/EN_FR_100K_V1 --fold 1 \
        --out_dir ../data/OpenEA_emb/EN_FR_100K_V1 --model sentence-transformers/LaBSE --device cuda:0
Download LaBSE once with get_labse.py (into ../models/LaBSE) and pass that folder to --model; the script stops if
the folder does not load as the LaBSE pipeline (Transformer, CLS pooling, Dense, Normalize).
"""

import argparse
import json
import os
import time
from urllib.parse import unquote

import numpy as np


def uri_name(uri):
    tail = uri.rstrip("/").rsplit("/", 1)[-1]
    if tail.startswith("Q") and tail[1:].isdigit():
        raise ValueError(f"{uri} is a Wikidata id without a name; D_W datasets are not supported")
    return unquote(tail).replace("_", " ").strip()


def read_pairs(path):
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0] and parts[1]:
                pairs.append((parts[0], parts[1]))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", required=True)
    ap.add_argument("--fold", default="1")
    ap.add_argument("--split", default="test_links", help="test_links (default) or ent_links for every pair")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", default="sentence-transformers/LaBSE")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--allow_no_names", action="store_true", help="continue even if the URIs carry no names")
    args = ap.parse_args()

    path = (os.path.join(args.dataset_dir, "ent_links") if args.split == "ent_links"
            else os.path.join(args.dataset_dir, "721_5fold", str(args.fold), args.split))
    pairs = read_pairs(path)
    if not pairs:
        raise SystemExit(f"no pairs read from {path}")
    names1 = [uri_name(a) for a, _ in pairs]
    names2 = [uri_name(b) for _, b in pairs]
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "names.tsv"), "w", encoding="utf-8") as f:
        for (a, b), x, y in zip(pairs, names1, names2):
            f.write(f"{a}\t{b}\t{x}\t{y}\n")
    identical = float(np.mean([x.lower() == y.lower() for x, y in zip(names1, names2)]))
    print(f"{len(pairs)} pairs from {path}; identical names (case-insensitive): {identical:.4f}")
    for x, y in list(zip(names1, names2))[:3]:
        print(f"  example: {x!r}  <->  {y!r}")
    if identical < 0.01 and not args.allow_no_names:
        raise SystemExit("STOP: (almost) no identical names, so these URIs carry no entity names. This is what the "
                         "OpenEA v2.0 release looks like (DBpedia and YAGO URIs are encoded). Use the v1.1 release "
                         "(figshare article 19258760, version 2), or pass --allow_no_names to continue anyway.")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.model, device=args.device)
    if "labse" in args.model.lower() and [type(m).__name__ for m in model] != ["Transformer", "Pooling", "Dense",
                                                                              "Normalize"]:
        raise SystemExit(f"STOP: {args.model} did not load as the LaBSE pipeline ({[type(m).__name__ for m in model]}); "
                         "run get_labse.py to download and check the model folder.")
    t0 = time.time()
    enc = lambda xs: model.encode(xs, batch_size=args.batch_size, convert_to_numpy=True,
                                  normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
    e1, e2 = enc(names1), enc(names2)
    np.save(os.path.join(args.out_dir, "e1.npy"), e1)
    np.save(os.path.join(args.out_dir, "e2.npy"), e2)
    meta = {"dataset_dir": os.path.abspath(args.dataset_dir), "pairs_file": os.path.abspath(path),
            "n_pairs": len(pairs), "dim": int(e1.shape[1]), "model": args.model,
            "identical_name_share": identical, "encode_s": round(time.time() - t0, 1)}
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
