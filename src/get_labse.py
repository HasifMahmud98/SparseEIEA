#!/usr/bin/env python
"""
get_labse.py -- downloads the LaBSE sentence encoder once into a local folder and checks it (Step 4).

    python get_labse.py                      download into ..\\models\\LaBSE (if needed) and check it
    python get_labse.py --out D:\\models\\LaBSE

It tries https://hf-mirror.com, then https://huggingface.co (or $HF_ENDPOINT first, if set), and fetches only the
files sentence-transformers needs (about 1.9 GB: configuration, tokenizer, the BERT weights, 1_Pooling, 2_Dense),
not the TensorFlow, Flax or ONNX copies in the repository. If the folder is already complete, nothing is
downloaded. The check loads the model from the folder and verifies that it is the real LaBSE pipeline
(Transformer -> CLS pooling -> Dense -> Normalize, 768 dimensions): when modules.json is missing,
sentence-transformers silently builds a different model with mean pooling, which would give wrong embeddings.

If no endpoint works from Python, download the same files in a browser (see the message printed at the end) into
the --out folder, keeping the subfolders 1_Pooling and 2_Dense, and run this script again to check them.
"""
import argparse
import os
import sys

REPO = "sentence-transformers/LaBSE"
HERE = os.path.dirname(os.path.abspath(__file__))
SMALL = ["config.json", "config_sentence_transformers.json", "modules.json", "sentence_bert_config.json",
         "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
         "1_Pooling/config.json", "2_Dense/config.json"]
REQUIRED = ["config.json", "modules.json", "vocab.txt", "1_Pooling/config.json", "2_Dense/config.json"]
WEIGHTS = ("model.safetensors", "pytorch_model.bin")


def files_to_get(repo_files):
    missing = [f for f in REQUIRED if f not in repo_files]
    if missing:
        raise RuntimeError(f"unexpected repository layout, missing {missing}")
    want = [f for f in SMALL if f in repo_files]
    for folder in ("", "2_Dense/"):
        weight = next((folder + w for w in WEIGHTS if folder + w in repo_files), None)
        if weight is None:
            raise RuntimeError(f"no weight file in {folder or 'the main folder'}")
        want.append(weight)
    return want


def complete(out):
    has = lambda f: os.path.isfile(os.path.join(out, f))
    return (all(has(f) for f in REQUIRED) and any(has(w) for w in WEIGHTS)
            and any(has("2_Dense/" + w) for w in WEIGHTS))


def download(out, endpoints):
    from huggingface_hub import HfApi, hf_hub_download
    for ep in endpoints:
        print(f"trying {ep} ...", flush=True)
        try:
            want = files_to_get(set(HfApi(endpoint=ep).list_repo_files(REPO)))
            for f in want:
                print(f"  {f}", flush=True)
                hf_hub_download(REPO, f, local_dir=out, endpoint=ep)
            return True
        except Exception as e:                              # report and try the next endpoint
            first = (str(e).strip().splitlines() or [""])[0][:220]
            print(f"  failed: {type(e).__name__}: {first}", flush=True)
    return False


def check(out):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(out, device="cpu")
    names = [type(m).__name__ for m in model]
    pooling = model[1].get_config_dict() if len(model) > 1 and hasattr(model[1], "get_config_dict") else {}
    ok_arch = names == ["Transformer", "Pooling", "Dense", "Normalize"] and pooling.get("pooling_mode_cls_token")
    e = model.encode(["Boys (The Shirelles song)", "Boys (chanson des Shirelles)", "Matthew Gotrel"],
                     normalize_embeddings=True)
    related, unrelated = float(e[0] @ e[1]), float(e[0] @ e[2])
    print(f"modules: {names}; dimension {e.shape[1]}; similarity of a translated title {related:.3f}, "
          f"of an unrelated name {unrelated:.3f}")
    if not ok_arch or e.shape[1] != 768 or not related > unrelated:
        raise SystemExit("CHECK FAILED: this folder is not the complete LaBSE model (see the line above); "
                         "make sure modules.json, 1_Pooling and 2_Dense are in it.")
    print(f"LABSE READY: {os.path.abspath(out)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.normpath(os.path.join(HERE, "..", "models", "LaBSE")))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if complete(args.out):
        print(f"LaBSE already in {args.out}; checking it")
    else:
        endpoints = [os.environ.get("HF_ENDPOINT"), "https://hf-mirror.com", "https://huggingface.co"]
        endpoints = list(dict.fromkeys(e.rstrip("/") for e in endpoints if e))
        if not download(args.out, endpoints) or not complete(args.out):
            print(f"""
DOWNLOAD FAILED from every endpoint. Download the files in a browser instead, from
  https://hf-mirror.com/sentence-transformers/LaBSE/tree/main   (or huggingface.co, if you can open it)
into {os.path.abspath(args.out)}, keeping the two subfolders:
  the small files of the main folder that exist there among {', '.join(f for f in SMALL if '/' not in f)}
  (config.json, modules.json and vocab.txt are essential; a missing tokenizer.json is fine)
  the weight file of the main folder: model.safetensors or pytorch_model.bin (about 1.9 GB; one is enough)
  1_Pooling\\config.json
  2_Dense\\config.json and the weight file of 2_Dense (model.safetensors or pytorch_model.bin)
(skip tf_model.h5, flax_model.msgpack and the onnx and openvino folders). Then run this script again to check them.""")
            sys.exit(1)
    check(args.out)


if __name__ == "__main__":
    main()
