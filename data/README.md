# Data

Large files are not tracked by git (see `.gitignore`); put them here as follows.

## MMKG with EIEA's score matrices

The splits and correlation matrices released with EIEA (download: [Google Drive](https://drive.google.com/drive/folders/1wfErYdAV93yxPtPHqkGanbmb_Ztv-LRU?usp=drive_link); original datasets: [MMKB](https://github.com/mniepert/mmkb), [MCLEA](https://github.com/lzxlin/mclea)):

```text
data/
├── MMEA-data/seed{0.2,0.5,0.8}/{FB15K-DB15K,FB15K-YAGO15K}/   triples_1, triples_2, sup_ent_ids, dev_ent_ids, ...
└── ECS_results/seed{0.2,0.5,0.8}/{FB15K-DB15K,FB15K-YAGO15K}/ name.npy, Attr1.npy, Vis.npy
```

The test pairs are `dev_ent_ids`; row i and column i of every correlation matrix follow its order, so the gold pairs lie on the diagonal. For Step 1 (docs/REPRODUCE.md), EIEA needs the same two folders in `EIEA/data`.

The visual matrices (`Vis.npy`) do not cover every split, and two files are corrupted; `src/recover_vis.py` recovers the one that repeats a block. The experiments of the paper leave the visual modality out.

## OpenEA 100K, release v1.1

Download v1.1 (not v2.0, whose URIs carry no names) from the links in the [OpenEA repository](https://github.com/nju-websoft/OpenEA), and unzip it so that this file exists:

```text
data/OpenEA_dataset_v1.1/EN_FR_100K_V1/721_5fold/1/test_links
```

`src/embed_openea.py` writes the LaBSE embeddings of the test pairs to `data/OpenEA_emb/<dataset>/` (`e1.npy`, `e2.npy`, `meta.json`).

## Other folders

`FBDB15K/`, `FBYG15K/`, `MMEA_name/`, `DBP15K/` and `OpenEA/` (15K datasets) come from the earlier version of this repository and are not used in the current experiments.

## Synthetic graphs

Generated on the fly from a fixed seed (`--synthetic N --noise 2.25 --seed 0`); nothing to download.
