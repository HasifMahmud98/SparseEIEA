#!/usr/bin/env bash
# Step 3: Table II on all 12 EIEA score matrices. Run from sparseeiea/src.
# tau and k were chosen on the development split FB_YAGO 0.5 on 24 Nov 2026 (docs/REPRODUCE.md, Step 2):
#   w/ Name: tau = 0.01; w/o Name: tau = 0.02; frozen k = 50 in both settings.
# SparseEIEA and row top-k also run at k = 100, 200, 500, 1000 for the figure on the effect of k.
# A matrix whose result file already exists is skipped, so the script can be restarted after an interruption.
set -e
DUMP=../../EIEA/dump; OUT=../results/compare
COMMON="--modes greedy csls hungarian dense_sinkhorn partition_sinkhorn sparse_sinkhorn --supports row union \
  --k_values 50 100 200 500 1000 --part_sizes 1000 5000 --max_iters 5000 --device cuda:0 --timeout_s 10800"
for D in FB_DB FB_YAGO; do for R in 0.2 0.5 0.8; do for S in withname noname; do
  if [ "$S" = withname ]; then TAU=0.01; else TAU=0.02; fi
  if ls $OUT/compare_${D}_${R}_${S}_2*.json >/dev/null 2>&1; then echo "skip ${D}_${R}_${S}: already done"; continue; fi
  echo "[$(date +%T)] ${D}_${R}_${S}"
  python compare_assign.py run --matrix $DUMP/${D}_${R}_${S}/final.npy --tag ${D}_${R}_${S} --tau $TAU $COMMON
done; done; done
echo "ALL 12 MATRICES DONE. Now run collect_results.py (docs/REPRODUCE.md, Step 6)."
