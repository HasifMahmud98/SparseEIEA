#!/usr/bin/env bash
# Step 1: run from EIEA/src after copying the patched run_0.2.py and check_eiea_setup.py there.
python check_eiea_setup.py || { echo "Fix the problems listed above, then run again."; exit 1; }
mkdir -p ../dump
for D in FB_DB FB_YAGO; do for R in 0.2 0.5 0.8; do for S in withname noname; do
  if [ "$S" = withname ]; then EX=V; else EX=V,N; fi
  echo "=== $D $R $S   started $(date +%T) ==="
  EIEA_EXCLUDE=$EX EIEA_DUMP_DIR=../dump/${D}_${R}_${S} python run_0.2.py $D $R > ../dump/log_${D}_${R}_${S}.txt 2>&1 || { echo "FAILED: $D $R $S - EIEA stopped with an error:"; tail -n 30 ../dump/log_${D}_${R}_${S}.txt; exit 1; }
  if [ ! -f ../dump/${D}_${R}_${S}/final.npy ]; then
    echo "FAILED: $D $R $S - no final.npy. Last lines of the log:"; tail -n 30 ../dump/log_${D}_${R}_${S}.txt; exit 1
  fi
done; done; done
echo "All 12 runs done."
