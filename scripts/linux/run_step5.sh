#!/usr/bin/env bash
# Step 5 on Linux: synthetic scaling (Table III) with every method, one size at a time.
# Run from the repository root:   bash scripts/linux/run_step5.sh
# Optional settings (environment variables):
#   GPU=1 bash scripts/linux/run_step5.sh            use GPU number 1 (index as in nvidia-smi; default 0)
#   SIZES="10000 20000" bash ...       run only these sizes (default: the eight sizes of Table III)
#   HUNG_MAX=50000                     largest N for the Hungarian method (default 50000; it also needs the RAM)
#   ALLOW_BUSY_GPU=1                   run even while other programs hold more than 1 GB of the GPU (results distorted)
#   NOISE=2.25                         noise of the synthetic graphs (default 2.25, the value of the current Table III;
#                                      it gives dense Hits@1 92.01 at 10,000 entities)
# Re-running the script skips every size that already has a result file, so it can be restarted at any time.
set -u
set -o pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"   # repository root (this script is in scripts/linux)
cd "$HERE/src"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
PY="${PY:-$(command -v python || command -v python3)}"
SIZES="${SIZES:-10000 20000 30000 50000 100000 200000 500000 1000000}"
HUNG_MAX="${HUNG_MAX:-50000}"
NOISE="${NOISE:-2.25}"
OUT="$HERE/results/compare"
CONSOLE="$HERE/results/step5_console.log"
mkdir -p "$OUT/logs"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$CONSOLE"; }
export LC_ALL=C   # English output of lscpu and free in the hardware record

# ---- 0. only one run at a time: two runs share the GPU and the CPU, and also read each other's result files
exec 9>"$HERE/results/.step5.lock"
if ! flock -n 9; then
  echo "STOP: run_step5.sh is already running on this machine (see results/step5_console.log). Start it only once."
  exit 1
fi

# GPU memory held by other programs, in MiB (empty if nvidia-smi is missing)
gpu_used() { nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1; }
# Wait until other programs hold at most 1 GB of the GPU: another job changes time and memory, and decides
# where dense Sinkhorn runs out of memory. ALLOW_BUSY_GPU=1 skips the wait.
wait_for_free_gpu() {
  [ "${ALLOW_BUSY_GPU:-0}" = 1 ] && return
  command -v nvidia-smi >/dev/null || return
  local used; used=$(gpu_used); local said=0
  while [ -n "${used:-}" ] && [ "$used" -gt 1000 ]; do
    if [ $said = 0 ]; then
      log "WAITING: other programs hold $used MiB of GPU $CUDA_VISIBLE_DEVICES; checking again every 5 minutes."
      nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>/dev/null | tee -a "$CONSOLE"
      said=1
    fi
    sleep 300; used=$(gpu_used)
  done
  [ $said = 1 ] && log "GPU free again ($used MiB in use); continuing."
}

# ---- 1. record the machine (goes into the results zip; the paper must name this hardware for Table III)
HW="$OUT/logs/hardware_$(hostname)_$(date +%Y%m%d_%H%M%S).txt"
{
  echo "# host";   hostname; uname -a; cat /etc/os-release 2>/dev/null | head -3
  echo; echo "# CPU"; lscpu 2>/dev/null | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket|MHz|L3"
  echo; echo "# RAM"; free -g
  echo; echo "# GPU"; nvidia-smi 2>&1
  echo; echo "# CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  echo; echo "# Python packages"
  "$PY" - <<'EOF'
import sys
print("python", sys.version.split()[0])
for name in ("numpy", "scipy", "torch"):
    try:
        m = __import__(name)
        print(name, m.__version__)
    except Exception as e:
        print(name, "MISSING:", e)
try:
    import torch
    print("torch cuda", torch.version.cuda, "| cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print("gpu used:", p.name, f"{p.total_memory / 2**30:.1f} GiB")
except Exception:
    pass
EOF
} > "$HW" 2>&1
log "Hardware recorded in $HW"
grep -E "gpu used|cuda available|MISSING" "$HW" | tee -a "$CONSOLE"
if grep -q "MISSING" "$HW" || ! grep -q "cuda available: True" "$HW"; then
  log "STOP: a package is missing or PyTorch cannot see the GPU (see README_LINUX.md, section 2)."
  exit 1
fi
wait_for_free_gpu

# ---- 2. self-test (about 1 minute)
log "Self-test"
"$PY" compare_assign.py selftest --device cuda:0 > "$HERE/results/selftest.log" 2>&1
cat "$HERE/results/selftest.log" | tee -a "$CONSOLE"
if ! grep -q "SELFTEST PASSED" "$HERE/results/selftest.log"; then
  log "STOP: self-test failed; send results/step5_console.log"
  exit 1
fi

# ---- 3. one size at a time
dense_on=1      # dense Sinkhorn runs until it first runs out of GPU memory
hung_on=1       # Hungarian runs while the RAM allows and it has not timed out
for N in $SIZES; do
  if ls "$OUT"/compare_synthetic_n${N}_d128_noise${NOISE}_2*.json >/dev/null 2>&1; then
    log "skip N=$N: result file already there"
    f=$(ls "$OUT"/compare_synthetic_n${N}_d128_noise${NOISE}_2*.json | tail -1)
  else
    wait_for_free_gpu
    log "GPU $CUDA_VISIBLE_DEVICES before N=$N: $(gpu_used) MiB in use"
    MODES="greedy csls partition_sinkhorn sparse_sinkhorn"
    [ "$dense_on" = 1 ] && MODES="$MODES dense_sinkhorn"
    if [ "$hung_on" = 1 ] && [ "$N" -le "$HUNG_MAX" ]; then
      AVAIL_KB=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
      NEED_KB=$(( N * N * 8 / 1024 * 115 / 100 ))           # float64 N x N matrix plus 15%
      if [ "$NEED_KB" -lt "$AVAIL_KB" ]; then
        MODES="$MODES hungarian"
      else
        log "N=$N: Hungarian left out: needs about $((NEED_KB / 1048576)) GiB of RAM, $((AVAIL_KB / 1048576)) GiB available"
      fi
    fi
    if [ "$N" -le 50000 ]; then TO=10800; else TO=21600; fi
    log "N=$N, noise $NOISE: $MODES (timeout per run ${TO} s)"
    "$PY" compare_assign.py run --synthetic "$N" --noise "$NOISE" --modes $MODES --supports union --k_values 50 200 \
        --part_sizes 5000 --tau 0.005 --max_iters 5000 --block_mb 512 --device cuda:0 --timeout_s "$TO" --warmup_libs \
        2>&1 | tee -a "$CONSOLE"
    if [ $? -ne 0 ]; then log "STOP: compare_assign.py exited with an error at N=$N"; exit 1; fi
    f=$(ls "$OUT"/compare_synthetic_n${N}_d128_noise${NOISE}_2*.json | tail -1)
  fi
  # after each size: stop dense after its first OOM, Hungarian after a timeout or OOM
  STATE=$("$PY" -c "
import json, sys
r = {x['mode']: x['status'] for x in json.load(open(sys.argv[1]))['results']}
print(int('dense_sinkhorn' in r and r['dense_sinkhorn'] != 'ok'), int('hungarian' in r and r['hungarian'] != 'ok'))
" "$f")
  set -- $STATE
  [ "$1" = 1 ] && { dense_on=0; log "dense Sinkhorn did not finish at N=$N; left out for larger N"; }
  [ "$2" = 1 ] && { hung_on=0;  log "Hungarian did not finish at N=$N; left out for larger N"; }
done

# ---- 4. pack the results
"$PY" collect_results.py --compare_dir "$OUT" --eiea_dump "$HERE/none" --out "$HERE/share_step5.zip" | tee -a "$CONSOLE"
log "ALL SIZES DONE. Results in $HERE/results/compare; packed copy: $HERE/share_step5.zip"
