@echo off
REM Step 3: run from sparseeiea\src. Set TAU and K to the values chosen on the development split (Step 2).
set TAU=0.005
set K=200
set DUMP=..\..\EIEA\dump
for %%D in (FB_DB FB_YAGO) do (
  for %%R in (0.2 0.5 0.8) do (
    for %%S in (withname noname) do (
      python compare_assign.py run --matrix %DUMP%\%%D_%%R_%%S\final.npy --tag %%D_%%R_%%S --modes greedy csls hungarian dense_sinkhorn partition_sinkhorn sparse_sinkhorn --supports row union --k_values %K% --part_sizes 1000 5000 --tau %TAU% --max_iters 5000 --device cuda:0 --timeout_s 10800
    )
  )
)
echo done
