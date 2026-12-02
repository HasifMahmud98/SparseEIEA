@echo off
setlocal enabledelayedexpansion
REM Step 3: Table II on all 12 EIEA score matrices. Run from SparseEIEA\src.
REM tau and k were chosen on the development split FB_YAGO 0.5 on 24 Nov 2026 (docs/REPRODUCE.md, Step 2):
REM   w/ Name: tau = 0.01; w/o Name: tau = 0.02; frozen k = 50 in both settings.
REM SparseEIEA and row top-k also run at k = 100, 200, 500, 1000 for the figure on the effect of k.
REM A matrix whose result file already exists is skipped, so the batch can be restarted after an interruption.
set TAU_WITHNAME=0.01
set TAU_NONAME=0.02
set K_VALUES=50 100 200 500 1000
set DUMP=..\..\EIEA\dump
set OUT=..\results\compare
set COMMON=--modes greedy csls hungarian dense_sinkhorn partition_sinkhorn sparse_sinkhorn --supports row union --k_values %K_VALUES% --part_sizes 1000 5000 --max_iters 5000 --device cuda:0 --timeout_s 10800
for %%D in (FB_DB FB_YAGO) do (
  for %%R in (0.2 0.5 0.8) do (
    if exist %OUT%\compare_%%D_%%R_withname_2*.json (
      echo skip %%D_%%R_withname: already done
    ) else (
      echo [!time!] %%D_%%R_withname
      python compare_assign.py run --matrix %DUMP%\%%D_%%R_withname\final.npy --tag %%D_%%R_withname --tau %TAU_WITHNAME% %COMMON%
      if errorlevel 1 goto failed
    )
    if exist %OUT%\compare_%%D_%%R_noname_2*.json (
      echo skip %%D_%%R_noname: already done
    ) else (
      echo [!time!] %%D_%%R_noname
      python compare_assign.py run --matrix %DUMP%\%%D_%%R_noname\final.npy --tag %%D_%%R_noname --tau %TAU_NONAME% %COMMON%
      if errorlevel 1 goto failed
    )
  )
)
echo ALL 12 MATRICES DONE. Now run collect_results.py (docs/REPRODUCE.md, Step 6).
goto :eof
:failed
echo STOPPED: compare_assign.py exited with an error (see the message above).
exit /b 1
