@echo off
setlocal enabledelayedexpansion
REM Step 3b: matching test of SparseEIEA on the 12 EIEA score matrices (no Sinkhorn). Run from SparseEIEA\src.
REM For row and union candidates at k = 50 ... 1000 it records empty columns, columns left unmatched by a
REM maximum bipartite matching (Hopcroft-Karp), and whether the matching is perfect. About 10 minutes in total.
set DUMP=..\..\EIEA\dump
set OUT=..\results\compare
for %%D in (FB_DB FB_YAGO) do (
  for %%R in (0.2 0.5 0.8) do (
    for %%S in (withname noname) do (
      if exist %OUT%\compare_%%D_%%R_%%S_support_2*.json (
        echo skip %%D_%%R_%%S: already done
      ) else (
        echo [!time!] %%D_%%R_%%S
        python compare_assign.py run --matrix %DUMP%\%%D_%%R_%%S\final.npy --tag %%D_%%R_%%S_support --modes support_check --supports row union --k_values 50 100 200 500 1000 --device cuda:0
        if errorlevel 1 goto failed
      )
    )
  )
)
echo ALL 12 MATCHING TESTS DONE. Now run collect_results.py (docs/REPRODUCE.md, Step 6).
goto :eof
:failed
echo STOPPED: compare_assign.py exited with an error (see the message above).
exit /b 1
