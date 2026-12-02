@echo off
setlocal enabledelayedexpansion
REM Step 4b (optional, about 30-40 minutes): on the two OpenEA 100K datasets of Step 4, run from SparseEIEA\src
REM   1. the matching test of SparseEIEA for row and union candidates at k = 50, 200, 500 and 1000 (a few minutes);
REM   2. SparseEIEA (union) at k = 500 and 1000. Dense Sinkhorn cannot run at N = 70,000, so the curve of Hits@1
REM      over k is what shows how much accuracy remains above the frozen k = 50.
REM Uses the embeddings saved by run_openea.bat. Results go to separate files (<dataset>_support, <dataset>_ksweep),
REM so the Step 4 results stay as they are. Please leave the PC alone while it runs (time is measured).
set EMB=..\data\OpenEA_emb
set OUT=..\results\compare
for %%D in (EN_FR_100K_V1 EN_DE_100K_V1) do (
  if not exist %EMB%\%%D\e2.npy (
    echo CANNOT FIND %EMB%\%%D\e2.npy - run run_openea.bat first.
    goto failed
  )
  if exist %OUT%\compare_%%D_support_2*.json (
    echo skip matching test %%D: already done
  ) else (
    echo [!time!] matching test on %%D
    python compare_assign.py run --emb_dir %EMB%\%%D --tag %%D_support --modes support_check --supports row union --k_values 50 200 500 1000 --device cuda:0
    if errorlevel 1 goto failed
  )
  if exist %OUT%\compare_%%D_ksweep_2*.json (
    echo skip k sweep %%D: already done
  ) else (
    echo [!time!] SparseEIEA at k = 500 and 1000 on %%D
    python compare_assign.py run --emb_dir %EMB%\%%D --tag %%D_ksweep --modes sparse_sinkhorn --supports union --k_values 500 1000 --tau 0.01 --max_iters 5000 --device cuda:0 --timeout_s 10800
    if errorlevel 1 goto failed
  )
)
echo [!time!] STEP 4b DONE.
python collect_results.py
echo Results packed in ..\share.zip (optional; the result files are in ..\results\compare)
goto :eof
:failed
echo STOPPED (see the message above).
exit /b 1
