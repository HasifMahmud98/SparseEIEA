@echo off
setlocal enabledelayedexpansion
REM Step 3c (about 1 minute): Hungarian alone on the 12 EIEA matrices, with the memory-saving code (one float64 matrix)
REM (one float64 N x N matrix instead of about 2.5 times that). The assignment is the same as in Step 3; only the
REM memory and time columns of Table II change. Results go to compare_<split>_<setting>_hung_*.json. Run from SparseEIEA\src.
set DUMP=..\..\EIEA\dump
set OUT=..\results\compare
for %%D in (FB_DB FB_YAGO) do (
  for %%R in (0.2 0.5 0.8) do (
    for %%S in (withname noname) do (
      if exist %OUT%\compare_%%D_%%R_%%S_hung_2*.json (
        echo skip %%D_%%R_%%S: already done
      ) else (
        echo [!time!] %%D_%%R_%%S
        python compare_assign.py run --matrix %DUMP%\%%D_%%R_%%S\final.npy --tag %%D_%%R_%%S_hung --modes hungarian --device cuda:0
        if errorlevel 1 goto failed
      )
    )
  )
)
echo [!time!] STEP 3c DONE.
python collect_results.py
echo Results packed in ..\share.zip (optional; the result files are in ..\results\compare)
goto :eof
:failed
echo STOPPED (see the message above).
exit /b 1
