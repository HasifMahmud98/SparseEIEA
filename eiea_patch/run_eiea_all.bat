@echo off
setlocal EnableDelayedExpansion
REM Step 1: run from EIEA\src after copying the patched run_0.2.py and check_eiea_setup.py there.
REM withname = structure + name + attribute; noname = structure + attribute. Visual is left out everywhere.
REM Stops at the first failed run and prints the end of its log.
python check_eiea_setup.py
if errorlevel 1 (
  echo Fix the problems listed above, then run this file again.
  exit /b 1
)
if not exist ..\dump mkdir ..\dump
for %%D in (FB_DB FB_YAGO) do (
  for %%R in (0.2 0.5 0.8) do (
    for %%S in (withname noname) do (
      if exist ..\dump\%%D_%%R_%%S\done.txt (
        echo === %%D %%R %%S already done, skipped ===
      ) else (
      echo === %%D %%R %%S   started !time! ===
      if "%%S"=="withname" (set EIEA_EXCLUDE=V) else (set EIEA_EXCLUDE=V,N)
      set EIEA_DUMP_DIR=..\dump\%%D_%%R_%%S
      python run_0.2.py %%D %%R > ..\dump\log_%%D_%%R_%%S.txt 2>&1
      if errorlevel 1 (
        echo FAILED: %%D %%R %%S - EIEA stopped with an error. Last lines of ..\dump\log_%%D_%%R_%%S.txt:
        powershell -NoProfile -Command "Get-Content '..\dump\log_%%D_%%R_%%S.txt' -Tail 30"
        exit /b 1
      )
      if not exist ..\dump\%%D_%%R_%%S\final.npy (
        echo FAILED: %%D %%R %%S - no final.npy. Last lines of ..\dump\log_%%D_%%R_%%S.txt:
        powershell -NoProfile -Command "Get-Content '..\dump\log_%%D_%%R_%%S.txt' -Tail 30"
        exit /b 1
      )
      echo finished> ..\dump\%%D_%%R_%%S\done.txt
      echo     finished !time!, saved ..\dump\%%D_%%R_%%S\final.npy
      )
    )
  )
)
set EIEA_EXCLUDE=
set EIEA_DUMP_DIR=
echo All 12 runs done.
