@echo off
REM Quick test (about 8 minutes): 10 epochs on the smallest split. It passes the first evaluation (epoch 4),
REM the first pseudo-label step (epoch 9) and saving final.npy. Run from EIEA\src before run_eiea_all.bat.
python check_eiea_setup.py
if errorlevel 1 exit /b 1
if not exist ..\dump mkdir ..\dump
set EIEA_EPOCHS=10
set EIEA_EXCLUDE=V,N
set EIEA_DUMP_DIR=..\dump\quicktest_FB_YAGO_0.8_noname
echo === quick test started %time% ===
python run_0.2.py FB_YAGO 0.8 > ..\dump\log_quicktest.txt 2>&1
set RC=%errorlevel%
set EIEA_EPOCHS=
set EIEA_EXCLUDE=
set EIEA_DUMP_DIR=
if not "%RC%"=="0" goto failed
if not exist ..\dump\quicktest_FB_YAGO_0.8_noname\final.npy goto failed
REM the pseudo-label step must have finished too (EIEA prints this line after it)
findstr /C:"increase pseudo pair" ..\dump\log_quicktest.txt >nul || goto failed
goto passed
:failed
(
  echo QUICK TEST FAILED. Last lines of ..\dump\log_quicktest.txt:
  powershell -NoProfile -Command "Get-Content '..\dump\log_quicktest.txt' -Tail 30"
  exit /b 1
)
:passed
echo QUICK TEST PASSED (finished %time%): final.npy and eval_log.json are in ..\dump\quicktest_FB_YAGO_0.8_noname
powershell -NoProfile -Command "Get-Content '..\dump\quicktest_FB_YAGO_0.8_noname\eval_log.json' -Tail 12"
