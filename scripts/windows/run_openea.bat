@echo off
setlocal enabledelayedexpansion
REM Step 4: OpenEA 100K (V1), EN_FR and EN_DE, test pairs of fold 1 (about 70,000 per dataset). Run from SparseEIEA\src.
REM OPENEA must be the folder of the OpenEA v1.1 release that contains EN_FR_100K_V1 and EN_DE_100K_V1
REM (change it if you unzipped elsewhere). Not v2.0: its DBpedia URIs are encoded and carry no names.
set OPENEA=..\data\OpenEA_dataset_v1.1
set EMB=..\data\OpenEA_emb
set OUT=..\results\compare
python -c "import sentence_transformers" 2>nul
if errorlevel 1 (
  echo sentence-transformers cannot be imported in this environment. Install versions that work with PyTorch 2.4.1:
  echo   pip install "numpy==1.24.4" "transformers==4.46.3" "sentence-transformers==3.4.1" -i https://pypi.tuna.tsinghua.edu.cn/simple
  goto failed
)
REM LaBSE is downloaded once into MODEL (about 1.9 GB) and checked; get_labse.py tries hf-mirror.com, then
REM huggingface.co, and explains the browser download if neither works from Python.
set MODEL=..\models\LaBSE
echo [!time!] LaBSE model folder %MODEL%
python get_labse.py --out %MODEL%
if errorlevel 1 goto failed
REM tau = 0.01 and k = 50 are the frozen w/ Name values from the development split, reused without retuning;
REM k = 200 shows the memory-accuracy trade-off. Dense Sinkhorn and Hungarian do not fit at this size: they are
REM recorded as "not run: needs about ... GiB" with their estimated memory, without trying to allocate it.
for %%D in (EN_FR_100K_V1 EN_DE_100K_V1) do (
  if not exist %OPENEA%\%%D\721_5fold\1\test_links (
    echo CANNOT FIND %OPENEA%\%%D\721_5fold\1\test_links
    echo Edit the line "set OPENEA=..." at the top of this file so that it points to the unzipped OpenEA folder.
    goto failed
  )
  if exist %EMB%\%%D\e2.npy (
    echo skip embedding %%D: already done
  ) else (
    echo [!time!] embedding %%D with LaBSE
    python embed_openea.py --dataset_dir %OPENEA%\%%D --fold 1 --out_dir %EMB%\%%D --model %MODEL% --device cuda:0
    if errorlevel 1 goto failed
  )
  if exist %OUT%\compare_%%D_2*.json (
    echo skip comparison %%D: already done
  ) else (
    echo [!time!] comparison on %%D
    python compare_assign.py run --emb_dir %EMB%\%%D --modes greedy csls partition_sinkhorn sparse_sinkhorn dense_sinkhorn hungarian --supports row union --k_values 50 200 --part_sizes 1000 5000 --tau 0.01 --max_iters 5000 --device cuda:0 --timeout_s 10800
    if errorlevel 1 goto failed
  )
)
echo [!time!] BOTH DATASETS DONE.
python collect_results.py
echo Results packed in ..\share.zip (optional; the result files are in ..\results\compare)
goto :eof
:failed
echo STOPPED (see the message above).
exit /b 1
