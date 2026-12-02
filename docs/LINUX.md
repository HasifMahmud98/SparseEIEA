# Running on Linux (Step 5: synthetic scaling)

Step 5 needs no data: the synthetic graphs are generated from a fixed seed. It needs only `src/` and `scripts/linux/run_step5.sh` from this repository.

## 1. Get the code

```bash
git clone https://github.com/HasifMahmud98/SparseEIEA.git
cd SparseEIEA
```

## 2. Python environment (once, about 10 minutes)

Check the GPU and its driver first with `nvidia-smi`; note the GPU index you may use, its memory and the "CUDA Version" in the top right.

With conda (if conda is missing, install Miniconda in your home folder; no root needed):

```bash
conda create -n sparseeiea -c conda-forge --override-channels python=3.10 -y
conda activate sparseeiea
pip install numpy==1.24.4 scipy==1.10.1 psutil==6.0.0 torch==2.4.1
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line must print `True` and the GPU name.

- `-c conda-forge --override-channels` matters on older systems: Anaconda's default channel now builds for glibc 2.28 or newer, and on Ubuntu 18.04 (glibc 2.27; check with `ldd --version`) its Python stops with `GLIBC_2.28' not found`. conda-forge builds run on glibc 2.17 and newer, and so do the wheels of PyTorch 2.4.1, NumPy 1.24.4 and SciPy 1.10.1.
- `torch==2.4.1` from PyPI is the CUDA 12.1 build; it needs a driver that shows CUDA Version 12.0 or higher. With an 11.x driver: `pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118`.
- In mainland China, mirrors help: `-c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge --override-channels` for conda and `-i https://pypi.tuna.tsinghua.edu.cn/simple` for pip.

## 3. Run (about 3 hours on an RTX A5000)

Use `tmux`, so that the run continues after you log out:

```bash
tmux new -s step5
conda activate sparseeiea
cd SparseEIEA
bash scripts/linux/run_step5.sh
```

Detach with `Ctrl-b` then `d`; reattach with `tmux attach -t step5`. Without tmux: `nohup bash scripts/linux/run_step5.sh > step5.out 2>&1 &` and `tail -f results/step5_console.log`.

The script:

1. stops if another copy of the script is already running on the machine;
2. writes the CPU, RAM, GPU, driver and package versions to `results/compare/logs/hardware_<host>_<time>.txt`, and stops if PyTorch cannot see the GPU;
3. waits while other programs hold more than 1 GB of the GPU, checking every 5 minutes (also before each size), because another job changes the time and memory numbers and decides where dense Sinkhorn runs out of memory;
4. runs the self-test (must end with `SELFTEST PASSED`);
5. runs the eight sizes (10,000 to 1,000,000 entities; noise 2.25, τ = 0.005, SparseEIEA at k = 50 and 200, partitioned Sinkhorn with batches of 5,000), each method in a fresh process;
6. packs the results into `share_step5.zip`.

Each process first loads the GPU libraries (one small matrix product) and only then takes its memory baseline (`--warmup_libs`). On Linux these libraries add about 1.7 GB of resident memory to every process whatever the method; the amount is recorded as `cpu_libs_mb` and is not counted in the CPU growth.

Per size it runs greedy ranking, CSLS, partitioned Sinkhorn and SparseEIEA, plus dense Sinkhorn until it first runs out of GPU memory, and Hungarian up to 50,000 entities when `MemAvailable` allows one float64 N × N matrix (about 7 GiB at 30,000 and 19 GiB at 50,000 entities). Each size ends with `Saved: .../compare_synthetic_n<N>_d128_noise2.25_<stamp>.json`; sizes with a result file are skipped when the script is started again.

Options, set in front of the command:

```bash
GPU=1 bash scripts/linux/run_step5.sh                  # GPU index from nvidia-smi (default 0)
SIZES="100000 200000" bash scripts/linux/run_step5.sh  # only some sizes
HUNG_MAX=100000 bash scripts/linux/run_step5.sh        # Hungarian also at 100,000 entities (needs about 86 GiB of free RAM)
ALLOW_BUSY_GPU=1 bash scripts/linux/run_step5.sh       # do not wait for a free GPU (time and memory then distorted)
NOISE=2.5 bash scripts/linux/run_step5.sh              # another noise level (default 2.25)
```

## 4. Keep in mind

- Use the machine alone while it runs, and start the script only once: other jobs on the same GPU or CPU, or a second copy of the script, change the time and memory numbers.
- Linux does not move GPU memory into RAM. On Windows, dense Sinkhorn at 30,000 entities finished only because the driver moved 6.2 GB into host memory; on Linux it stops with `OOM (GPU)` as soon as the GPU is full.
- Sanity check: Hits@1 does not depend on the machine. At 10,000 entities it should be exactly dense 92.01, SparseEIEA 91.98 (k = 50) and 92.01 (k = 200), as in the earlier Windows runs; the first lab run at noise 2.5 matched the Windows run at that noise to the last digit.

## 5. If something goes wrong

| Message | Fix |
|---|---|
| `STOP: a package is missing or PyTorch cannot see the GPU` | `conda activate sparseeiea`; check section 2 and the hardware file named in the message |
| `WAITING: other programs hold ... MiB of GPU 0` | another job is on the GPU; the script continues by itself when it ends. Ask its owner, or pick a free GPU with `GPU=<index>` |
| `STOP: run_step5.sh is already running` | a copy is already running (check `tmux ls`); do not start a second one |
| `STOP: self-test failed` | read `results/selftest.log` |
| a line ends with `crashed (...)` | that run failed but the script continues; read its log in `results/compare/logs/` |
| `Hungarian left out: needs about ... GiB of RAM` | expected with little free RAM |
| `libc.so.6: version 'GLIBC_2.28' not found` | remove the environment and create it again from conda-forge (section 2) |
