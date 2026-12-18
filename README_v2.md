> Written by Claude Sonnet 5.5, human-verified by akb.

# Reproducing the pinned-shared-memory dataloader experiments

Instruction manual. It covers how to set up, build the dataset, and run the control vs. experiment comparison
(stock PyTorch `DataLoader` vs. `CudaDataLoader`), and it says plainly what is known, assumed or still missing.
The original write-up is [Reducing-CPU-bottlenecks-using-Pytorch-and-CUDA.pdf](Reducing-CPU-bottlenecks-using-Pytorch-and-CUDA.pdf).
Reproducing means reproducing the *process*, not identical numbers: the hardware, dataset and torch version differ from the original runs.

Status of this checkout (2026-12-18): setup, dataset build and the pinned-buffer smoke test were run and pass.
`ctrl.py` and `expt.py` run from the repo as they are, reading the Places365 cache from `data/` (section 4), on an RTX 5080.
Two runs were made, both with MobileNetV3-L, no code changes to `async_load/`, and the Places365 cache:
- batch 64, 4 workers, no profiler, 100 epochs each to completion (exit code 0): about 14,950 samples/s for `ctrl.py` and 38,200
  for `expt.py` (2.6x), after an epoch 0 that includes `torch.compile` (55 s for the control).
- batch 1024, 6 workers, `N_REPEATS=4`, each for 200 s with their profilers enabled: about 18,200 (`ctrl.py`) and 58,750
  (`expt.py`) samples/s (3.2x). At that time `ctrl.py` was still in `torch.profiler` mode and `expt.py` in nsys mode (both are in
  nsys mode now); both capture windows opened and closed, and a `.pt.trace.json.gz` was written for the main process.

Not apples-to-apples with the report (different GPU, CPU, dataset, worker count), but the direction matches. After the two scripts
were aligned, `ctrl.py` was run once through the repo's `ens.sh` and finished a capture cleanly (exit code 0); the matching
`expt.py` run was stopped early, so it is **not** verified in its final form. The sweep over batch sizes has **not** been run.

---

## 1. What is being compared

| | Control (`ctrl.py`) | Experiment (`expt.py`) |
|---|---|---|
| Loader | `torch.utils.data.DataLoader`, `pin_memory=True`, persistent workers | `async_load.loader.CudaDataLoader` |
| Copies per batch | 4: samples -> worker batch -> shared memory -> pinned memory -> GPU (3 host-to-host, 1 H2D) | 2: samples -> pinned-shared batch -> GPU (1 host-to-host, 1 H2D) |
| Who pins memory | a single pin-memory thread in the main process | nobody at run time: buffers are made once with `cudaHostRegister` on shared memory |
| H2D vs. compute | not overlapped in practice | separate transfer / compute CUDA streams, 2 GPU buffers (`n_cubufs=2`) |

Workload: **inference only**, dataset cached as preprocessed fp16 tensors (no JPEG decoding or dtype casting at run
time), model compiled with `torch.compile(mode="max-autotune")`. Models in the report: MobileNetV3-Large and
EfficientNet-B2 (torchvision, pretrained weights). The point of a small model is to make the dataloader the bottleneck.

Result reported in the PDF (images/sec, RTX 4090, ImageNet val), for reference when checking your own numbers:

| Batch | MobileNetV3-L default | MobileNetV3-L pinned-shared | EffNet-B2 default | EffNet-B2 pinned-shared |
|---:|---:|---:|---:|---:|
| 8 | 2800 | 17000 | 2675 | 9500 |
| 16 | 4000 | 34000 | 3900 | 12500 |
| 32 | 4800 | 42000 | 4700 | 13500 |
| 64 | 5500 | 44000 | 5600 | 12000 |
| 128 | 5800 | 38000 | 6100 | 10000 |
| 256 | 6400 | 29500 | 6400 | 8500 |
| 512 | 6500 | 26000 | 6600 | 8500 |
| 1024 | 6400 | 25500 | 6400 | 8500 |

Best-vs-best speed-up: about 6.75x (MobileNetV3-L) and 2x (EfficientNet-B2). Expect the *shape* (pinned-shared peaks at a
much smaller batch size, default loader plateaus around 6.5k img/s) rather than these exact figures.

## 2. Repository map

| Path | What it is |
|---|---|
| `async_load/loader.py` | `CudaDataLoader`, the main entry point |
| `async_load/utils/_pin_shr_mem.py` | `PinshBuffer`: shared-memory tensors pinned with `cudaHostRegister` (via `cuda.bindings`) |
| `async_load/h2d/` | H2D manager, per-worker buffer contexts, CUDA streams / events |
| `async_load/decoded_to_file/cached_vis_dset.py` | `CachedVisionDataset`: the on-disk tensor cache format |
| `async_load/utils/_prflrs.py` | One interface over nsys, `torch.profiler` and no profiling (`get_profiler`) |
| `ctrl.py`, `expt.py` | The two benchmark scripts. All settings are constants at the top of each file |
| `ens.sh` | `nsys profile` wrapper: `./ens.sh <script.py> <output name>` (section 7) |
| `download.sh` | Fetches and extracts the Places365 validation set into `data/places365/` |
| `make_cached_vis_dset.py` | Converts that set to the fp16 tensor cache |
| `libraries_needed.txt` | Pinned requirements (installed into `.venv/`) |
| `old/` | **Local only, git-ignored**: the earlier experiment folders, old shell scripts, and the original 32 nsys reports (see section 9) |

`data/` and `.venv/` are git-ignored too.

## 3. Setup

Used here: Ubuntu, Python 3.12.3, NVIDIA RTX 5080, driver 610.43.02 (CUDA 13.3), `nsys` 2026.1.3.

```bash
python3 -m venv .venv
.venv/bin/pip install -r libraries_needed.txt
```

This installs torch 2.9.1+cu130, torchvision 0.24.1+cu130, `cuda-bindings` 13.0.x, tqdm, numpy, pillow
(about 4.7 GB, mostly CUDA libraries).

Version notes:

- **Original environment** (from the report): Runpod, Docker image
  `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04-test`, RTX 4090 (24 GB), 12 vCPUs, 100 GB RAM,
  Ubuntu 22.04, Python 3.11, torch 2.8 (image build), CUDA 12.8, Nsight Systems 2025.3.1. The trace files also show the host
  was an AMD EPYC 7542, but the container only had 12 vCPUs, so worker counts never exceeded that.
- **Why torch 2.9.1 / cu130 here:** it is the oldest PyTorch build for CUDA 13.0, hence the closest to the original 2.8. Newer
  cu130 builds exist (up to 2.14.1) but the code was written against torch 2.5-2.8 and is untested on them.
- **Your system `nvcc` (13.3) is not used.** The torch wheel brings its own CUDA 13.0 runtime. An RTX 50-series card needs a
  torch build with CUDA 12.8+ (sm_120).
- **Keep `cuda-bindings` at the same CUDA major.minor as torch** (13.0 here; it is a second CUDA runtime in the same process).
  If you switch to a cu128 torch, use `cuda-bindings~=12.8`.
- The multiprocessing start method should be `spawn` (the report: "highly recommended"). `ctrl.py` / `expt.py` set it. The check in
  `loader.py` only builds a warning message and does not raise, so a wrong start method will not stop you.

Quick check that the environment is sane:

```bash
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
.venv/bin/python -c "
import torch
from async_load.utils._pin_shr_mem import PinshBuffer
b = PinshBuffer((8, 3, 224, 224), torch.float16)
print('pinned+shared:', b.pinsh_chunks[0].is_pinned(), b.pinsh_chunks[0].is_shared())"
```

`PinshBuffer` calls `torch.cuda.init()` itself if needed. Without that, `cudaHostRegister` goes through a separate runtime and
torch reports `is_pinned() == False`. The check at construction, `_check_is_pinsh_tensor`, fails loudly if pinning did not work.

## 4. Dataset

### What the original used

ImageNet-1k (ILSVRC 2012) **validation** set (50,000 images) from Hugging Face, preprocessed with torchvision's
inference recipe and cached (report section 2.2.1):

1. Decode JPEG to a 3-channel uint8 tensor
2. Reshape to (3, 256, 256)
3. Center-crop to (3, 224, 224)
4. Convert to float16 with scaling (0-255 -> 0-1)
5. Normalize
6. Write the tensor to storage

The cache lived at `/dsets/imagenet-1k-224x224_fp16/validation/`. It was shipped to the rented machines as a tarball from a
Google Drive link that is **now dead**, and the script that produced it was never kept. The raw ImageNet used on Runpod came
from a private bucket. The public route is the gated Hugging Face dataset `ILSVRC/imagenet-1k` (needs a login and accepting the terms).

### What this checkout uses: Places365 validation as a stand-in

Places365 val: 36,500 JPEGs at 256x256, 365 classes, 100 images per class. Same shapes and dtype as the original cache, so
the loader sees an identical workload. The MIT CSAIL links are alive.

```bash
./download.sh                               # ~600 MB download into data/places365/ ; resumable, safe to re-run
.venv/bin/python make_cached_vis_dset.py    # ~1 min, writes ~11 GB, then verifies every sample
```

Output: `data/places365-224x224_fp16/validation/` with `meta.csv` (`idx,dtype,shape,label`) and `tensors/<idx>.bin`
(36,500 files of 301,056 bytes = 3x224x224 fp16). `--limit N --cache-dir DIR` makes a small smoke-test cache. The script
refuses to overwrite an existing cache directory.

`download.sh` fetches only the val tar (525 MB) and the filelist tar (67 MB, holds the labels). Labels are in
`places365_val.txt` (`<name> <class idx>` per line). The 26 GB train tar is deliberately not downloaded. The test split has no labels.

Assumptions in the converter (the report does not give them): normalization uses the standard torchvision ImageNet
mean/std (0.485, 0.456, 0.406 / 0.229, 0.224, 0.225); the 256 resize is a no-op for Places images.

**Consequence:** the models are ImageNet-pretrained (1000 classes) but the labels are Places365 (365 classes), so the
`ACCURACY` printed by the scripts is meaningless here. Throughput and traces are unaffected. If you need real ImageNet, rebuild
the cache from `load_dataset("ILSVRC/imagenet-1k", split="validation")` with the same transform; `async_load/utils/_hf_img_dset_to_pt.py`
(`HFImageTorchDset`) wraps a Hugging Face dataset for `CachedVisionDataset.make_cached_dset`.

### Pointing the scripts at the cache

Both scripts build the path in one constant, `_CACHE_DIR`, near the top of the file: `data/places365-224x224_fp16/validation/`
next to the script, so it works from any working directory. The original hard-coded `/dsets/imagenet-1k-224x224_fp16/validation/`.
To use another cache (for example a real ImageNet one), edit `_CACHE_DIR` in both files; it must point at a directory
containing `meta.csv` and `tensors/`.

## 5. Configuring a run

Everything is a constant at the top of `ctrl.py` / `expt.py`. There is no CLI and no sweep script: each configuration was
produced by editing the constants and re-running.

| Constant | Meaning |
|---|---|
| `get_model()` | Swap the active `return models....` line. Traced models: `mobilenet_v3_large` (`IMAGENET1K_V2` weights) and `efficientnet_b2` (`IMAGENET1K_V1`); `mobilenet_v3_small` is also in the file |
| `COMPILER_ACTIVE` | `True` = `model.compile(fullgraph=True, dynamic=False, mode="max-autotune", backend="inductor")` |
| `BATCH_SIZE` | The sweep variable: 8, 16, 32, ... 1024 |
| `DLOADER_NUM_WRKRS` | Loader worker processes (original machine: at most 12 vCPUs) |
| `N_REPEATS` | Repeats the dataset so epochs are longer (`RepeatedDataset`) |
| `PROFILER_ACTIVE` | `False` for throughput runs |
| `PROFILER_MODE` | `"nsys"` or `"torch"` |
| `TORCH_PROFILE_WORKERS` | Also trace the worker processes with `torch.profiler`. Only valid with `PROFILER_MODE="torch"` (otherwise `ValueError`) |
| `WAIT_BATCHES`, `WARMUP_BATCHES`, `RECORD_BATCHES` | Profiler window, counted in batches over the whole run (across epochs) |

How the nsys window works (`async_load/utils/_prflrs.py`): after `WAIT + WARMUP` batches the script calls `cudaProfilerStart`,
and after `RECORD` more batches `cudaProfilerStop`. `nsys` waits for exactly that (`--capture-range=cudaProfilerApi`). Pick
`WAIT` large enough that `torch.compile` autotuning and cache warm-up are over, so you capture steady state.

**Keep the two files consistent.** `ctrl.py` and `expt.py` now have an identical configuration block (everything from
`get_model()` down to `TORCH_PROFILER_OUT_DIR`, except the run-name string in that last constant): MobileNetV3-Large, batch 1024,
6 workers, `N_REPEATS=4`, `PROFILER_MODE="nsys"`, `WAIT/WARMUP/RECORD = 250/100/50`, no worker profiling. When you change a
setting, change it in both files. To switch model, move the `return` line in `get_model()` (the same line in both).

To produce the `torch.profiler` figures (report Figures 2b/2c: MobileNetV3-L, batch 16, 12 workers) instead, set in both files
`PROFILER_MODE = "torch"`, `TORCH_PROFILE_WORKERS = True`, `BATCH_SIZE = 16`, `DLOADER_NUM_WRKRS = 12`, and a short window such
as `WAIT=1`, `WARMUP=1`, `RECORD=200` (the values `ctrl.py` carried before it was aligned with `expt.py`). `ctrl.py` used to
build the model and the dataset twice (duplicated lines); that is removed.

Remaining differences are the loader itself: `ctrl.py` copies each batch to the GPU by hand and runs the whole body inside
`torch.inference_mode()`, whereas `expt.py` takes ready GPU buffers from `CudaDataLoader` and enters `inference_mode()` only
around the forward pass.

### Settings recovered from the 32 original traces

Each report records how many batches were captured (`cudaGraphLaunch` count = `RECORD_BATCHES` + 1) and how many processes
emitted NVTX events (main + workers; this matches the report's "12 workers" for batch 16 and the source comment "9 or below
at 1024"). So `RECORD_BATCHES` and `DLOADER_NUM_WRKRS` can be read off the originals:

| Batch | MobileNetV3-L ctrl: workers / RECORD | MobileNetV3-L expt | EffNet-B2 ctrl | EffNet-B2 expt |
|---:|---|---|---|---|
| 8 | 12 / 300 | 12 / 300 | 12 / 300 | 12 / 300 |
| 16 | 12 / 300 | 12 / 300 | 12 / 300 | 12 / 300 |
| 32 | 12 / 300 | 12 / 300 | 12 / 300 | 12 / 300 |
| 64 | 12 / 150 | 12 / 150 | 12 / 300 | 12 / 300 |
| 128 | 12 / 150 | 12 / 150 | 12 / 300 | 12 / 150 |
| 256 | 12 / 75 | 12 / 75 | 12 / 300 | 12 / 75 |
| 512 | 12 / 75 | 12 / 75 | 9 / 75 | 9 / 75 |
| 1024 | 9 / 50 | 9 / 50 | 6 / 50 | 9 / 50 |

(The count is inferred from the traces; a worker that stayed idle for the whole window would be missed, but the numbers agree
with the report and the source comments.) Not recoverable from the traces: `WAIT_BATCHES`, `WARMUP_BATCHES`, `N_REPEATS`.

Hints left in the original source comments (a sweep schedule that was never written down; the `RECORD_BATCHES` comment lines up
with the recovered values above for MobileNetV3-L, 300/300/300/150/(150)/75/(75)/50):

- `WAIT_BATCHES  # 13000, 7000, 3200, 1650, 900, 450, 450, 250` (eight values, likely batch 8 up to 1024)
- `RECORD_BATCHES  # 300, 300, 300, 150, 75, 75, 50`
- `N_REPEATS  # 4 at 512 and 1024, 2 below`
- `DLOADER_NUM_WRKRS  # 9 or below at 1024, possibly at 512`

Scale the window to your dataset size: Places val is 36,500 samples versus 50,000 for ImageNet val.

## 6. Protocol (report section 4.4)

For each model (MobileNetV3-L, EfficientNet-B2), each batch size 8, 16, ..., 1024, and each loader (`ctrl.py`, `expt.py`):

1. **Throughput, no profiler.** `PROFILER_ACTIVE = False`, run, read the per-epoch line
   `SAMPLE THROUGHPUT: ... samples/s`. The model is compiled on first use, so the first epoch most likely includes compile
   time; use a later epoch.
2. **Low-overhead nsys trace** of the same configuration (section 7).
3. **A few `torch.profiler` traces** (section 8), only to inspect call stacks. Never use them for timing: the report calls the
   profiler heavy and crash-prone.

Between runs the old setup had a `echo 3 > /proc/sys/vm/drop_caches` script (needs root). Whether it was run before every
trace is not recorded. The cache (11 GB here, about 15 GB for the 50k-image ImageNet version) fits in RAM on either machine.

## 7. Nsight Systems traces

Set `PROFILER_ACTIVE = True`, `PROFILER_MODE = "nsys"`, `TORCH_PROFILE_WORKERS = False`, then:

```bash
nsys profile -s none --cpuctxsw none --cuda-event-trace=false --trace cuda,nvtx \
  --pytorch=autograd-nvtx \
  --capture-range=cudaProfilerApi --capture-range-end=stop-shutdown \
  -w true --force-overwrite true -x true \
  -o expt64 .venv/bin/python expt.py
```

The repo's [ens.sh](ens.sh) wraps this same command **with `--cuda-graph-trace=node` added** (node-level traces). Use it with the
venv active; the report is written to the current directory:

```bash
source .venv/bin/activate && ./ens.sh /path/to/expt.py expt1024     # $1 = script, $2 = output name
```

Which graph-trace mode to use: the 32 original reports are *graph-level* traces, so the command above (default graph level,
no flag) is the one that reproduces them. Each of them has one CUDA-graph execution row per captured batch
(`CUPTI_ACTIVITY_KIND_GRAPH_TRACE`, no graph-node events) and only 3 small stand-alone kernels per batch (the accuracy-metric
updates). A node-level capture, which is what `ens.sh` produces, lists 127-137 kernels per graph launch, one per graph node
(checked on a capture made here and on `LOCAL_COMPILE_NODELEVELTRACE`): use it when you want the per-kernel view inside the
compiled graph (the third trace of the report's Figure 1). So the `ens.sh` in the `old/` archive, which has the node flag, was
edited after the final captures or not used for them.

Other flag rationale: CUDA and NVTX tracing only, no CPU sampling or context-switch tracing, because those need root and cloud
containers do not give it; the capture range is driven by the script's `cudaProfilerStart/Stop`; `-x true` exits when capture stops.

**NVTX annotations.** The mainline code adds none of its own. `_prflrs.py` has an NVTX helper (`record_function` ->
`nvtx.range_push/pop`), but nothing in `ctrl.py`, `expt.py` or `async_load/` calls it. Every NVTX range in the traces, original
and new, comes from `--pytorch=autograd-nvtx`: `aten::*` ops, `TorchDynamo Cache Lookup`, `Torch-Compiled Region`, and for the
control `enumerate(DataLoader)..._MultiProcessingDataLoaderIter.__next__`. Without that flag the traces have no NVTX at all. The
new traces also carry a few torch-2.9 compile annotations (`Pregraph bytecode`, `AOTDispatcher Runtime Wrapper Prologue`,
`Call CompiledFxGraph ...`) that the 2.8-era originals lack. The `pt_data_worker` / worker rows in the report's figures are the
loader worker processes, which nsys follows automatically.

Naming convention of the original reports: `ctrl<batch>.nsys-rep` / `expt<batch>.nsys-rep`, in one folder per model.
The report's nsys configuration was "low-overhead" tracing; CPU-side Python activity is deliberately left to `torch.profiler`.

Install Nsight Systems from NVIDIA if `nsys` is missing (the old setup installed 2025.3.1 from a `.deb` hosted on a now-dead
Google Drive link). Any recent version works with those flags; 2026.1.3 does.

## 8. `torch.profiler` traces

Set `PROFILER_ACTIVE = True`, `PROFILER_MODE = "torch"`, and `TORCH_PROFILE_WORKERS = True` if you want the worker processes
too. Run plain `python ctrl.py` (or `expt.py`). Output goes to `./torch_profiler/<run name>/`
as gzipped Chrome-trace JSON (`tensorboard_trace_handler`); open it in Perfetto or `chrome://tracing`. The `tensorboard` package is
not needed to *write* these. In the report: Figure 2b is the main process, 2c a worker, both for MobileNetV3-L at batch 16.

## 9. The `old/` archive (local only)

If you still have `old/`, this is what is in it and what to take from it:

- `old/final_tests/` and `old/FINALTESTS/` hold copies of `ctrl.py`, `expt.py`, `async_load/` and `ens.sh` that were byte-identical to the repo root before the
  2026 edits (cache path, aligned configuration).
  `FINALTESTS/init.sh` and `old/latest_scrips/` are the Runpod setup scripts (they contain a personal email in `git config` lines).
- `old/findings/final_nsys/nsreps/` holds the **original traces**: `mobilenet_v3_large/` and `efficientnet_b2/`, each with
  `ctrl{8..1024}` and `expt{8..1024}` (32 reports), all captured on an RTX 4090, AMD EPYC 7542, in the Runpod container.
  Also `LOCAL_COMPILE` (graph-level), `LOCAL_COMPILE_NODELEVELTRACE` (node-level) and `LOCAL_NOCOMPILE` (no graph launches,
  tens of thousands of individual kernels), from the RTX 3060 / Ryzen 5 5600X desktop: 200 captured batches and 6 workers each
  (which script and model is not recorded). They are the three traces of the report's Figure 1.
  Their metadata (GPU, host, counts) can be read with `nsys export --type sqlite -o x.sqlite file.nsys-rep`; the run
  settings (workers, batch window) are **not** stored in them.
- `old/30_*` to `old/36_*`: loader prototypes, correctness checks (checksums), no-model and with-model throughput CSVs.
  Models for the sweep were chosen by GFLOPS (MobileNetV3-S 0.06, EfficientNet-B1 0.69, EfficientNetV2-S 8.4, RegNet-Y-32GF 95,
  RegNet-Y-128GF 375, ViT-H/14 1017); the final report kept only MobileNetV3-L and EfficientNet-B2.
- `old/37_*` to `old/39_*`: a detour into training small models on 32x32 ImageNet (hyper-parameter tuning, cosine LR
  schedule, gradient clipping), looking for a workload fast enough to stress the loader. `old/40_inference_spin` is an empty stub.
  `old/findings/Findings.md` records the tuning lessons. None of this is needed to reproduce the final comparison.

## 10. Known issues and gaps

Known unknowns (not recoverable from the repo):

- `N_REPEATS` and `WAIT_BATCHES` / `WARMUP_BATCHES` for the 32 traces (workers and `RECORD_BATCHES` are recovered, section 5),
  and the exact dataset preprocessing constants (resize method, normalization values).
- Which script and model produced each `LOCAL_*` trace, and whether page caches were dropped between runs.
- The exact `nsys` command for the 32 final reports (they are graph-level, unlike the current `ens.sh`).
- No sweep script exists; the 8-to-1024 sweep was manual.

Code behaviours to know about:

- `loader.py` calls `disable_cudart_error()` on import, which suppresses `CudartRetvalError`. Using `PinshBuffer` *without*
  importing `async_load.loader` shows a harmless `cudaErrorHostMemoryNotRegistered` (713) message at interpreter exit, because
  `PinshBuffer.__del__` runs twice (once via `atexit`, once via garbage collection).
- `CudaDataLoader` only works with map-style datasets: passing any `IterableDataset` (including `ThreadedTvioDataset`) raises
  `NotImplementedError` in `__init__`. Earlier it failed with an obscure `OverflowError` from `int(float("inf"))`.
- Per-buffer pinned size is capped by `_MAX_PINSHM_TENS_BYTES` (1 GiB) in `_pin_shr_mem.py`; larger buffers are split into chunks
  automatically. The real limit is enforced by CUDA and the OS.
- The report tested one GPU and inference only. Training and other tasks are listed there as future work.
