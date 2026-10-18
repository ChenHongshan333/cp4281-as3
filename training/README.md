# Training framework

`train.py` requires `--config`, `--run-dir`, and an explicit `--stop-step`; add
`--resume` to continue `latest.pt`. Run it with existing `vipe` Python through
Slurm. No packages or weights are installed/downloaded.

## Recipe

`TrainConfig` defaults: 40,000 optimizer updates, effective batch 64, L1 +
0.15 LPIPS-VGG, AdamW (2e-4, weight decay 0.01, betas 0.9/0.999), gradient norm
clipping 1.0, 1,000-update linear warmup and cosine decay ending at 1e-5, EMA
0.999. Validation every 2,000 updates uses EMA, float32 inference and the mean
of per-image PSNRs, with float64 MSE accumulation (MSE floor 1e-12).

The model may use bfloat16 autocast; L1 and frozen, eval-mode LPIPS run in
float32, on [0,1] and [-1,1] respectively. LPIPS loads only the previously
verified local backbone/calibration files, checks both full hashes and blocks
network/download entry points. Parameters of the loss network stay frozen.
See the [PyTorch AMP](https://docs.pytorch.org/docs/2.7/amp.html) and
[serialization](https://docs.pytorch.org/docs/2.7/notes/serialization.html) documentation.

`micro_batch` can be reduced without changing the effective batch: accumulate
each micro-batch mean loss weighted by its fraction of the effective batch,
then clip, apply AdamW and update EMA once. The schedule counts optimizer
updates, not micro-batches. No automatic batch-size or precision changes occur.
Formal settings still need a separately authorized memory/throughput check.

## Data and recovery

Only `train` and `validation` caches can be opened. Verify their complete array
and source-index hashes against the completed cache manifests. Copy selected
uint8 HWC rows into float32 BCHW [0,1], without augmentation or color changes.
For debugging only, average each 2x2 block of the 128 cache into a temporary
64 float target; this does not rewrite caches or replace the formal 128 target.
Formal runs require full splits at 128; smoke limits/resolution are recorded.

`latest.pt` contains online/EMA weights, AdamW, completed update count, Python/
NumPy/torch CPU/CUDA RNG states, the shuffle permutation/cursor/generator,
validation/best history, config, cache identities, source hashes and runtime.
The learning-rate state is determined exactly by config and update count.
Resume checks those identities before restoring state, including RNG last.
It refuses incompatible resumes. `run.json` records the architecture/config;
`progress.json` is a summary, while `latest.pt` is the recovery authority.

Write checkpoints through a flushed temporary file and atomic replacement.
Improved validation scores produce `best_step_XXXXXXXX.pt` with **EMA weights**;
`latest.pt` records its hash/name before obsolete best files are removed.
An interrupted candidate write leaves the previous committed checkpoint usable.
SIGUSR1/SIGTERM request a save after the current optimizer update and any due
validation. A forced kill recovers from the last periodic save (default 1,000
updates). The runner locks each run directory against concurrent writers.

Formal runs live under `checkpoints/`; diagnostic runs under
`outputs/training_check/`. They cannot reuse each other's config/checkpoints.
No test/OOD arrays are opened or scored here.

## Recovery diagnostic (passed)

`cluster/check_training.py` gates execution on **17 tests, zero skips**. For
each model, it runs separate processes for:

1. Three continuous updates.
2. One update and save in a separate run directory.
3. Resume that directory to update three.

Both branches use full model width/depth at **64x64**, train rows 0-7,
validation rows 0-3, effective batch 2 / micro-batch 1, bfloat16, math SDPA,
validation every 2 updates, and saves every update. The original 40k schedule
is retained; these are only its first three updates. There are 12 model
optimizer updates across both branches/models. This intentionally updates
diagnostic weights and creates small validation diagnostics; it does not
launch formal training or produce reportable model-quality results.

Require exact agreement of online/EMA/AdamW/RNG/shuffle state, recorded losses,
validation history and selected best EMA tensors. Verify caches unchanged.
Expect about 1-2 GB of diagnostic checkpoints, with a 3 GiB shared-filesystem
free-space preflight (not a personal-quota measurement). Preserve these files
until the result is reviewed. Result: `outputs/training_check/result_JOBID.json`.

User-reported job **969097**, xgph14 / A100 MIG 3g.40gb: **PASS**, all 17 tests,
both models' resumed state and best EMA exact, caches unchanged. Slurm
**COMPLETED / 0:0**, elapsed **1m25s**; artifacts **1,425,775,772 bytes**.
All 11 reported source hashes match local files. Reproduction entry:
`cluster/check_training.py`, through the existing vipe Python in a GPU Slurm job.

## Resource profile (prepared; execution pending)

`cluster/profile_training.py` measures the unchanged `Trainer.update()` at
**128x128, effective batch 64, bf16, auto SDPA**, with deterministic algorithms
and TF32 disabled, as planned for formal runs. It tries micro-batches
64/32/16/8/4/2/1 in fresh processes, stopping after two safe fits per model.
Only memory OOM is a capacity finding; other errors fail the profile.

Each candidate does two warmup and five timed optimizer updates, including
data reads, full L1/LPIPS, clipping, AdamW and EMA. Timing synchronizes CUDA at
both ends. It then warms float32 EMA inference and times 64 validation rows at
batch 8; no quality score is used to choose a candidate. A safe fit requires
tensor peak <=85% and reserved peak <=95% of GPU free memory before model setup.
This is a preliminary margin, not a guarantee for every future allocation.

Safe candidates save isolated full/latest + best EMA files under
`outputs/training_profile/job_JOBID/`. Expect around 2 GB, with a 4 GiB shared
filesystem headroom check. The fastest mean update among measured safe fits
produces a **proposed** formal JSON config, without submitting training.

Projected 40k wall time includes updates, 20 full-validation passes extrapolated
from 64 rows, and 40 conservative full+best saves. The suggested Slurm budget
adds 25% plus 15 minutes. Queue/startup time, future contention and a different
GPU/MIG allocation are not measured by this profile. Actual validation and
checkpoint timings are also reported. This is resource planning, not E7.

No test/OOD cache is read. Probe weights are excluded from formal training,
which must start fresh. Existing recovery-diagnostic files are preserved.
Result: `outputs/training_profile/result_JOBID.json`. Formal launch awaits
the user's next authorization after reviewing the measurements.
