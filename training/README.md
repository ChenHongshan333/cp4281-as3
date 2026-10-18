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
The formal 128px batch/micro 64 setting passed the resource check below.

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

## Resource profile (passed)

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
Result: `outputs/training_profile/result_JOBID.json`. The user reviewed the
measurements and subsequently authorized preparing/submitting formal runs.

User-reported job **969218** passed on **xgph14 / A100 MIG 3g.40gb**;
Slurm **COMPLETED / 0:0**, elapsed **50 s**, five planning tests passed.
Both measured micro-batches (64/32) fit safely for both models; 64 was fastest.
Selected batch/micro 64, 128px, bf16, auto SDPA; default formal recipe unchanged.

| Model | Mean seconds/update | Peak allocated / reserved GiB | Estimated 40k hours | Rounded Slurm limit |
| --- | ---: | ---: | ---: | --- |
| query_token | 0.833 | 21.22 / 22.91 | 9.33 | gpu-long, 12 h |
| film_conv | 0.394 | 8.06 / 9.88 | 4.40 | gpu-long, 6 h |

Proposed configs are under `outputs/training_profile/job_969218/` as
`query_token_proposed_formal.json` and `film_conv_proposed_formal.json`.
Diagnostic artifacts total 1,697,585,736 bytes; caches unchanged, no test/OOD
access, downloads or formal training. All 11 source hashes, selected configs
and estimate arithmetic verified locally against the
[user-reported JSON](../report/training_profile_result.reported.json).
Remote checkpoints were not independently retrieved. No rerun is needed.

## Formal submission and recovery

`training/configs/{query_token,film_conv}.json` exactly match the reviewed
profile proposals and default recipe. Each model starts fresh in a separate
job and `checkpoints/{query_token,film_conv}_v1/`; probe weights are not used.
No raw PNG/JSON files or frozen Part 1 sources are changed.

`cluster/submit_training.py` runs on login using `/usr/bin/python3`, without
importing torch. It checks source hashes against profile 969218, exact configs,
existing artifacts, 4 GiB shared free space (not personal quota), run-directory
state and active job names. A submission lock prevents concurrent launchers.
All selected jobs pass Bash syntax and `sbatch --test-only` before any submit.
Seven local tests passed, including duplicate prevention, scheduler rejection,
check-only behavior and preserving the first receipt after partial submission.
User-reported jobs **969358 / 969359** completed **40000 updates** on
**xgpg7 / xgph12**, respectively; Slurm jobs and steps **COMPLETED / 0:0**.
Both summaries report `formal_training_complete=true` and
`stop_reason=requested_step`; selected checkpoint existence is reported true.

| Model | Elapsed | Best validation PSNR | Selected EMA file under checkpoints/ |
| --- | --- | ---: | --- |
| query_token | 05:15:59 | 38.393374 dB | query_token_v1/best_step_00040000.pt |
| film_conv | 04:30:57 | 32.313426 dB | film_conv_v1/best_step_00022000.pt |

See the [completion record](../report/training_completion_969358_969359.reported.json).
Remote JSON/checkpoints were not independently retrieved or rehashed.
Preserve the selected EMA files. Validation scores are not test/OOD results;
E1-E7 evaluation awaits the user's next authorization.

The batch script requests `gpu-long`, `gpu:a100-40:1`, one task, two CPUs and
16 GiB host memory. Limits: query_token 12 h; film_conv 6 h. There is no automatic
resource/config fallback or requeue. Slurm determines whether jobs overlap.
No software/weight downloads or installations occur. Stable checkpoints for
both runs total approximately 0.85 GB, plus atomic-write temporary files/logs.

Cluster Linux terminal, from `/home/h/hongshan/cp4281/as3`:

```bash
# Reproduction only: both formal runs completed; do not resubmit.
# Validate and submit both independent fresh runs in an empty project run state:
/usr/bin/python3 -B -u cluster/submit_training.py
# Inspect accepted jobs and their exact log/run paths:
cat outputs/training/submissions.jsonl
squeue -u hongshan -n as3_qtok,as3_film -o "%.18i %.12P %.12j %.2t %.10M %R"
# When running, logs print step 1 and every 50 updates:
tail -n 20 outputs/training/*_*.log
# After periodic saves (every 1000 updates):
cat checkpoints/query_token_v1/progress.json
cat checkpoints/film_conv_v1/progress.json
```

Optional validation only: add `--check-only`. If a two-job submission partially
succeeds, inspect receipts/squeue and submit only the missing model using
`--model query_token` or `--model film_conv`; never cancel an accepted job just
to rerun the pair. Do not resubmit because SSH disconnects or a job is pending.

The [Slurm signal option](https://slurm.schedmd.com/sbatch.html#OPT_signal)
requests USR1 180 seconds before timeout. Training runs as an `srun` job step
so it receives that signal and saves after an update. The batch script returns
code 3 if the saved invocation stopped before 40k; inspect JSON rather than
treating every graceful save as completion. Forced kills recover from the last
committed periodic save; no progress before the first save is guaranteed.

For an inspected, stopped run with `latest.pt`, use **one model at a time**:

```bash
/usr/bin/python3 -B -u cluster/submit_training.py --model query_token --resume
# Or for the other stopped model:
/usr/bin/python3 -B -u cluster/submit_training.py --model film_conv --resume
```

Resume retains the exact recipe and 40k endpoint; the runner verifies
source/cache/runtime identities. Keep source/config files unchanged during
training. Do not overwrite an existing run or use a diagnostic checkpoint.
Final success requires `last_invocation.json` with step 40000,
`formal_training_complete: true`, and Slurm COMPLETED / 0:0. The selected EMA
checkpoint is recorded in its `best` field; no test/OOD results exist until a
later, separately authorized evaluation step.
