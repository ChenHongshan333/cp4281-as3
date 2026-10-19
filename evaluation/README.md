# Evaluation

Current status: **E4 complete: export (975549), local review and user-confirmed playback passed. E1-E7 complete; final report/packaging pending**.
Formal training, readiness (971044), E1/E2/E5 (971300), and E3 generation/local
visual review (971455) passed. E6 also passed (971699). E7.1 execution and record review passed;
E7.2 passed (972256), completing E7. E4.1 ground truth/visual review (973453) and E4.2 predictions/metrics (975301) passed; E4.3 exports/automated checks and local media review passed (975549); user confirmed playback. E4 is complete.

User-reported **PASS**, xgpg6 / A100-PCIE-40GB, Slurm **COMPLETED / 0:0**,
elapsed **29 s**, **15/15 tests without skips/failures/errors**. Selected EMA
hashes and protected inputs passed; repeat inference was exact. Both complete
validation scores reproduced with **0.0 dB difference**:

| Model | Selected step | Recomputed validation PSNR | Checkpoint SHA256 |
| --- | ---: | ---: | --- |
| query_token | 40000 | 38.39337414226308 dB | 142067fd4bf0e4b1c566963e82425c18d47c21f2f59c5ee1e90780971b4dac91 |
| film_conv | 22000 | 32.313425632126105 dB | dd21576cc4e8c7c817bd25d9fe26ae5e4e76dd2e12cb635f4fa5e78b8401f819 |

Per-image Torch/NumPy differences were at most 1.42e-14 / 7.11e-15 dB.
Only validation arrays were read; prefix-eight SSIM/LPIPS are diagnostics,
not E1/test metrics. No training, downloads or prediction arrays. The
[reported result](../report/evaluation_check_971044.reported.json) preserves
the selected identities for later evaluation. All five evaluation source
hashes and 15 locally available protected-file hashes match local files;
remote checkpoints/cache files were not independently retrieved. No rerun
needed. The subsequent E1/E2/E5 step has also completed, as recorded below.

## Check scope

`cluster/check_evaluation.py` runs in the existing vipe environment through a
typed A100 Slurm allocation. No installation or download is needed.

1. Require all **15 tests** in `tests/test_evaluation.py` to pass without skips.
   Local Windows: 7 passed, 8 skipped because numerical packages are absent;
   Python 3.10 syntax checks passed. Subsequently, cluster job 971044 passed
   all 15, including the eight numerical/runtime checks skipped locally.
2. Read both actual `run.json` / `last_invocation.json` records, require all
   20 validation records and confirm the selected pointer is the earliest
   maximum validation PSNR. Check the completed 40k runs against the reported
   completion record, rather than selecting new weights.
3. Verify selected EMA file hashes, metadata, exact formal configs, training
   source hashes, validation-cache identity, runtime and approved LPIPS assets.
   Load with `weights_only=True`, CPU map_location, strict model state loading.
4. Recompute **all 1000 validation PSNRs per model**, float32 inference at batch
   8, deterministic algorithms, TF32 disabled, auto SDPA. Require the mean to
   reproduce the recorded score within **0.0001 dB absolute**; cross-check every
   image against independent NumPy float64 MSE/PSNR within **1e-8 dB**.
5. Check repeatable inference, actual offline LPIPS identity/distinct-image
   behavior and all three metrics on the first eight validation rows. These
   prefix diagnostics are not test results. Rehash protected inputs afterward.

Selected files, fixed by validation:

| Model | Selected EMA | Recorded validation PSNR |
| --- | --- | ---: |
| query_token | checkpoints/query_token_v1/best_step_00040000.pt | 38.39337414226308 dB |
| film_conv | checkpoints/film_conv_v1/best_step_00022000.pt | 32.313425632126105 dB |

Only validation image/input arrays are read. No optimizer, parameter updates,
new checkpoints or prediction arrays are created. Existing training/cache/
weight files are not changed. Output: `outputs/evaluation_check/result_JOBID.json`,
including selected checkpoint SHA256 values and validation reproduction results.
A PASS pins these identities for the subsequent authorized evaluation.

## Metric contract

See `evaluation/protocol.py::metric_spec()` and `evaluation/metrics.py`.

- RGB cache targets are converted once from uint8 to float32 / 255. Predictions
  stay float32 with no quantization, clipping, augmentation or color transform.
- PSNR uses one float64 MSE over all RGB pixels per image, then the arithmetic
  mean of image PSNRs. MSE floor 1e-12 caps exact identity at 120 dB, matching
  the existing validation implementation. Do not pool MSE across the split.
- SSIM uses scikit-image, Gaussian 11x11 support, sigma 1.5, data_range 1,
  population covariance, K1=0.01/K2=0.03. Compute float64 per-channel SSIM and
  average RGB; exclude the five-pixel window border. A separate direct Gaussian
  window calculation tests this convention. These settings follow the
  [official scikit-image guidance](https://scikit-image.org/docs/0.25.x/api/skimage.metrics.html#skimage.metrics.structural_similarity).
- LPIPS-VGG v0.1 uses the already approved offline assets, frozen eval mode,
  float32 inputs mapped as 2*x-1. Report raw per-image distances without the
  training loss multiplier 0.15. Average all metrics with equal image weights.

The [PyTorch load API](https://docs.pytorch.org/docs/2.7/generated/torch.load.html)
documents `weights_only` and `map_location`; no checkpoint is loaded on login.

## Formal E1/E2/E5 (completed)

User-reported **PASS**, job **971300**, xgpg2 / A100-PCIE-40GB, Slurm
**COMPLETED / 0:0**, **1m36s**, all **29 tests** passed without skips/errors/failures.
All four predictors completed 1000 test and 500 OOD images, once each in this
job, with zero reused rows. No checkpoint reselection, training or downloads;
protected inputs unchanged. Artifacts total **592,485,565 bytes**.

| Split | Predictor | PSNR dB | SSIM | LPIPS |
| --- | --- | ---: | ---: | ---: |
| test | mean_training | 20.518474 | 0.813536 | 0.408113 |
| test | nearest_training | 20.962814 | 0.773760 | 0.236313 |
| test | query_token | 38.442125 | 0.975137 | 0.025568 |
| test | film_conv | 32.334418 | 0.939617 | 0.070650 |
| ood | mean_training | 18.249227 | 0.845001 | 0.416844 |
| ood | nearest_training | 19.468438 | 0.786239 | 0.280723 |
| ood | query_token | 33.056930 | 0.928643 | 0.090520 |
| ood | film_conv | 27.966067 | 0.887415 | 0.182889 |

PSNR/SSIM higher is better; LPIPS lower is better. Groups 1/2/3/4 contain
**254/253/264/229 test** and **105/128/134/133 OOD** images. The overall means
match count-weighted group means. [Reported JSON](../report/evaluation_metrics_971300.reported.json),
[overall CSV](../report/evaluation_metrics_971300.reported.csv),
[group CSV](../report/evaluation_light_counts_971300.reported.csv).
All 12 source hashes and 28 locally available protected hashes match; checkpoint
identities, counts and mean arithmetic checked locally. Remote prediction arrays/
manifests were not independently retrieved. Preserve the saved predictions for
later steps; no complete test rerun is needed.

Contract SHA256: `a8c47e66ae04a5c9f5caf212b865c914c0577cdf6542bf3204bdb8aeb7422896`.
Manifest SHA256: `b8ae04fece5809389b67ebe1440ef6b1093bd4e91488ceea1041a2b25a19604d`.

Entry: `cluster/evaluate_metrics.py`, through existing vipe Python in a typed
`gpu:a100-40:1` Slurm allocation. Scope: both selected EMA models and the two
training-only baselines on **1000 test + 500 OOD** images. Preserve the validated
metric implementation and float32 inference at batch 8. No training, downloads,
test-based checkpoint/hyperparameter selection or automatic configuration changes.

`evaluation/baselines.py` computes the exact uint64 sum of all 10000 training
uint8 images, divides by 10000*255 and rounds once to float32. Nearest neighbors
use direct float64 differences in the original fixed 62-D encoding, in bounded
blocks; no feature whitening/refitting. Exact ties choose the lowest training ID.
Both baselines are shared by the two model comparisons and use no validation,
test or OOD images to fit their predictions.

`evaluation/data.py` separately verifies train/test/OOD cache hashes, contracts,
row IDs, shapes and light flags. The original training loader stays restricted
to train/validation. The runner requires the exact readiness checkpoint/source/
runtime identities and holds shared training-run locks plus an exclusive output
lock. Do not modify evaluated source/config files during the job.

Tests: **29 total** (15 established metric/selection tests + 14 baseline/data/
aggregation/recovery tests). Local Windows: **13 passed / 16 skipped**, because
NumPy/torch are absent; Python 3.10 syntax passed. Cluster must pass all 29 with
zero skips/errors/failures **before actual test/OOD access**. New checks cover
direct-distance tie handling and near duplicates, exact training means, unequal
last-batch/group weighting, cache corruption, score/prediction corruption and
resume without overwriting committed rows. All numerical/runtime checks passed
in cluster job 971300 before actual test/OOD access.

Output directory: `outputs/evaluation/formal_v1/`.

```text
contract.json                  # fixed checkpoint/cache/code/runtime/metric identities
baselines/                     # mean_training_image.npy; nearest_test/ood.npz; manifest
{predictor}/{test,ood}/         # predictor = mean_training / nearest_training / query_token / film_conv
  batches/batch_XXXXXX.json     # committed row IDs, light counts, metrics, prediction checksum, job ID
  per_image.json, per_image.csv
  predictions.npy              # models only: unquantized float32 NCHW
  phase.json, manifest.json
summary.json, manifest.json    # all predictors, overall + light-count groups, artifact hashes
```

Model prediction payload: **589,824,000 bytes (562.5 MiB)** across four arrays;
allow approximately 0.6 GB plus small score/index/manifest files. Baseline
predictions reconstruct from the saved mean or nearest IDs and the pinned train
cache, avoiding duplicate arrays. Preflight requires 2 GiB shared free space
(not a quota measurement). All original images/JSON, caches and checkpoints
remain unchanged. No qualitative figures, videos or E6/E7 measurements are made.

Per-batch commit occurs after prediction rows are flushed/fsynced. An identical
invocation resumes only uncommitted work; valid committed rows/scores are reused
with checksums, and a completed run verifies/reuses artifacts without rescoring.
Changed contracts or corrupt committed outputs cause an error and preserve files.
A crash between forward and commit can repeat that uncommitted technical batch;
no tuning or repeated complete test evaluation is performed. Filesystem/network
failures require inspecting the failed job before resubmission; SSH disconnection
alone does not require any action.

See the [main reproduction commands](../README.md#formal-e1e2e5-completed);
job 971300 already passed, no resubmission is needed.
Per-job report: `outputs/evaluation/result_JOBID.json`; successful output requires
PASS, 29/29 tests, all eight predictor/split phases with correct totals/groups,
saved predictions/indices, unchanged protected inputs and Slurm COMPLETED / 0:0.
The per-job report distinguishes newly scored and reused images in `phase_work`.
The reported result meets these success criteria. The subsequent E3 step
below has passed generation and visual review. E6 has also completed below;
E7 is complete below; E4.1 ground truth and local visual review passed below.

## E3 qualitative figures (complete)

User-reported **PASS**, job **971455**, xcnz5, Slurm **COMPLETED / 0:0** in
**11 s**; **11/11 tests**, zero skips/failures/errors. Generated six page PNGs,
two PDFs and 24 native triptychs: **5,296,021 bytes (5.05 MiB)**. Exact PNG
round trips and unchanged protected inputs passed, with zero model forwards,
metric recomputations, checkpoint loading or downloads.
[Reported JSON](../report/qualitative_generation_971455.reported.json).
All three source hashes and 16 locally available protected hashes match.
Approved transfer and local visual review passed on 2026-10-18.

Worst IDs: query_token **657/519/526/923**; film_conv **858/830/514/58**.
Both random sets match seed 4281; selected worst rows have ascending PSNR.
Pinned manifest/contract and all **34 listed file hashes** match locally;
all 30 PNGs decode correctly. Every page panel matches native pixels at 3x,
and common random ground-truth panels match between models. All six real pages
and four native triptychs were visually checked: labels/EMA steps, panel order,
orientation and layout passed. Each PDF has three correctly placed, ordered
page images whose pixels match the reviewed PNGs after its declared placement.
This uses lossless PDF image-stream checks; no independent PDF renderer was
available and no software was installed.
[Local evidence](../report/qualitative_review_971455.local.json).

For these fixed selections, query-token retains contours/details and shading
more closely; FiLM has more blur and broad shadow/background residuals.
Worst examples show silhouette/cast-shadow discrepancies (query-token 526,
FiLM 858/514). These are visual observations, not new metrics or causal claims.
E3 artifacts are ready for final report layout; E6 and E7 passed below; E4.1 ground truth and local visual review passed below.

`cluster/make_qualitative.py` uses existing NumPy/Pillow/Matplotlib through vipe
on a normal CPU Slurm node. It imports no torch/model code, opens no checkpoint
tensors and recomputes no image metrics. It pins the formal manifest hash and
checks the original E1/E2/E5 sources, test cache, per-image scores and saved
float32 predictions before plotting; inputs are opened read-only and rehashed.

Selection is fixed **before viewing images**: seed 4281 gives common random
IDs **734, 61, 34, 405, 119, 621, 367, 995** for both models. Each model's four
worst rows are selected by ascending saved test PSNR, then sample ID for ties.
Random/worst overlap is allowed and preserved, not replaced to improve variety.
`selection.json` records IDs, light counts and the original E1 PSNR/SSIM/LPIPS.

Display is RGB, without gamma/color conversion, flipping, cropping or smoothing:

- Ground truth is the original cached uint8 RGB image. Prediction display uses
  floor(255*x+0.5) on the saved float32 output; underlying predictions/metrics
  are not quantized or rewritten.
- Error uses `clip(4*abs(prediction - float32(truth)/255),0,1)`, then the same
  display quantization. This is a common fixed scale, not per-image stretching.
- Native PNG triptychs are 384x128, with three 128x128 panels. The page generator
  uses exact **3x nearest replication**, producing 1280x1810 RGB pages with saved
  metrics, IDs, light counts, EMA step and the display convention labeled.
- Pillow uses its bundled scalable default font, without downloading fonts.
  Matplotlib PDF export uses `interpolation="none"`, embedding the rendered
  page pixels without JPEG or a smoothing pass. See the official
  [Pillow default-font API](https://pillow.readthedocs.io/en/stable/reference/ImageFont.html#PIL.ImageFont.load_default)
  and [Matplotlib image interpolation](https://matplotlib.org/3.9.0/api/_as_gen/matplotlib.pyplot.imshow.html).

For each model, export `random_01.png`, `random_02.png`, `worst_01.png`,
`comparisons.pdf` (three pages) and 12 native triptychs. Total: **6 page PNGs,
2 PDFs, 24 native PNGs**, plus contract, selection and manifest JSON files under
`outputs/qualitative/e3_v1/`. Per-job report:
`outputs/qualitative/result_JOBID.json`. Job 971455 reports the size above;
the generator checks 256 MiB shared free space (not quota).
PNG exports must decode to exactly the page/native pixels used to generate them.
Completed outputs are verified/reused; partial outputs may regenerate only with
the identical contract. Corrupt completed files or changed contracts are refused.

Local tests: **8 passed / 3 skipped**, NumPy absent; **cluster 11/11 passed**
before actual figure generation. They check fixed common sampling, PSNR ranking/
ties, overlap preservation, row integrity, RGB direction/order, nearest display
geometry, error gain/saturation and rejection of invalid inputs. Python 3.10
syntax passed, and all 12 frozen E1/E2/E5 source hashes remain unchanged.
A synthetic page with explicit fixture labels was visually inspected locally;
this provides no experimental visual evidence. Real-data generation and the
six-page visual review subsequently passed, as recorded above.

See [cluster reproduction commands](../README.md#e3-qualitative-figures-complete).
No software/weight downloads or installation are needed. The approved local
destination is `outputs/qualitative_review/e3_v1/` under the Windows project;
the single-SCP reproduction command is linked above. Transfer, pinned-manifest
and file-hash checks, and visual inspection of all six comparison pages passed.
E3 is complete; final report placement remains pending.

## E6 light permutation (complete)

User-reported **PASS**, job **971699**, xgpg5 / A100-PCIE-40GB, Slurm
**COMPLETED / 0:0**, **25 s**, **28/28 tests** without skips/failures/errors.
Each model scored 746 eligible test rows (2/3/4 lights: 253/264/229), with
254 unchanged single-light controls reproducing exactly (max pixel change 0).
Both phases were fresh: 1000 forward images per model including controls,
250 total batch forwards. No training, downloads, LPIPS loading or reselection;
protected inputs unchanged. Artifacts: **294,149,270 bytes (280.52 MiB)**.

| Model | Original/truth PSNR | Reversed/truth PSNR | Original/reversed PSNR | Truth PSNR delta |
| --- | ---: | ---: | ---: | ---: |
| query_token | 38.638850 | 38.639905 | 61.157147 | +0.001055 |
| film_conv | 31.960474 | 31.960474 | 120.000000 | +2.83236e-8 |

All values are dB, averaged over the **746-row subset**. Query-token shows
small average order dependence, with maximum absolute pixel change 0.0515596271;
FiLM changes at floating-point rounding scale (max 1.847743988e-6).
The **120 dB cap** for FiLM does not imply bitwise identity. Neither result
is a reason to change checkpoints or tune against test data.

[Reported JSON](../report/permutation_971699.reported.json),
[overall and group CSV](../report/permutation_971699.reported.csv).
All four E6 source hashes and 33 locally available protected hashes match;
selected EMA identities, E1 original group PSNRs and weighted group means
verified. Remote E6 arrays/manifests were not independently retrieved.
Contract SHA256: `ec66b526be23f2902241e3ad038f92422afa8935989dc541a6e8bc151bb03c83`;
manifest SHA256: `1df174efad180c9da9f36efcbff87752911b5376ed5cf85b9bbbb62140ed5179`.

Entry: `cluster/evaluate_permutation.py`; helpers:
`evaluation/permutation.py` and `evaluation/permutation_runner.py`.
Use existing vipe in a typed `gpu:a100-40:1` Slurm allocation. No training,
new packages/downloads, LPIPS loading, checkpoint reselection, E4 or E7.

- Reverse complete 13-D active slots only; preserve camera/global parameters,
  zero empty slots and fixed encoding constants. Score the **746** test rows
  with 2/3/4 lights (**253/264/229**); share this subset between both models.
- Use the original selected EMA identities and saved E1 float32 predictions.
  Retain E1's consecutive batch-8 layout: 1000 reversed-input forward images
  per model, with the **254 unchanged single-light rows** acting only as
  numerical controls (maximum pixel difference <=1e-5, excluded from E6).
  This preserves batch shapes/positions; there is no new original multi-light
  inference pass. Use float32 eval, deterministic algorithms, TF32 off, auto SDPA.
- Preserve CUDA float32 target conversion from E1. Verify original prediction
  PSNR against every saved E1 row within 1e-8 dB. Report equal-image mean PSNR
  original/truth, reversed/truth and original/reversed for eligible overall
  and groups 2/3/4, plus counts and after-minus-before delta.
- Apply existing float64 RGB MSE and 1e-12 floor (identity capped at 120 dB).
  Record eligible maximum absolute prediction difference to distinguish small
  floating-point residuals from exact invariance; do not assume FiLM is bitwise
  invariant merely because its light pooling is mathematically invariant.
- Preserve E1's source/runtime/checkpoint/cache identities with locks and hashes.
  Store separate checksummed batch commits and reversed float32 prediction
  arrays under `outputs/permutation/e6_v1/`. Resume only uncommitted batches;
  completed output is verified/reused without inference. Per-image CSV/JSON,
  overall/group summaries, contract and final manifest provide report evidence.

Tests: **28 total**, comprising 15 existing metric/selection checks and 13 new
checks for full-slot reversal, involution, empty slots, invalid flags, paired
subset scores/weighting, identity PSNR cap and corruption/interruption recovery.
Local Windows: **12 passed / 16 skipped** (numerical packages absent), Python
3.10 syntax passed. Cluster job 971699 passed all 28 without skips before reading
test data. All 12 frozen E1/E2/E5 source hashes remain unchanged.

Prediction payload for both models: **293,339,136 bytes (279.75 MiB)**, plus
small metadata; allow 1 GiB shared free space. This is generated output, not
a download. User-run JSON and Slurm accounting have been reviewed; E6 is complete.
[Reproduction commands and success criteria](../README.md#e6-light-permutation-complete).

## E7.1 network speed (complete)

Job **971879**, **xgph12**, Slurm **COMPLETED / 0:0**, **1m29s**.
Reported **PASS**, 11/11 tests without skips/failures/errors, 488 forwards, protected inputs
unchanged and no Cycles measurement. Allocation: **A100 80GB PCIe MIG 3g.40gb**,
42,144,366,592 usable bytes, driver 580.178.04; do not report parent 80GB as
the allocation's memory.

| Model | Batch | Wall mean ms/image | CUDA mean ms/image | Images/s (wall) |
| --- | ---: | ---: | ---: | ---: |
| query_token | 1 | 14.650070 | 14.619177 | 68.259058 |
| query_token | 64 | 9.504706 | 9.504180 | 105.211039 |
| film_conv | 1 | 3.259919 | 3.242619 | 306.756087 |
| film_conv | 64 | 1.038261 | 1.037910 | 963.149022 |

Batch-64 ms/image is batch latency divided by 64. FiLM is faster here; E1
records query-token's higher image quality. No network/Cycles ratio is claimed.
[Compact reported JSON](../report/speed_network_971879.compact.reported.json),
[statistics CSV](../report/speed_network_971879.reported.csv),
[review evidence](../report/speed_network_971879.review.json).

The compact read-only export resolves the earlier truncated paste. All 800
raw wall/event samples passed the frozen checker on cluster without rerunning
inference. Locally, both complete query-token raw records (400 samples) and
canonical case hashes match the export; all four summaries have consistent
counts, units and throughput. All four source hashes and 33 locally available
protected hashes match. Full FiLM arrays and original result/manifest bytes
were not retrieved; those checksums/validations are user-reported. Only
population std differs by <=5.56e-17 across local/cluster Python versions;
original statistics are retained.

Artifacts: **42,851 bytes**. Reported original-result SHA256:
`71c129b69014b60ec7c4ca16536490d28990857d755bad85ce354545857148ec`;
contract: `ecd432f0f00494fdd527a426a41ebcb1f4e9f71d689c5cdf1cffeba09c055cab`;
manifest: `b88d0b1b29b40433554dbb7b5848029a758cc9b30936b52492b9b28122cb77e8`.

Entry: `cluster/benchmark_network.py`; helpers `evaluation/speed.py` and
`evaluation/speed_runner.py`. Measure only the selected query-token 40k EMA and
FiLM 22k EMA, at 128x128, batch **1 and 64**, on one typed GPU allocation.
No training, Cycles rendering, downloads, target image IO, test/OOD input access
or image metric computation. Use validation encoded rows 0-63, already resident
on CUDA; batch 1 uses row 0. Preserve float32 eval/inference_mode, no autocast,
TF32 off, deterministic algorithms and auto SDPA from formal quality evaluation.

Each case has two untimed shape/range/repeatability calls, **20 warmup** and
**100 timed** calls. Prime lazy CUDA events outside measurement. Synchronize
before and after **each** timed forward, retaining wall-clock and event times.
Primary: mean wall milliseconds/image, including Python dispatch/event/sync
overhead; secondary: CUDA-event milliseconds/image. Retain every sample and
mean/median/P05/P95/min/max/population standard deviation. Quantiles interpolate
at `(n-1)*q`; per-image time is batch milliseconds divided by batch size, and
throughput is `1000*B/mean_wall_batch_ms`. No trimming or fastest-run selection.
See [PyTorch 2.7 CUDA timing](https://docs.pytorch.org/docs/2.7/notes/cuda.html#asynchronous-execution)
and [CUDA events](https://docs.pytorch.org/docs/2.7/generated/torch.cuda.Event.html).

Timing excludes model/checkpoint loading, encoding, H2D/D2H copies, disk IO,
metrics, event initialization and warmup. The fixed case order is query-token
batch 1/64, then FiLM batch 1/64. OOM fails without batch substitution. Record
the actual usable GPU memory/device/MIG identity, driver inventory, runtime and
source/checkpoint/input hashes; parent-GPU memory from nvidia-smi is not the
allocation's usable memory. Rehash protected files afterward.

Local and reported cluster tests: **11/11 passed, zero skips**; Python 3.10 syntax and non-Slurm guard
passed. These tests verify timing logic with simulated clocks/events; no local
GPU benchmark result is claimed. All 12 E1 and four E6 source hashes remain
unchanged. Cluster tests passed before benchmarking. The subsequent compact
export and local record review also passed; all four cases are accounted for.

Save all raw timing samples plus summaries in job-specific
`outputs/speed/network_JOBID/`; per-job JSON is
`outputs/speed/network_result_JOBID.json`. Partial cases are preserved, never
combined with a different job's timings. Outputs are small metadata (<1 MiB
expected), with no saved predictions. The incremental upload ZIP contains only
four new E7 files and two updated README files.
[Reproduction commands](../README.md#e71-network-speed-complete).

E7.1 is complete. E7.2 completed below, closing E7. The original E7.1 record
correctly retains `E7_complete=false`; no network/Cycles ratio was measured in that job.

## E7.2 Cycles speed (complete)

User-reported **PASS**, job **972256**, **xgph12**, Slurm **COMPLETED / 0:0**,
**5 min 14 s**, **23/23 tests without skips**. All 104 renders completed: eight
warmups and 48 measurements at each resolution. The exact E7.1 A100 MIG UUID,
usable memory and driver matched before/after. Cycles means: **1.301536714 s/image
at 128px**, **4.550374798 s/image at 512px**. CUDA rendering used CPU
OpenImageDenoise, included in timing, with two fixed CPU threads.

Primary 128px speedups: query-token **88.84x / 136.94x** and FiLM
**399.25x / 1253.57x**, batch 1 / 64 respectively. Batched time is normalized by
batch size and describes throughput. The 512px ratios remain a different-resolution
reference. [Results and reproduction](../README.md#e72-cycles-speed-complete).

Local review verified four source hashes, 33 available prior protected files,
hardware/checkpoint identities, summary counts/ranges, grouped means/variances/extrema
and all eight ratios. See [reported export](../report/speed_cycles_972256.reported.json),
[review and evidence limits](../report/speed_cycles_972256.review.json),
[comparison CSV](../report/speed_cycles_972256.reported.csv) and
[light-count CSV](../report/speed_cycles_light_counts_972256.reported.csv).
Raw measurements and manifest bytes were not retrieved; their full reanalysis and
unchanged remote inputs are reported by the matching supervisor. No rerun needed.

Entry: ordinary Python `cluster/benchmark_cycles.py`; launches existing Blender
5.0.1 with `cluster/benchmark_cycles_worker.py`, then performs all statistics
outside Blender using `evaluation/cycles_speed.py`. No package/weight downloads,
training, E4 or new network inference.

Use direct **128x128 Cycles** for the primary equal-output-dimension comparison;
this does not promise pixel identity with cached 512-to-128 targets. Also measure
**512x512** as a separately labeled dataset-resolution reference. Keep frozen
scene helpers, mesh, 128 samples, adaptive threshold 0.01, denoising, CUDA backend
and default persistent-data-off behavior. Use two fixed CPU threads. Only the
copied render-settings resolution changes; no frozen files or original data are
modified. No PNG or blend file is exported.

From validation IDs 0-63, choose the first four of each light count, 16 scenes.
Hash metadata against the cache source index and reproduce E7.1's packed float32
input-pool digest. Per resolution, warm one scene per light count, then render
three predeclared shuffled passes: 48 measurements, 12 per light count. Total
104 blocking renders (96 measured plus eight warmups). Retain every sample.

`perf_counter` brackets only blocking `bpy.ops.render.render('EXEC_DEFAULT',
write_still=False)`: internal scene sync/BVH/render/denoising included. Exclude
Blender launch, mesh/scene setup, explicit JSON application/depsgraph update,
warmup, PNG encoding/disk IO and downsampling. Record preparation separately.
See the [Blender render API](https://docs.blender.org/api/main/bpy.ops.render.html).
This measures render-call latency, rather than full dataset production or E4
video delivery time.

Pin **xgph12** and match E7.1's exact nvidia-smi device/MIG inventory and driver;
verify native CUDA device count, MIG UUID and usable memory before rendering
using the existing driver library. See [CUDA device management](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__DEVICE.html).
Fail on mismatch or unavailable CUDA without a fallback. Record actual backend,
selected devices, settings, and hardware before/after. Rehash all protected input
files after the job. Old chunk wall times include startup/setup and are not used.

Compare each resolution's mean seconds/image with all four E7.1 mean wall
ms/image values, using `1000*cycles_seconds/network_ms`. Recheck all E7.1 raw
samples with a 1e-12 cross-Python tolerance, preserving original reported values.
128px ratios are primary; 512px ratios remain different-resolution references.
The E7.1 result is pinned by SHA256 and is never rerun or overwritten.

Local validation: **23/23 tests passed, zero skips** (12 new selection/hardware/
timing-coverage/ratio tests + 11 established timing tests). Python 3.10 syntax and
non-Slurm guard passed. Actual Blender/native-CUDA checks passed on the cluster;
no local rendering is claimed. Frozen Part 1 and E1/E6/E7.1 sources remain unchanged.

Save `request.json`, per-render `raw.json`/CSV, summaries, manifest and Blender
log in `outputs/speed/cycles_JOBID/`; per-job result is
`outputs/speed/cycles_result_JOBID.json`. The `--show-result JOBID` mode reads
the result without GPU work and omits the long protected-hash dictionary.
[Slurm reproduction commands and success criteria](../README.md#e72-cycles-speed-complete).

The reviewed result and accounting meet the success criteria. E7 is complete;
E4.1 ground truth and local visual review passed below.

## E4.1 orbit ground truth (complete)

[Protocol](orbit.py), [standard-Python supervisor](../cluster/render_orbit.py),
[Blender worker](../cluster/render_orbit_worker.py). Follow
[Slurm reproduction and success criteria](../README.md#e41-orbit-ground-truth-complete).

User-reported **PASS**, job **973453**, **xgph14 / A100 MIG 3g.40gb**, Slurm
**COMPLETED / 0:0**, **7 min 26 s**. Base test ID **1**; all **96 new frames**
fully visible and within the training framing margin. All native RGB16 frames
decoded outside Blender and both cache arrays passed. **12/12 supervisor** and
**41/41 standalone** tests passed without skips. Output **91.22 MiB**.

[Reported result](../report/orbit_ground_truth_973453.reported.json),
[local review/evidence limits](../report/orbit_ground_truth_973453.review.json).
Four source hashes match; 24 prior E1/E6/E7 source hashes remain unchanged.
Protocol/settings, counts, cache shapes/dtypes/ranges and contract identities
match. Raw arrays/full-resolution frames and manifest bytes were not retrieved.
The separately authorized preview copy and local visual review **passed**:
RGB **512x384**, **159,026 bytes**, SHA256 matches the audit. All twelve
0,30,...,330-degree views show the upright, fully framed dragon and visible floor
contact/shadows, without blank/corrupt panels or apparent gross orientation issues.
[Visual-review evidence](../report/orbit_truth_visual_973453.local.json),
[local preview](../outputs/orbit_review/truth_preview.png).
This static sample does not establish 96-frame continuity or absence of flicker.
E4.1 ground truth and E4.2 predictions/metrics are complete; plots/videos and media review are complete (975549), with user-confirmed playback.

Choose the lowest two-light test ID after checking its complete metadata prefix
against cached source hashes. Preserve lights/order, ambient and roughness.
Use radius **4.1**, elevation **31 degrees**, focal length **45 mm**, derived
height **2.111656107**; 96 azimuths `i*3.75`, zero roll and origin-facing camera.
These choices precede any orbit predictions or quality scores. Check all 96
bounding boxes before rendering; stop on clipping without adapting the camera.

Render 512px RGB16 PNG through frozen helpers and CUDA. The existing standalone
Python/OIIO interpreter then decodes all 96 files and applies the unchanged cache
preprocessing outside Blender. Save uint8 `(96,128,128,3)` images and float32
`(96,62)` inputs for both models to share. The 12-frame truth contact sheet is
for visual review; preview layout does not transform the stored training-size images.

Local **12/12 tests passed, zero skips**; Python 3.10 syntax and the Slurm guard
passed. Cluster native/framing checks passed. The standalone audit also passed
the existing encoding/preprocessing tests: **41 tests, zero skips**.
Commit markers bind each rendered PNG/JSON to the immutable orbit contract;
resubmission verifies completed frames and preserves incomplete files separately.
The rendering/audit stage does not load models or compute prediction metrics. The later user-approved preview transfer and local visual review are documented above.

## E4.2 orbit predictions and metrics (complete)

[Protocol/metrics](orbit_prediction.py), [CUDA runner](orbit_prediction_runner.py),
[Slurm entry](../cluster/evaluate_orbit.py).
[Reproduction and success criteria](../README.md#e42-orbit-predictions-and-metrics-complete).

User-reported **PASS**, **975301**, **xgph12 / A100 MIG 3g.40gb**, Slurm
**COMPLETED / 0:0**, **11 s**. All **33 tests passed without skips**. Both models
scored the same 96 frames and 95 pairs; 26 fresh calls included the two exact
first-batch repeats. Original EMA and ground-truth identities match.

| Model | Mean frame PSNR (dB) | E_temp |
|---|---:|---:|
| Query-token EMA 40000 | 39.260050 | 0.0039459310 |
| FiLM Conv EMA 22000 | 32.830981 | 0.0058781655 |

[Reported result](../report/orbit_predictions_975301.reported.json),
[summary CSV](../report/orbit_predictions_975301.reported.csv),
[review/evidence limits](../report/orbit_predictions_975301.review.json).
Four new and 28 prior source hashes match. Local checks cover protocol, identities,
counts, bounds and reported extremes; full row/prediction arrays and manifests
were not retrieved. Saved-array rescoring and unchanged inputs are reported by
the matching runner. On this trajectory, query-token's mean PSNR is 6.429069 dB
higher and E_temp is 32.87% lower; subsequent E4.3 media review passed, including user-confirmed playback. Output 36.10 MiB.

Use the original fixed EMA checkpoints (query-token 40000 / FiLM 22000) and
reviewed orbit cache, verifying hashes and provenance before inference. Both
models run sequentially in one typed GPU job with E1 float32 batch-8 inference
settings. Targets use the existing CUDA uint8/255 normalization. Each fresh model
makes 12 primary calls and one first-batch exact-repeat control. Preserve raw
float32 BCHW outputs; do not rerender or re-evaluate the original test/OOD splits.

Compute all 96 per-frame PSNRs with unchanged E1 code. Temporal error casts both
float32 sequences to float64 before signed differences and averages absolute
change discrepancies over **95 pairs**, 0->1 through 94->95, without closing the
orbit. Save raw predictions and per-frame/per-pair JSON/CSV, then recompute scores
from the saved arrays, with 1e-12 float tolerance and original scores preserved. Resume only verified completed model artifacts; preserve
incomplete outputs. The ground-truth directory stays read-only.

Local **12 passes / 6 numerical skips**; Python 3.10 syntax and Slurm guard pass.
Prior 28 evaluation/ground-truth source hashes remain unchanged. Cluster passed
**33 tests without skips** before inference, including independent scalar vs
vectorized metrics and precision/denominator/sign/order checks. Both saved
prediction arrays reproduced their metrics; no local package installation.

Output is separate: `outputs/orbit/e4_predictions_v1/`, with per-job
`outputs/orbit/prediction_result_JOBID.json`. Both prediction arrays total about
36 MiB plus small score metadata. The original numerical-stage `E4_complete=false` predates subsequent video
and plot delivery; neither starts in this substep.

## E4.3 orbit plot and videos (complete)

[Media helpers](orbit_media.py), [CPU entry](../cluster/make_orbit_media.py),
[Slurm commands and result review](../README.md#e43-orbit-plot-and-videos-complete).

Verify the completed E4.2 contract/manifests, predictions, full frame/pair score
rows and original truth cache. Run on Slurm `normal` with existing vipe
NumPy/Pillow/matplotlib and system FFmpeg/ffprobe; no torch/Blender import,
model loading, inference or new image metrics. Missing encoders stop before
exports; no installation fallback.

Each model gets a **96-frame, 12 fps, 8-second** labeled video: truth/prediction/
absolute error x4, clipped at fixed scale, native 128px panels at 3x nearest
zoom. Reuse frozen E3 display code. Keep a remote FFV1 lossless RGB master and
fully decode all 96 frames to verify exact source pixels. Export H.264 High
YUV420p MP4 for submission, with explicit range/matrix/transfer metadata, and
fully validate its frames/timestamps/decoding. Compression RGB differences are
codec QA, not model metrics. No interpolated or duplicated closing frame.

The plot shows all saved PSNRs for both models at common scales, with azimuth
and E_temp annotation; export PNG 1800x1000 and SVG. Review assets include
12-view triptych contact sheets, decoded MP4 frames 0/48/95, and complete score
CSVs. A **19-member review ZIP** excludes remote lossless masters and raw dataset
images. Generated bundle: **6,698,762 bytes (6.39 MiB)**, SHA256
`98d38f18978d0af1c4aff9f57cca5d91b5eb60f386b13a6ec1d0f08fc071ad89`.
Remote: `outputs/orbit/e4_media_975549/review_bundle.zip`; local destination after
user consent (completed): `outputs/orbit_review/e4_media_975549/review_bundle.zip`.

Local **18 passes / 4 numerical/plotting skips** across 22 tests; Python 3.10
syntax and Slurm guard passed, 35 prior source hashes unchanged. The existing
local FFmpeg/ffprobe passed a **synthetic-only 96-frame encode/decode** check,
including exact lossless RGB, delivery frame rate/PTS/count and color tags.
Actual cluster export **975549 passed all 22 tests without skips**, Slurm
**COMPLETED / 0:0**, CPU `xcnf8`, **40 seconds**. Both masters report 96 exact
RGB frames; both MP4s report 96 fully decoded frames, all PTS checked, 12 fps
and 8 seconds. Scores/checkpoints/protected inputs match the previous stage;
no inference/rendering. [Reported export](../report/orbit_media_975549.reported.json),
[automated result review](../report/orbit_media_975549.review.json).
Local ZIP/manifest and all 18 payload hashes passed; both videos fully decode
with all 192 RGB hashes matching cluster records. All 192 PSNR / 190 pair CSV
rows reproduce original summaries. Plot, two contact sheets and six decoded
keyframes passed sampled static inspection. [Local review](../report/orbit_media_975549.local.json).
The user confirmed both clips play completely without obvious abnormalities.
E4 is complete in the final local review; original generation-time records
retain their earlier false completion fields.

See [FFmpeg timestamp modes](https://ffmpeg.org/ffmpeg.html#Advanced-options),
[frame/color metadata](https://ffmpeg.org/ffmpeg-filters.html#setparams-1) and the
[FFV1 specification](https://github.com/FFmpeg/FFV1/blob/master/ffv1.md).

## Later steps

- E1-E7 evidence is complete. Await explicit authorization for final report
  assembly and submission packaging; no new experiments are required for E4.

No test-based model/hyperparameter selection or repeated test tuning is allowed.
