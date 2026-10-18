# Evaluation

Current step: **E3 generation (971455), local transfer and visual review complete**.
Formal training, readiness (971044) and E1/E2/E5 (971300) passed. The user has
authorized E3, reusing saved test predictions. E4/E6/E7 remain later steps.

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
below has passed generation and visual review. E4/E6/E7 still await later authorization.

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
E3 artifacts are ready for final report layout; E4/E6/E7 remain pending.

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

## Later authorized steps

- E6/E7: reverse active light slots for the required separate permutation
  inference; benchmark batch 1
  and batched inference with CUDA synchronization and compare to Cycles.
- E4: use the first test record with exactly two lights, render the prescribed
  96-frame orbit, apply the existing preprocessing, and produce predictions,
  three-panel videos, per-frame PSNR and temporal error for both models.

No test-based model/hyperparameter selection or repeated test tuning is allowed.
Final report/video assembly follows the completed evaluation evidence.
