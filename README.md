<h1 align="center">Neural Rendering: Replacing a Path Tracer for One Scene</h1>

<p align="center"><b>CP4281 (AI for Graphics, AY2026/27 Semester 1) Assignment 3</b></p>

<p align="center">
  <a href="as3_submission/REPORT.pdf"><img alt="Report (PDF)" src="https://img.shields.io/badge/Report-PDF-B31B1B?style=for-the-badge&logo=adobeacrobatreader&logoColor=white"></a>
  <a href="REPORT.md"><img alt="Report (Markdown)" src="https://img.shields.io/badge/Report-Markdown-24292F?style=for-the-badge&logo=markdown&logoColor=white"></a>
  <a href="as3_submission/query_token_orbit.mp4"><img alt="Demo video" src="https://img.shields.io/badge/Demo-Video-0369A1?style=for-the-badge"></a>
</p>

<p align="center">
  <img alt="Python 3.10" src="https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="PyTorch 2.7" src="https://img.shields.io/badge/PyTorch-2.7-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
  <img alt="Blender 5.0 Cycles" src="https://img.shields.io/badge/Blender-5.0_Cycles-F5792A?style=flat-square&logo=blender&logoColor=white">
  <img alt="Slurm A100" src="https://img.shields.io/badge/Slurm-A100-76B900?style=flat-square&logo=nvidia&logoColor=white">
  <img alt="LPIPS" src="https://img.shields.io/badge/LPIPS-VGG-555555?style=flat-square">
</p>

<p align="center">
  <img src="docs/demo/orbit_comparison.gif" alt="Camera orbit: ground truth, prediction and error for both models" width="85%">
</p>
<p align="center"><sub>Prescribed 96-frame camera orbit. Each row shows Cycles ground truth, the network prediction and the absolute error (×4).<br>
Top: query-token transformer · Bottom: FiLM convolutional decoder &nbsp;·&nbsp;
<a href="as3_submission/query_token_orbit.mp4">▶ Transformer video</a> · <a href="as3_submission/film_conv_orbit.mp4">▶ FiLM video</a></sub></p>

This project learns to replace a path tracer for one fixed scene. Given camera, lighting and material parameters, a neural network produces the image of a Stanford dragon that Blender Cycles would render. A reproducible pipeline generated 12,500 calibrated image/parameter pairs. Two renderers were then trained and evaluated on held-out, out-of-distribution and orbit tests.

## Contents

- [Highlights](#highlights)
- [Report](#report)
- [Reproduction guide](#reproduction-guide)
  - [0. Setup](#0-setup)
  - [Part 1: Generate the data](#part-1-generate-the-data)
  - [Part 2: Train the neural renderer](#part-2-train-the-neural-renderer)
  - [Optional tasks: Remove artifacts](#optional-tasks-remove-artifacts)
  - [Submission](#submission)

## Highlights

- **Data generation.** A deterministic Blender/Cycles generator produced 12,500 renders (10,000 train, 1,000 validation, 1,000 test, 500 higher-viewpoint OOD). It includes exposure calibration, JSON records checked by re-rendering (within one 16-bit step), and full dataset statistics.
- **Two neural renderers.** The required query-token transformer is compared with a FiLM convolutional decoder. FiLM pools the lights as a set, so its output does not depend on light order.
- **Results.** Both models beat the mean-image and nearest-neighbour baselines. The transformer gives better quality on the test, OOD and orbit splits, and FiLM is faster.

| Model | Test PSNR | Inference (batch 64) | Speed-up vs 128 px Cycles |
|---|---:|---:|---:|
| Query-token transformer | **38.44 dB** | 9.5 ms / image | 137× |
| FiLM conv decoder | 32.33 dB | 1.0 ms / image | 1,254× |

- **Optional: artifact removal.** A residual refiner was tried and is reported honestly. It gave small validation gains, but it did not clearly remove the artifacts.

## Report

The 27-page [report (PDF)](as3_submission/REPORT.pdf) covers the scene and generator, calibration history, dataset statistics and reproducibility (Part 1), the input encoding, both architectures, training and evaluations E1–E7 (Part 2), and the optional refiner. The Markdown source is [REPORT.md](REPORT.md).

---

## Reproduction guide

This section is the original project log, with the commands for every stage. See [assignment3.md](assignment3.md) for the full specification.

**Status:** complete and submitted on 19 October 2026. The optional residual-refiner attempt is documented with mixed validation results; successful artifact removal is not claimed.

### 0. Setup

Rendering and training run on the NUS SoC cluster; local Windows is used for development and reviewing results.

| Item | Project environment |
|---|---|
| Remote project | `/home/h/hongshan/cp4281/as3` |
| Renderer | Blender 5.0.1, Cycles CUDA; `tools/blender-5.0.1-linux-x64/blender` |
| Verified render allocation | Slurm `gpu` partition, `gpu:a100-40:1` (approximately 40 GB usable A100 MIG memory) |
| Mesh | `assets/dragon_recon/dragon_vrip.ply`; 437,645 vertices, 871,414 triangles |
| Data storage | 11.39 GB / 10.61 GiB for formal PNG/JSON pairs; allow additional space for tools, pilots, caches and checkpoints |
| Training environment | Reuse `~/miniconda3/envs/vipe`: Python 3.10.20, torch 2.7.0+cu128, torchvision 0.22.0+cu128, lpips 0.1.4; basic compute-node checks passed (user-reported jobs 957726, 959584). Use its absolute interpreter path with `-s`; default `/usr/bin/python3` has no torch |
| Perceptual-loss readiness | Cached standard LPIPS-VGG v0.1 passed offline float32 forward/backward on 128x128 synthetic images, job 960313; use project-local `TORCH_HOME` |

Blender and the mesh are already installed remotely. Sources: [Blender 5.0 releases](https://download.blender.org/release/Blender5.0/) and [Stanford dragon](https://graphics.stanford.edu/pub/3Dscanrep/dragon/). Future downloads/installations require confirming necessity and destination with the user.

Upload code from **local Windows PowerShell** when needed:

```powershell
scp -r *.py scene_config.json README.md calibration cluster soc-cluster:/home/h/hongshan/cp4281/as3/
```

All subsequent shell commands below run in the **cluster Linux terminal**, from the project root. Blender must run on a Slurm compute node: it crashes on the login node. Use a typed GPU request; the generic `gpu:1` probe did not expose a working GPU.

```bash
cd /home/h/hongshan/cp4281/as3
bash cluster/check_cuda.sh
```

### Part 1: Generate the data

**Pipeline:** fixed scene -> deterministic sampling -> smoke test -> exposure calibration -> formal rendering -> JSON re-render checks -> dataset statistics and visual review.

#### 1.1 Fixed scene

Implemented in [generate.py](generate.py); frozen settings in [calibration/scene_config.json](calibration/scene_config.json).

- Full-resolution dragon rotated by `[90, 0, 0]` degrees, centered and normalized into `[-1, 1]^3`, standing on a floor at its lowest vertex.
- Principled dragon material: metallic 0, linear RGB `(0.45, 0.60, 0.85)`; floor RGB `(0.55, 0.55, 0.55)`, roughness 0.5.
- Perspective camera: 36 mm horizontal sensor, no depth of field. White world background with sampled ambient strength.
- Cycles CUDA, **512x512**, **128 samples**, adaptive threshold **0.01**, denoising enabled; AgX, exposure 0, opaque **16-bit RGB PNG**.

#### 1.2 What to randomize

[sampler.py](sampler.py) uses independent uniform draws within these ranges, before camera rejection and light-energy scaling:

| Parameter | In-distribution sampling |
|---|---|
| Camera azimuth / elevation / radius | 0-360 deg / 12-50 deg / 3.4-4.8 |
| Focal length | 36-54 mm |
| Ambient strength | 0.10-0.35 |
| Dragon roughness | 0.20-0.85 |
| Number of lights | Discrete uniform, 1-4 |
| Light azimuth / elevation / radius | 0-360 deg / 20-75 deg / 2-4 |
| Light energy | `Uniform(45, 180) / sqrt(light_count)` W per light |
| Light color | Each linear RGB channel uniform in 0.75-1.0 |
| Square light size | 0.40-1.20 |

Cameras and lights point at the origin with zero roll and remain above the floor. Camera proposals are rejected unless the projected dragon bounding box has a 3% frame margin and occupies at least 35% of the frame along its largest dimension; at most 1,000 attempts are allowed. Thus accepted camera parameters are conditioned on framing.

**OOD changes only camera elevation to 60-70 deg**, disjoint from the training range, to test extrapolation to higher viewpoints. Individual light energy has an unconditional possible range of **22.5-180 W**, relevant to later input normalization.

#### 1.3 Generator requirements and reproduction

The global seed is **4281**. Each sample uses the first eight SHA-256 bytes of `global_seed:split:sample_id` as its random seed. Every PNG has a matching JSON containing camera, world, material and all light parameters, plus config/render settings, mesh hash, geometry and Blender version.

[dataset_jobs.py](dataset_jobs.py) freezes generator sources, config and mesh hashes under `outputs/final_render/`. Formal generation uses 25 chunks of 500 images, with at most two concurrent GPU tasks. Re-running the submission helper resumes incomplete chunks; valid pairs are preserved and partial pairs are moved aside for regeneration.

```bash
# Submit formal rendering; rerun after failed jobs finish to resume.
bash cluster/submit_dataset.sh
squeue -u "$USER" -n as3_final

# After the array finishes:
python3 outputs/final_render/source/dataset_jobs.py status
python3 outputs/final_render/source/dataset_jobs.py verify
```

Re-render one sample directly from its JSON into a separate destination:

```bash
srun --partition=gpu --gres=gpu:a100-40:1 --cpus-per-task=4 --mem=16G --time=00:10:00 \
  tools/blender-5.0.1-linux-x64/blender -b --factory-startup --python-exit-code 1 \
  --python outputs/final_render/source/generate.py -- \
  --mesh assets/dragon_recon/dragon_vrip.ply \
  --rerender-json data/final/train/metadata/00000979.json \
  --output-file outputs/manual_rerender/00000979.png --device CUDA
```

#### 1.4 Pilot runs and exposure calibration

| Stage | Action and outcome |
|---|---|
| Smoke, 5 images | 64x64, 4 samples, no denoising; established end-to-end rendering. Found and fixed floor intersection using normalized world-space vertices. |
| Orientation diagnostics | Compared three rotations from two views; selected `[90, 0, 0]` for an upright dragon. |
| Pilot 1, 100 images | Full-quality renders; exposure targets passed. |
| Final pilot, 200 images | Added IDs 100-199 without changing settings or existing pairs. Numeric and visual checks passed; config frozen. |

| Pilot | Median image mean | P05 | P95 | Images with >1% saturated values |
|---|---:|---:|---:|---:|
| 100 images | 0.589227 | 0.476946 | 0.665368 | 0% |
| 200 images | 0.588852 | 0.444187 | 0.656017 | 0% |
| Required final targets | 0.40-0.60 | >=0.20 | <=0.80 | <=1% |

Reported pixel measurements use native uint16 PNG RGB divided by 65535 in float64, without linearization or alpha; saturation means a channel value above 0.98. Standalone Python reanalysis confirmed both pilots. Final visual review confirmed an upright, framed dragon distinguishable from the floor. No exposure retuning was needed between the 100- and 200-image pilots.

To reproduce the pilot sequence with the current upright config:

```bash
bash cluster/smoke_test.sh
bash cluster/pilot_round.sh pilot_01 100
bash cluster/analyze_pilot.sh pilot_01
bash cluster/extend_pilot.sh
```

Review the results before formal rendering. The existing [calibration/result.json](calibration/result.json) records the completed calibration; [final pilot artifacts](outputs/smoke_review/pilot_final/) preserve statistics and visual-review evidence.

#### 1.5 Final dataset and results

All **12,500 original PNG/JSON pairs** were decoded and checked, with **12,500 distinct deterministic seeds**.

| Split | Images | Median image mean | P05 | P95 | Saturated images* | Camera elevation |
|---|---:|---:|---:|---:|---:|---|
| Train | 10,000 | 0.577713 | 0.461244 | 0.660475 | 0 | 12.000-49.990 deg |
| Validation | 1,000 | 0.581430 | 0.462010 | 0.660198 | 0 | 12.053-49.991 deg |
| Test | 1,000 | 0.576712 | 0.459363 | 0.664153 | 0 | 12.003-49.994 deg |
| OOD | 500 | 0.648433 | 0.528157 | 0.720434 | 0 | 60.058-69.974 deg |

*Images with more than 1% of RGB values above 0.98. OOD statistics describe the shifted distribution; they are not used to retune calibration.

Five random training samples were re-rendered from JSON; all exceed the approximately 40 dB requirement, with originals unchanged:

| Train ID | PSNR (dB) |
|---|---:|
| 979 | 115.148439 |
| 547 | 115.431364 |
| 6492 | 115.624191 |
| 1917 | 115.123268 |
| 9940 | 115.347749 |

Maximum channel difference was exactly one 16-bit quantization step (`1/65535`). PSNR uses full-resolution native uint16 RGB normalized to `[0, 1]` in float64, with no linearization. These are the standalone reanalysis values used for the report; earlier Blender float32-loader values remain in the original logs. All eight random/extreme preview sheets passed visual review, covering **146 unique samples**; this is a sampled visual check, alongside full numerical checks.

Run verification and analysis in order, waiting for each submitted job to finish:

```bash
bash cluster/submit_repro.sh
# After reproduction completes:
cat outputs/repro_check/result.json
bash cluster/submit_dataset_stats.sh gpu:h100-47:1
# After statistics completes:
cat outputs/dataset_stats/dataset_report.md
# Recheck all pixel statistics, distributions and five PSNRs outside Blender:
bash cluster/submit_part1_audit.sh
# After the audit completes (authoritative native-integer pixel measurements):
cat outputs/part1_external_audit/result.json
```

#### 1.6 Deliverables and saved artifacts

| Artifact | Location |
|---|---|
| Formal images and JSON (cluster only) | `data/final/{train,validation,test,ood}/{images,metadata}/` |
| Frozen rendering provenance and logs (cluster) | `outputs/final_render/` |
| Re-render results and logs (cluster) | `outputs/repro_check/` |
| Full statistics and preview sheets (cluster) | `outputs/dataset_stats/` |
| Local copied report | [dataset_report.md](outputs/smoke_review/dataset_stats/dataset_report.md) |
| Local parameter distributions and per-image statistics | `outputs/smoke_review/dataset_stats/{split}/` |
| Local final review and artifact hashes | [review_result.json](outputs/smoke_review/dataset_stats/review_result.json) |
| Standalone analysis result (cluster) | `outputs/part1_external_audit/result.json` |
| Local transcription of the user-reported standalone result | [part1_external_result.reported.json](report/part1_external_result.reported.json) |

The [Part 1 evidence audit](report/part1_readiness.md) maps every report requirement to saved results and records sampling rationales and calibration history. Standalone analysis passed with Python 3.11.13, NumPy 1.26.4 and OpenImageIO 3.0.9.1, with no Blender process: all 12,500 pairs, 124 parameter distributions, both pilots and five re-renders passed. Maximum per-image mean difference from the earlier loader was only `6.17e-9`. No new installation or rendering was needed. The local transcription preserves the user's pasted result; the original result, request and job log remain on the cluster.

The final report assembles the distribution figures from saved evidence. Raw dataset images must not be submitted.

### Part 2: Train the neural renderer

**Complete:** both models trained for 40,000 updates; all E1-E7 results and E4 media are available. The full [report](REPORT.md) covers both parts and passed the assignment-content check; the exported PDF is in [as3_submission/](as3_submission/).

**Pipeline:** fixed 62-D encoding -> one-time 128px cache -> two independent training runs -> validation-selected EMA checkpoints -> E1-E7 evaluation -> report and videos.

All commands in Part 2 run in the **cluster Linux terminal**, from the project root. They document the completed frozen run; no resubmission is needed. Preserve existing data/checkpoints/results. The helpers validate recorded provenance and reuse or reject existing outputs rather than overwrite them. Wait for each prerequisite job to finish before continuing.

```bash
cd /home/h/hongshan/cp4281/as3
CP4281_PYTHON=/home/h/hongshan/miniconda3/envs/vipe/bin/python
export TORCH_HOME="$PWD/.cache-training/torch"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
```

Training/evaluation use existing Python 3.10.20, PyTorch 2.7.0+cu128, torchvision 0.22.0+cu128, LPIPS 0.1.4 and NumPy 2.1.2. LPIPS-VGG uses the verified local VGG16 backbone in `.cache-training/torch/hub/checkpoints/` and the calibration weights bundled with LPIPS; no automatic downloads. Cache construction uses the separate Blender-bundled Python 3.11.13 with NumPy 1.26.4 / OpenImageIO 3.0.9.1, outside Blender.

#### 2.1 Input encoding

[encoding.py](encoding.py) returns float32 `(62,)`: camera/global values (10) plus four light slots (13 each). Constants come from the frozen training ranges and are identical for every split.

| Indices | Encoding |
|---|---|
| 0-2 | Camera xyz / **D=4.8** |
| 3-6 | Camera quaternion xyzw; negate only when w < 0 |
| 7 / 8 / 9 | Focal length 36-54 mm / ambient 0.10-0.35 / roughness 0.20-0.85, each linearly mapped to [0,1] |
| 10-61 | Four slots: active flag, xyz / 4.8, canonical xyzw, normalized actual energy, unchanged linear RGB, normalized square size |
| Light energy / size | Map **22.5-180 W** / **0.40-1.20** to [0,1]; empty slots are entirely zero |

Actual light power is `Uniform(45,180)/sqrt(light_count)`, so 45 W is not its global lower bound. No variable was sampled log-uniformly. Preserve JSON light order; do not clip or refit OOD inputs. OOD changes camera elevation, which is represented through position/orientation, so its encoded values can still lie in [-1,1].

All 12,500 records passed shape, active-count, finite-value and range checks; quaternion sign and zero-padding behavior are unit-tested. Full cache construction below also runs the encoding tests.

#### 2.2 Data pipeline

[preprocessing.py](preprocessing.py) reads native 512px uint16 RGB with OpenImageIO, averages each 4x4 area in uint64, then quantizes once to uint8 at 128px. It applies no extra gamma/color transform, orientation change or augmentation. The same preprocessing is used for E4. Debugging uses 64px.

Each `data/cache128/{train,validation,test,ood}/` contains `images.npy` (uint8 NHWC), `inputs.npy` (float32 N x 62), source identities and a manifest; row i corresponds to sample ID i. Counts are 10,000 / 1,000 / 1,000 / 500. Arrays total **617,500,000 bytes**, including **494,000,000 bytes** for training. All four caches and 40 tests passed; originals remained unchanged. [Cache result](report/cache_build_result.reported.json).

```bash
mkdir -p outputs/cache_build
sbatch --job-name=as3_cache --partition=normal --cpus-per-task=2 \
  --mem=4G --time=01:00:00 --output=outputs/cache_build/build_%j.log \
  --wrap="tools/blender-5.0.1-linux-x64/5.0/python/bin/python3.11 -B -u cluster/build_cache.py"
# After completion:
cat outputs/cache_build/result_JOBID.json
```

#### 2.3 Models

Both models map one 62-D input to a deterministic **3 x 128 x 128** RGB image in one forward pass, with sigmoid output and no dropout.

| Component | Model 1: query-token transformer | Model 2: FiLM convolutional decoder |
|---|---|---|
| Implementation | [models/query_token.py](models/query_token.py) | [models/film_conv.py](models/film_conv.py) |
| Conditioning | Seven tokens: camera (8), ambient (1), roughness (1), four shared-MLP light tokens (13); learned slot embeddings | Global 10-D MLP and shared light MLP; active-masked light sum, normalized count and fused 256-D condition |
| Spatial representation | 1,024 learned queries on a 32x32 grid plus fixed 2-D sine-cosine positions | Learned 512-channel 8x8 feature seed |
| Decoder | 10 cross-attention -> self-attention -> MLP blocks; width 384, 6 heads; pre-LayerNorm, Q/K RMSNorm, MLP expansion 4 | Five FiLM-conditioned residual blocks, GroupNorm/SiLU, channels 512/256/128/64/32; four 2x feature replications followed by convolutions |
| RGB head | Linear projection to 4x4x3 patches, reassembled spatially | Spatial 3x3 convolution |
| Parameters | **24,693,040** | **17,466,499**, below 50M |

Model 2 uses spatial convolutions to share information across neighboring output pixels and FiLM to condition features on the scene. Masked light pooling removes dependence on slot order mathematically, subject to floating-point rounding. These are design motivations; no controlled ablation established that they remove quilting or explain all accuracy differences. Synthetic forward/backward checks passed in float32 and bfloat16 for both models; checkpoint recovery was checked at 64px.

#### 2.4 Training

The models trained from fresh initialization in **separate Slurm jobs**, using only train/validation caches. Resource profiling selected micro-batch 64 for both; effective batch remained 64. [Frozen configs](training/configs/), [training/recovery details](training/README.md).

| Setting | Both models |
|---|---|
| Resolution / steps / batch / seed | 128x128 / 40,000 / 64 / 4281 |
| Loss | L1 + 0.15 x LPIPS-VGG; L1 on [0,1], LPIPS on [-1,1] |
| Optimizer | AdamW, LR 2e-4, weight decay 0.01, betas (0.9,0.999); gradient norm clipped at 1.0 |
| Schedule | 1,000-step linear warmup, then cosine decay to 1e-5 (5% of peak) |
| Precision | bfloat16 model autocast; float32 loss; deterministic algorithms, TF32 disabled |
| EMA / selection | Decay 0.999; full validation PSNR every 2,000 updates; keep best EMA |
| Recovery | Full state every 1,000 updates; online/EMA/optimizer/RNG/shuffle state restored from `latest.pt` |

| Model | Training job / elapsed | Best validation PSNR | Selected EMA under `checkpoints/` |
|---|---|---:|---|
| Query-token | 969358 / 05:15:59 | 38.393374 dB | `query_token_v1/best_step_00040000.pt` |
| FiLM | 969359 / 04:30:57 | 32.313426 dB | `film_conv_v1/best_step_00022000.pt` |

Both completed 40,000 updates with Slurm **COMPLETED / 0:0**. The FiLM checkpoint was selected at step 22,000 despite training to 40,000. Full validation rescoring reproduced both best scores exactly. Formal test/OOD metrics were computed after selection, with no test-driven checkpoint or hyperparameter changes. [Completion](report/training_completion_969358_969359.reported.json), [EMA verification](report/evaluation_check_971044.reported.json).

```bash
# Fresh runs only, when no completed run exists; submits both independent jobs:
/usr/bin/python3 -B -u cluster/submit_training.py
# Progress and final invocation records:
cat checkpoints/{query_token,film_conv}_v1/progress.json
cat checkpoints/{query_token,film_conv}_v1/last_invocation.json
# For one stopped run with latest.pt, resume instead of starting fresh:
/usr/bin/python3 -B -u cluster/submit_training.py --model query_token --resume
# Use --model film_conv for the other model.
```

#### 2.5 Evaluation

All E1-E7 evaluations use the **same validation-selected EMA checkpoints**. Quality inference is float32, batch 8, eval/inference mode, deterministic algorithms, TF32 disabled and automatic SDPA. Targets are cached uint8 / 255; predictions remain unquantized float32.

PSNR uses float64 RGB MSE per image, then averages image PSNRs; MSE floor 1e-12 caps identity at 120 dB. SSIM uses an 11x11 Gaussian window, sigma 1.5, population covariance and data range 1, averaged over RGB. LPIPS is raw VGG v0.1 distance on [-1,1], without the training multiplier. Baselines use the mean of all training images and the nearest training sample by Euclidean distance in the fixed 62-D encoding. [Metric implementation](evaluation/metrics.py), [detailed protocols](evaluation/README.md).

##### E1: Metrics and baselines

| Split | Predictor | PSNR (dB) | SSIM | LPIPS |
|---|---|---:|---:|---:|
| Test, 1,000 | Mean training image | 20.518474 | 0.813536 | 0.408113 |
| Test | Nearest training input | 20.962814 | 0.773760 | 0.236313 |
| Test | Query-token | **38.442125** | **0.975137** | **0.025568** |
| Test | FiLM | 32.334418 | 0.939617 | 0.070650 |
| OOD, 500 | Mean training image | 18.249227 | 0.845001 | 0.416844 |
| OOD | Nearest training input | 19.468438 | 0.786239 | 0.280723 |
| OOD | Query-token | **33.056930** | **0.928643** | **0.090520** |
| OOD | FiLM | 27.966067 | 0.887415 | 0.182889 |

Both networks outperform both baselines on all three overall metrics. Query-token leads FiLM on all three. [Full-precision results](report/evaluation_metrics_971300.reported.json), [overall CSV](report/evaluation_metrics_971300.reported.csv).

E1/E2/E5 run together:

```bash
mkdir -p outputs/evaluation
sbatch --job-name=as3_e125 --partition=gpu --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=16G --time=01:00:00 --output=outputs/evaluation/metrics_%j.log \
  --wrap="$CP4281_PYTHON -B -s -u cluster/evaluate_metrics.py"
```

##### E2: Light count

| Test lights | Count | Model | PSNR (dB) | SSIM | LPIPS |
|---|---:|---|---:|---:|---:|
| 1 | 254 | Query-token | 37.864345 | 0.975186 | 0.023619 |
| 1 | 254 | FiLM | 33.432693 | 0.945370 | 0.055531 |
| 2 | 253 | Query-token | 37.812040 | 0.973680 | 0.025956 |
| 2 | 253 | FiLM | 31.346626 | 0.933092 | 0.079004 |
| 3 | 264 | Query-token | 38.887976 | 0.975332 | 0.026360 |
| 3 | 264 | FiLM | 32.098621 | 0.938342 | 0.075697 |
| 4 | 229 | Query-token | 39.265110 | 0.976469 | 0.026387 |
| 4 | 229 | FiLM | 32.479395 | 0.941915 | 0.072372 |

Query-token leads on every light-count group; both models beat the baselines on all three group metrics. Overall results match count-weighted group means. FiLM accuracy is not monotonic in light count; these observational groups do not isolate a causal light-count effect. [All groups/baselines, including OOD](report/evaluation_light_counts_971300.reported.csv).

##### E3: Qualitative results

Each model has **8 common random test samples and its 4 lowest-PSNR samples**, displayed as truth / prediction / clipped absolute error x4. Random IDs: 734, 61, 34, 405, 119, 621, 367, 995. Worst IDs: query-token 657/519/526/923; FiLM 858/830/514/58. Selection was fixed from saved E1 scores; figures required no new inference.

Reviewed figures: [query-token PDF](outputs/qualitative_review/e3_v1/query_token/comparisons.pdf), [FiLM PDF](outputs/qualitative_review/e3_v1/film_conv/comparisons.pdf); PNG pages and native triptychs are in the same model directories. Query-token generally preserves silhouettes, horns/ridges and shading more closely. FiLM shows softer detail and broader floor/shadow residuals. Worst cases retain the object but expose contour and cast-shadow errors. These are observations of the fixed selections. [Selection/metrics](report/qualitative_generation_971455.reported.json), [visual review](report/qualitative_review_971455.local.json).

```bash
mkdir -p outputs/qualitative
sbatch --job-name=as3_e3 --partition=normal --cpus-per-task=2 \
  --mem=4G --time=00:10:00 --output=outputs/qualitative/figures_%j.log \
  --wrap="$CP4281_PYTHON -B -s -u cluster/make_qualitative.py"
```

<a id="e43-orbit-plot-and-videos-complete"></a>

##### E4: Orbit video

Use the **first two-light test sample, ID 1**, keeping its lights/order, ambient and roughness. Render 96 frames at azimuth `i*3.75` degrees (0-356.25), radius **4.1**, elevation **31 degrees**, height **2.111656**, focal length **45 mm**, origin-facing with zero roll. All cameras passed framing checks. Ground truth uses frozen 512px Cycles settings and the same native-RGB16 area preprocessing as the cache.

| Model | Mean orbit PSNR (dB) | E_temp over 95 adjacent pairs |
|---|---:|---:|
| Query-token | 39.260050 | 0.003945931 |
| FiLM | 32.830981 | 0.005878165 |

`E_temp = mean_t(mean_pixels(abs((prediction[t+1]-prediction[t]) - (truth[t+1]-truth[t]))))`, with float64 differences of the original float32 images, t=0..94; exclude 95->0. On this orbit, query-token is **6.429069 dB** higher and has **32.87% lower E_temp**. This does not establish universal absence of flicker.

Final local media: [query-token MP4](outputs/orbit_review/e4_media_975549/query_token_orbit.mp4), [FiLM MP4](outputs/orbit_review/e4_media_975549/film_conv_orbit.mp4), [per-frame PSNR PNG](outputs/orbit_review/e4_media_975549/orbit_psnr.png) / [SVG](outputs/orbit_review/e4_media_975549/orbit_psnr.svg). Each MP4 is **96 frames / 12 fps / 8 seconds**, with 128px truth/prediction/error panels at 3x nearest display zoom. Lossless masters matched source RGB exactly; local MP4 full decoding matched all 192 cluster frame hashes. Static review passed and the user confirmed complete playback without obvious abnormalities. Video compression errors are separate from model metrics. [Numerical evidence](report/orbit_predictions_975301.reported.json), [completed media review](report/orbit_media_975549.local.json).

Submit these three stages separately, waiting for each to finish:

```bash
mkdir -p outputs/orbit
# 1. Ground truth, using system Python to supervise Blender and standalone analysis:
sbatch --job-name=as3_orbit --partition=gpu --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=16G --time=00:30:00 --output=outputs/orbit/render_%j.log \
  --wrap="/usr/bin/python3 -B -s -u cluster/render_orbit.py"
# 2. Both selected EMA models and numerical metrics:
sbatch --job-name=as3_orbit_eval --partition=gpu --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=16G --time=00:15:00 --output=outputs/orbit/prediction_%j.log \
  --wrap="$CP4281_PYTHON -B -s -u cluster/evaluate_orbit.py"
# 3. CPU plot/video export from saved predictions:
sbatch --job-name=as3_orbit_media --partition=normal --cpus-per-task=2 \
  --mem=8G --time=00:15:00 --output=outputs/orbit/media_%j.log \
  --wrap="$CP4281_PYTHON -B -s -u cluster/make_orbit_media.py"
```

##### E5: OOD

The E1 table places full OOD metrics beside test results. Only the camera-elevation proposal shifts from **12-50 to 60-70 degrees**; encoding constants/checkpoints are unchanged. Query-token PSNR drops **5.385196 dB**, FiLM **4.368351 dB**. Query-token retains better absolute OOD scores on every metric despite the larger PSNR drop. OOD light-count groups contain 105/128/134/133 images. No OOD-based tuning was performed.

##### E6: Light permutation

Reverse only active light slots on all **746 test samples with at least two lights**; keep empty slots and other inputs unchanged.

| Model | Original vs truth PSNR | Reversed vs truth PSNR | Original vs reversed PSNR |
|---|---:|---:|---:|
| Query-token | 38.638850 dB | 38.639905 dB | 61.157147 dB |
| FiLM | 31.960474 dB | 31.960474 dB | 120.000000 dB (cap) |

Query-token is slightly order-sensitive; its maximum pixel change is **0.051559627**. FiLM's masked-sum design is mathematically permutation invariant, but floating-point summation leaves a maximum change of **1.847744e-6**; 120 dB does not mean bitwise equality. Single-light controls were identical. [Full/group results](report/permutation_971699.reported.json), [CSV](report/permutation_971699.reported.csv).

```bash
mkdir -p outputs/permutation
sbatch --job-name=as3_perm --partition=gpu --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=8G --time=00:10:00 --output=outputs/permutation/check_%j.log \
  --wrap="$CP4281_PYTHON -B -s -u cluster/evaluate_permutation.py"
```

##### E7: Speed

Measured on the **same xgph12 A100 80GB MIG 3g.40gb** allocation identity, with approximately 40 GB usable memory, driver 580.178.04 and CUDA 12.8. Network inference is float32: 20 warmups, 100 synchronized measurements per case. Primary latency is mean wall time per image, excluding loading, transfers, encoding, IO and metrics. Batched times are divided by 64 once.

| Model | Batch | Network ms/image | Speedup vs direct 128px Cycles |
|---|---:|---:|---:|
| Query-token | 1 | 14.650070 | 88.84x |
| Query-token | 64 | 9.504706 | 136.94x |
| FiLM | 1 | 3.259919 | 399.25x |
| FiLM | 64 | 1.038261 | 1253.57x |

Cycles means: **1.301537 s/image at 128px**, **4.550375 s/image at 512px**; 16 validation scenes balanced across light counts, three repeats each, 128 samples/adaptive 0.01 and CPU denoising, two host threads. Each resolution has 48 timed renders after four warmups; setup and analysis are excluded. The 128px case matches network output dimensions; 512px is a different-resolution dataset reference. FiLM is faster while query-token is more accurate in E1/E5; no claim that 512px and 128px quality is equivalent. [Network records](report/speed_network_971879.compact.reported.json), [Cycles comparison](report/speed_cycles_972256.review.json), [full speedup CSV](report/speed_cycles_972256.reported.csv).

```bash
mkdir -p outputs/speed
# Network benchmark first:
sbatch --job-name=as3_speed --partition=gpu --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=8G --time=00:10:00 --output=outputs/speed/network_%j.log \
  --wrap="$CP4281_PYTHON -B -s -u cluster/benchmark_network.py"
# Cycles comparison uses the pinned network result 971879 and same-host hardware checks:
sbatch --job-name=as3_cycles --partition=gpu --nodelist=xgph12 --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=16G --time=00:30:00 --output=outputs/speed/cycles_%j.log \
  --wrap="/usr/bin/python3 -B -s -u cluster/benchmark_cycles.py"
```

The preserved orbit supervisor also checks the completed E7.1 record. These commands reproduce stages within the recorded project, with its existing manifests and pinned result IDs; they are not a portable launcher for a new experiment. Repeated test forwards for E4/E6/speed do not select or tune checkpoints.

#### 2.6 Deliverables and saved artifacts

| Artifact | Location |
|---|---|
| Caches (cluster) | `data/cache128/{train,validation,test,ood}/` |
| Training state, logs and validation history (cluster) | `checkpoints/{query_token,film_conv}_v1/`, `outputs/training/` |
| E1/E2/E5 saved predictions, baselines and metrics (cluster) | `outputs/evaluation/formal_v1/` |
| E3 figures, including 8 random + 4 worst/model (local) | `outputs/qualitative_review/e3_v1/{query_token,film_conv}/` |
| E4 truth/cache and raw predictions (cluster) | `outputs/orbit/e4_v1/`, `outputs/orbit/e4_predictions_v1/` |
| E4 videos, PSNR plot, score CSVs and codec records (local) | `outputs/orbit_review/e4_media_975549/` |
| E6 / E7 raw records (cluster) | `outputs/permutation/e6_v1/`, `outputs/speed/` |
| Full-precision results and reviewed evidence (local) | Linked JSON/CSV files under `report/` |

The full [REPORT.md](REPORT.md) follows assignment sections 1.1-1.6 and 2.1-2.6, including model 2's rationale, both training settings/processes and E1-E7 comparisons. It embeds the final pilot sheet, all six E3 pages, the orbit PSNR plot and the optional before/after evidence. Tables were checked against saved JSON/CSV records; validation, test, OOD and orbit results are distinguished. Diagnostic/profile losses and timings are not formal quality or E7 results. The [pre-draft submission checklist](report/submission_readiness.md) maps requirements to source evidence.

### Optional tasks: Remove artifacts

**Completed attempt; successful artifact removal was not demonstrated.** A frozen query-token renderer plus a small residual CNN gave modest validation PSNR/LPIPS/L1 gains, a slight SSIM decrease and larger absolute residual-gradient errors. Grid structure remained visible. The [report](REPORT.md) documents this mixed result separately from mandatory E1-E7; no optional test/OOD evaluation or higher-resolution experiment was performed.

[Refiner](optional_artifacts/refiner.py): six overlapping 3x3 convolutions, width 32, five SiLU activations and a 13px receptive field; RGB plus four fixed period-four sine/cosine coordinate channels. Its zero-initialized final layer starts as exact identity; output is clamp(original + float32 residual, 0, 1). **39,907 trainable parameters**, **24,732,947** including the frozen transformer. The renderer's 62-D scene input is unchanged. No resampling, normalization, dropout or augmentation.

| Training item | Recorded setting/result |
|---|---|
| Base / targets | Original query-token EMA 40000; original 128px uint8 targets / 255 |
| Prediction cache | Train/validation only; float32 NCHW at `outputs/optional_artifacts/prediction_cache_v1/`, approximately 2.16 GB; base inference float32/batch 8 |
| Steps / batch and micro-batch / seed | 5,000 / 64 / 428104 |
| Loss | L1 + 0.15 LPIPS-VGG + 0.1 first-difference matching on all horizontal/vertical edges |
| Optimizer / schedule | AdamW 2e-4, wd 0.01, betas 0.9/0.999, clip 1; 250-step warmup then cosine to 1e-5 |
| Precision / EMA | bf16 convolutions, float32 skip/loss; EMA 0.999 |
| Selection / recovery | Validation PSNR every 500 steps, including step-0 identity; earliest maximum; resumable checkpoint every 250 steps |
| Completed jobs | Cache 979062: 01:13; training 979063: 14:14, both COMPLETED / 0:0 on xgpg7 A100-PCIE-40GB |
| Selected EMA | Step 5,000: `outputs/optional_artifacts/refiner_v1/best_step_00005000.pt`; identity/hash in the linked training record |

[Training/selection](report/refiner_training_979063.reported.json), [recovery check](report/refiner_recovery_979041.review.json), [paired validation result](report/refiner_evaluation_979252.reported.json), [completed local review](report/refiner_evaluation_979252.local.json). Recovery passed 14 tests and exact saved-state equivalence. Evaluation passed four tests, reproduced the selected PSNR, and exactly reproduced all baseline scores/prediction bytes from diagnosis. Validation inference is deterministic float32/batch 8, TF32 off; no updates. The evaluation runner reported PASS; `sacct` failed with error 1054, so its terminal state/elapsed is not asserted.

| Validation metric | Original | Refined | Change |
|---|---:|---:|---:|
| PSNR (dB, higher better) | 38.3933741423 | 38.4137863517 | +0.0204122094 |
| SSIM (higher better) | 0.975232514 | 0.975209541 | -0.0000229722 |
| LPIPS (lower better) | 0.025266359 | 0.024474581 | -3.1337% |
| L1 (lower better) | 0.004964118 | 0.004900830 | -1.2749% |

Improved image counts: PSNR **839/1000**, SSIM **263/1000**, LPIPS **966/1000**, L1 **745/1000**. Pooled x/y boundary/interior residual-gradient means changed **0.005337025 -> 0.005353674 (+0.312%)** and **0.004446840 -> 0.004472455 (+0.576%)**. The ratio fell **1.200184 -> 1.197033** and boundary excess fell **1.0072%**, while both absolute errors increased. These statistics do not establish grid removal.

Visual review used the same eight random, four lowest-PSNR and four largest-boundary-excess baseline selections, retaining overlaps (**11 unique images**). Original/refined outputs look very similar; grid structure and dominant head/contour/shadow errors remain. No obvious severe new global blur was seen in the reviewed samples; this does not cover every image. [Mean-error comparison](outputs/optional_review/validation_eval_979252/mean_error_comparison.png), [fixed boundary examples](outputs/optional_review/validation_eval_979252/largest_grid_excess.png), [phase chart](outputs/optional_review/validation_eval_979252/phase_profile.png), [all paired rows](outputs/optional_review/validation_eval_979252/per_image.csv). Error panels share x4 gain; mean errors share x20, with the correction separately labeled x100. The 13-member review ZIP, all 12 payload hashes, all 1,000 JSON/CSV rows and baseline image panels passed local checks. Raw prediction arrays/checkpoint tensors stayed remote; raw-image metrics were not independently recomputed locally.

Key recorded commands, in the **cluster Linux terminal**. The jobs are complete; preserve existing outputs. Fresh independent runs require separate output/evidence namespaces; evaluation pins the reviewed 979063 checkpoint.

```bash
cd /home/h/hongshan/cp4281/as3
# Recorded prerequisites/training; do not resubmit into the completed run:
sbatch --time=00:10:00 cluster/train_refiner.sbatch --mode check
sbatch --time=00:15:00 cluster/train_refiner.sbatch --mode cache --recovery-job 979041
sbatch cluster/train_refiner.sbatch --mode train --recovery-job 979041 --stop-step 5000
# For a stopped run only, append --resume to its training command.
# Re-score the existing frozen EMA in a new evaluation job:
sbatch --job-name=as3_refeval --partition=gpu --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=16G --time=00:10:00 \
  --chdir=/home/h/hongshan/cp4281/as3 --output=outputs/optional_artifacts/evaluate_%j.log \
  --wrap="env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /home/h/hongshan/miniconda3/envs/vipe/bin/python -B -s -u cluster/evaluate_refiner.py"
/usr/bin/python3 -B cluster/train_refiner.py --show-result 979063
/usr/bin/python3 -B cluster/evaluate_refiner.py --show-result 979252
```

No further tuning followed this result. Original models, data, E1-E7 and E4 videos remain unchanged; the optional attempt is not evidence of successful artifact removal or unseen-split improvement.

### Submission

**Deadline:** October 19, 2026, 23:59, according to the assignment.

Submit the three files in [as3_submission/](as3_submission/): **REPORT.pdf**, **query_token_orbit.mp4** and **film_conv_orbit.mp4**. The 27-page PDF has a clickable, paginated contents page, justified body text, all ten figures embedded, Part 1 evidence, Part 2 architecture/training/E1-E7 and the honestly documented optional attempt. Page rendering, text bounds, section coverage, image pixels and video hashes passed local checks; see [package verification](report/submission_package_check.json). [REPORT.md](REPORT.md) remains the editable source, with reproduction commands in this README. This package was submitted.

Do not submit dataset images. The handout does not request code/checkpoint uploads or specify report format, page limit or ZIP layout. [Current report-content check](report/report_requirement_check.md); [pre-draft evidence inventory](report/submission_readiness.md).
