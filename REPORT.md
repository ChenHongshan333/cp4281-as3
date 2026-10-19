# CP4281 Assignment 3: A Neural Renderer for One Scene

**Date:** 19 October 2026

## Overview

This project learns the mapping from camera, lighting and material parameters to an image of a fixed Stanford dragon scene. A reproducible Blender/Cycles pipeline generated 12,500 paired images and parameter records. After lighting calibration and data verification, two deterministic neural renderers were trained: the required query-token transformer and a feature-wise linear modulation (FiLM) convolutional decoder.

The transformer achieved **38.442125 dB** test peak signal-to-noise ratio (PSNR), compared with **32.334418 dB** for FiLM. Both exceeded the mean-image and nearest-training-input baselines. FiLM provided lower inference latency and greater insensitivity to light-slot order, while the transformer achieved better image quality on the test split, the higher-viewpoint out-of-distribution (OOD) split and the prescribed camera orbit. The following sections cover the generator, dataset, calibration and reproducibility requirements in Part 1, followed by the encoding, architectures, training and E1–E7 evaluation in Part 2. An optional residual-refinement attempt is reported separately: small validation metric gains did not establish successful artifact removal.

## Contents

- [Overview](#overview)
- [Part 1: Generate the data](#part-1-generate-the-data)
  - [1.1 Fixed scene](#11-fixed-scene)
  - [1.2 Generator and parameter sampling](#12-generator-and-parameter-sampling)
  - [1.3 JSON records and deterministic generation](#13-json-records-and-deterministic-generation)
  - [1.4 Calibration history](#14-calibration-history)
  - [1.5 Final dataset: statistics, distributions and reproducibility](#15-final-dataset-statistics-distributions-and-reproducibility)
  - [1.6 Part 1 outcome](#16-part-1-outcome)
- [Part 2: Train the neural renderer](#part-2-train-the-neural-renderer)
  - [2.1 Input encoding](#21-input-encoding)
  - [2.2 Data pipeline](#22-data-pipeline)
  - [2.3 Model architectures](#23-model-architectures)
  - [2.4 Training settings and process](#24-training-settings-and-process)
  - [2.5 Evaluation results](#25-evaluation-results)
    - [E1: Test metrics and trivial predictors](#e1-test-metrics-and-trivial-predictors)
    - [E2: Results by light count](#e2-results-by-light-count)
    - [E3: Qualitative comparison and failure cases](#e3-qualitative-comparison-and-failure-cases)
    - [E4: Camera-orbit video, PSNR and temporal error](#e4-camera-orbit-video-psnr-and-temporal-error)
    - [E5: OOD generalization](#e5-ood-generalization)
    - [E6: Light-slot permutation](#e6-light-slot-permutation)
    - [E7: Inference speed versus Cycles](#e7-inference-speed-versus-cycles)
  - [2.6 Discussion and deliverables](#26-discussion-and-deliverables)
- [Optional task: Remove artifacts](#optional-task-remove-artifacts)
  - [Motivation and method](#motivation-and-method)
  - [Training and selection](#training-and-selection)
  - [Validation results and visual review](#validation-results-and-visual-review)
  - [Outcome and limitations](#outcome-and-limitations)
- [Evidence and reproducibility index](#evidence-and-reproducibility-index)

## Part 1: Generate the data

### 1.1 Fixed scene

The scene uses the full-resolution Stanford dragon mesh, `dragon_vrip.ply`, containing **437,645 vertices and 871,414 triangles**. The mesh is rotated by 90 degrees about X to stand upright, centered, and uniformly scaled to fit within $[-1,1]^3$. A large plane touches its lowest normalized world-space vertex. Using the actual transformed vertices for floor placement prevents an incorrect contact height after rotation and normalization.

| Component | Fixed setting |
|---|---|
| Dragon material | Principled BSDF; metallic 0; linear RGB base color (0.45, 0.60, 0.85); sampled roughness |
| Floor | Plane of size 200; Principled BSDF; linear RGB (0.55, 0.55, 0.55); roughness 0.5 |
| World | Uniform white (1, 1, 1), with sampled ambient strength |
| Camera | Perspective; 36 mm sensor width; horizontal sensor fit; no depth of field; zero roll |
| Renderer | Blender 5.0.1, Cycles CUDA on a Slurm compute node |
| Sampling | 512 × 512 pixels; 128 samples; adaptive threshold 0.01; denoising enabled; no motion blur |
| Output | Opaque 16-bit RGB PNG; AgX view transform, Base Contrast look, exposure 0 |

Geometry, base colors, floor properties and rendering settings remain fixed across the formal splits. They are not supplied as network inputs. The frozen configuration is [calibration/scene_config.json](calibration/scene_config.json).

### 1.2 Generator and parameter sampling

The sampler draws camera and light positions in spherical coordinates. Cameras and square area lights point toward the origin, with their local −Z axis facing the target and zero roll. The positive elevation ranges keep them above the floor. The proposal distributions are listed below; $U(a,b)$ denotes a continuous uniform draw, and $n$ is the number of active lights.

| Parameter | Training/validation/test sampling |
|---|---|
| Camera azimuth | $U(0,360)$ degrees |
| Camera elevation | $U(12,50)$ degrees |
| Camera radius | $U(3.4,4.8)$ |
| Focal length | $U(36,54)$ mm |
| Ambient strength | $U(0.10,0.35)$ |
| Dragon roughness | $U(0.20,0.85)$ |
| Light count | Discrete uniform over 1, 2, 3, 4 |
| Each light's azimuth | $U(0,360)$ degrees |
| Each light's elevation | $U(20,75)$ degrees |
| Each light's radius | $U(2,4)$ |
| Each light's actual energy | $U(45,180)/\sqrt{n}$ W |
| Each light's linear RGB | Independent $U(0.75,1.00)$ draws for R, G and B |
| Each light's square size | $U(0.40,1.20)$ |

Full azimuth coverage supports views from every side, including the evaluation orbit. Camera proposals are rejected unless the projected dragon bounding box stays within a **3% image margin** and covers at least **35% of the image along its larger dimension**. A sample allows at most 1,000 proposals. This bounds clipping and discourages very small objects. The distance/focal ranges provide perspective variation within those framing constraints. Accepted camera variables are therefore conditioned on framing and should not be described as independent uniform samples. The training split required **11,569 proposals for 10,000 accepted cameras**, an acceptance rate of **86.44%**. Uniform elevation also differs from uniform surface-area sampling on a sphere.

Light position, color and size variation produce different illumination directions, highlight colors and shadow softness. Dividing power by $\sqrt{n}$ moderates the increase in illumination as lights are added, without making total power constant. Across all light counts, actual per-light power can range from **22.5 to 180 W**; its unconditional distribution is a mixture, not a single uniform distribution. The ambient range, gray floor and moderate powers were retained after the measured pilot met the exposure criteria. These settings are supported by calibration, rather than a claim that they are uniquely optimal.

For OOD, only the **camera-elevation proposal changes to $U(60,70)$ degrees**, beyond the training maximum of 50 degrees. This tests extrapolation to higher viewpoints while preserving the scene, lighting proposal rules and other parameter ranges. Split-specific seeds give fresh samples. Finite sampling and camera rejection can still change the accepted empirical distributions of other variables.

### 1.3 JSON records and deterministic generation

The global seed is **4281**. Each sample's random seed is derived from the first eight SHA-256 bytes of `global_seed:split:sample_id`, interpreted as an unsigned big-endian integer. Sampling is independent of render order and chunk scheduling.

Each PNG has a matching JSON containing its sample identity and seed; camera position, orientation and focal length; ambient strength; roughness; and the position, orientation, energy, linear RGB color and square size of every light. Config/render settings, mesh identity, geometry information and Blender version are also recorded. Re-rendering reads the stored parameters instead of sampling replacements.

Formal generation used **25 chunks of 500 images**, with at most two concurrent GPU tasks. The pipeline froze the generator sources, configuration and mesh hashes before rendering, and retained valid image/JSON pairs when resuming incomplete chunks. This produced **12,500 distinct sample seeds and 12,500 verified pairs**. The implementation is preserved in [generate.py](generate.py), [sampler.py](sampler.py) and the cluster's frozen `outputs/final_render/` artifacts.

### 1.4 Calibration history

Calibration started with geometry and execution checks, followed by full-quality exposure measurements. The actual sequence was:

| Stage | Action | Outcome |
|---|---|---|
| Smoke test | Five images at 64 × 64, four samples, no denoising | End-to-end execution established; incorrect floor placement was found and corrected using normalized world-space vertices |
| Orientation diagnostics | Six diagnostic views comparing rotations 0, +90 and −90 degrees about X | +90 degrees selected for an upright dragon |
| First full-quality pilot | 100 images with the calibrated ranges above | Numeric exposure targets and sampled visual checks passed |
| Final full-quality pilot | Added 100 distinct images, keeping the first 100 and all settings unchanged | All 200 images passed numeric criteria; sampled visual review passed; configuration frozen |

The per-image mean averages all stored RGB pixels/channels in $[0,1]$. A channel is saturated when its value is **above 0.98**. The final measurement method decodes native uint16 RGB and divides by 65535 in float64, without additional color transformation or alpha.

| Pilot | Median image mean | P05 | P95 | Images with >1% saturated channel values |
|---|---:|---:|---:|---:|
| First 100 | 0.589227 | 0.476946 | 0.665368 | 0% |
| Final 200 | 0.588852 | 0.444187 | 0.656017 | 0% |
| Required final target | 0.40–0.60 | ≥0.20 | ≤0.80 | ≤1% |

There was **no exposure retuning between the 100-image and 200-image analyses**. The latter extends the former, so they are not independent pilot datasets. The smoke/floor and orientation fixes are geometry diagnostics, not invented exposure rounds. No measurements from the handout's reference pilot are used as this project's results.

![Final pilot random contact sheet](outputs/smoke_review/pilot_final/contact_sheet.png)

*Figure 1. Random views from the final 200-image pilot. The dragon is upright, supported by the floor and visually separable from it across varied viewpoints and illumination. Random and extreme-value sheets covered 34 unique pilot samples; this does not imply that every full-resolution pilot image was visually inspected.*

### 1.5 Final dataset: statistics, distributions and reproducibility

#### Split statistics

All images are **512 × 512, 16-bit RGB PNG**, with one JSON each. Formal image/metadata storage totals approximately **11.39 GB**, excluding caches and checkpoints. The standalone audit decoded every pair and confirmed the split sizes and distinct seeds.

| Split | Images | Median image mean | P05 | P95 | Saturated images* | Observed camera elevation |
|---|---:|---:|---:|---:|---:|---|
| Train | 10,000 | 0.577713 | 0.461244 | 0.660475 | 0 | 12.000–49.990° |
| Validation | 1,000 | 0.581430 | 0.462010 | 0.660198 | 0 | 12.053–49.991° |
| Test | 1,000 | 0.576712 | 0.459363 | 0.664153 | 0 | 12.003–49.994° |
| OOD | 500 | 0.648433 | 0.528157 | 0.720434 | 0 | 60.058–69.974° |

*A saturated image has more than 1% of RGB channel values above 0.98. These values describe the completed data; OOD measurements were not used to retune the scene.*

The three in-distribution splits have similar brightness summaries. OOD has a higher median image mean, but this observational difference does not establish a causal explanation for its brightness. Formal random/extreme contact sheets covered **146 unique samples** across the four splits, in addition to the full numerical verification.

#### Empirical parameter distributions

The table summarizes selected accepted training distributions. Camera/global rows contain 10,000 observations; light rows pool **25,077 active lights**, giving each light equal weight. Standard deviation is the population standard deviation.

| Parameter | Mean | Std. dev. | P05 | Median | P95 |
|---|---:|---:|---:|---:|---:|
| Camera radius | 4.170328 | 0.379131 | 3.523898 | 4.189127 | 4.739533 |
| Camera azimuth (degrees) | 179.845110 | 103.822342 | 19.128773 | 179.233989 | 342.248820 |
| Camera elevation (degrees) | 30.733568 | 10.996850 | 13.953573 | 30.583855 | 48.144025 |
| Focal length (mm) | 44.117641 | 4.946334 | 36.800469 | 43.780599 | 52.526406 |
| Ambient strength | 0.225306 | 0.072074 | 0.112581 | 0.225056 | 0.337671 |
| Roughness | 0.527942 | 0.187075 | 0.233681 | 0.529147 | 0.816631 |
| Active-light energy (W) | 69.094684 | 29.628217 | 29.196632 | 66.219793 | 122.594943 |
| Light radius | 3.003519 | 0.577059 | 2.102499 | 3.011296 | 3.900636 |
| Square light size | 0.801316 | 0.231152 | 0.438997 | 0.803817 | 1.159493 |

The accepted radius mean exceeds the proposal midpoint of 4.1, and the focal-length mean is below its midpoint of 45 mm. Both are consistent with the framing constraints, which can reject close or narrow-field views. This interpretation concerns the accepted sampling distribution, not a separately measured causal ablation. Pooled light energy reflects the conditional $1/\sqrt{n}$ rule and the larger number of light observations contributed by multi-light scenes.

| Split | 1 light | 2 lights | 3 lights | 4 lights |
|---|---:|---:|---:|---:|
| Train | 2,474 | 2,490 | 2,521 | 2,515 |
| Validation | 241 | 241 | 246 | 272 |
| Test | 254 | 253 | 264 | 229 |
| OOD | 105 | 128 | 134 | 133 |

The training light counts are close to the intended discrete-uniform distribution. All **31 scalar distributions per split, 124 in total**, including position/quaternion components and light colors, were recomputed by the standalone audit. Histogram counts/edges and full summaries remain in the saved [parameter distributions](outputs/smoke_review/dataset_stats/train/parameter_distributions.json) and corresponding validation/test/OOD directories.

#### JSON re-render check

Five random training samples were re-rendered from their saved JSON without changing the originals. For original RGB image $I$ and re-render $I'$, the comparison uses native uint16 values divided by 65535 in float64:

$$
\operatorname{PSNR}(I,I')=-10\log_{10}\left(\operatorname{mean}\big((I-I')^2\big)\right).
$$

| Training sample ID | PSNR (dB) |
|---|---:|
| 979 | 115.148439 |
| 547 | 115.431364 |
| 6492 | 115.624191 |
| 1917 | 115.123268 |
| 9940 | 115.347749 |

Every comparison exceeds the approximately 40 dB target. The minimum is **115.12326759658993 dB**; the maximum absolute channel difference is exactly **one native 16-bit quantization step, $1/65535$**. The results support near-identical reproduction under the recorded renderer/environment, without claiming byte-identical images.

The final pixel audit ran outside Blender with standalone Python 3.11.13, NumPy 1.26.4 and OpenImageIO 3.0.9.1, with no `bpy` import. It reconfirmed the pilots, all formal pairs/distributions and five re-render PSNRs. Earlier loader measurements are retained in the logs; the native-precision audit values above are used here. Evidence: [independent audit result](report/part1_external_result.reported.json).

### 1.6 Part 1 outcome

The completed data pipeline meets the split-count, calibration and reproducibility requirements. Its saved configuration and deterministic per-sample seeds connect each image to the parameters used to render it. The report includes parameter ranges and rationales, empirical dataset summaries/distributions, the actual calibration sequence and all five re-render PSNRs. The original dataset images remain outside the submission; the contact sheet is a report figure.

## Part 2: Train the neural renderer

### 2.1 Input encoding

Each JSON is encoded as a float32 vector with **62 entries: 10 camera/global values plus four 13-value light slots**. Every split uses fixed constants from the training ranges. For linearly sampled scalars,

$$
s(x;a,b)=\frac{x-a}{b-a}.
$$

| Indices | Contents and scaling |
|---|---|
| 0–2 | Camera position divided by $D=4.8$, the largest camera/light radius |
| 3–6 | Camera quaternion $(x,y,z,w)$; negate all components if $w<0$ |
| 7 | Focal length mapped from 36–54 mm to [0,1] |
| 8 | Ambient strength mapped from 0.10–0.35 to [0,1] |
| 9 | Roughness mapped from 0.20–0.85 to [0,1] |
| 10–61 | Four light slots: active flag (1), position/$D$ (3), canonical quaternion (4), normalized energy (1), unchanged linear RGB (3), normalized size (1) |

Energy uses the actual global bounds **22.5–180 W**, and size uses **0.40–1.20**. An inactive slot is exactly zero in all 13 entries. Active slots preserve JSON order. Quaternion handling changes only the sign, without introducing a new rotation. No sampled scalar is log-uniform, so no logarithmic mapping is needed.

Unit tests cover vector shape, finite values, active-flag counts, empty slots, quaternion signs and in-distribution bounds. All **12,500 metadata records** passed the full check. Scaling is not refitted or clipped on OOD. Because elevation is represented by position and orientation rather than a separate normalized angle, higher-viewpoint OOD inputs can still have every entry within $[-1,1]$; they nevertheless represent a geometric distribution shift.

### 2.2 Data pipeline

Images are downsampled **once**, from 512 × 512 to 128 × 128, using exact non-overlapping 4 × 4 area averaging. OpenImageIO reads native uint16 RGB. Accumulation uses uint64 before a single final round-half-up quantization to uint8; no early 8-bit conversion, extra color transformation, flip, rotation or crop is applied. For a block sum $S$ over $n=16$ uint16 values, the output code is

$$
q=\left\lfloor\frac{2S+257n}{2\cdot257n}\right\rfloor,
$$

using $65535=255\cdot257$. Averaging operates on the stored AgX output values without additional linearization. E4 ground truth uses exactly the same preprocessing.

Each split is cached as an NHWC uint8 image array and an $N\times62$ float32 input matrix, with source identities and manifests. Row $i$ corresponds to sample ID $i$. All arrays occupy **617,500,000 bytes**, including **494,000,000 bytes** for training. All four caches and the 40 encoding/preprocessing/cache tests passed. There is **no data augmentation**. Model/recovery diagnostics used 64 × 64; formal training and quality evaluation use 128 × 128.

### 2.3 Model architectures

Both models are deterministic, use one forward pass per image, and output $3\times128\times128$ RGB values through a sigmoid. Neither uses dropout or stochastic image sampling.

#### Model 1: required query-token transformer

The transformer follows the prescribed configuration:

- **Seven condition tokens:** camera's first eight values, ambient strength and roughness each pass through their own multilayer perceptron (MLP); all four light slots share a 13-input MLP. Each token receives a learned slot embedding.
- **1,024 query tokens:** a learned 32 × 32 grid is combined with fixed two-dimensional sine-cosine position embeddings. Each query represents one 4 × 4 output patch.
- **Ten decoder blocks:** query-to-condition cross-attention, query self-attention and an MLP, in that order. Width is 384 with six attention heads, pre-LayerNorm and root-mean-square normalization (RMSNorm) on queries and keys. The MLP expands by four and uses GELU.
- **Output head:** final LayerNorm and a linear map to 4 × 4 × 3 patch values, followed by spatial reassembly and sigmoid.

The model has **24,693,040 parameters**. Its learned light-slot embeddings allow it to distinguish positions in the input light list; E6 measures the resulting sensitivity to slot permutation.

#### Model 2: FiLM convolutional decoder

Model 2 replaces attention and patch-wise output projection with a scene encoder and a spatial convolutional decoder. Its **17,466,499 parameters** satisfy the 50M limit.

The first ten global values pass through a 10→256→256 MLP. Each light passes through the same 13→256→256 MLP. If $a_i$ is its active flag, light features are pooled as

$$
h_L=\sum_{i=1}^{4}a_i\,\phi(l_i).
$$

The global features, $h_L$ and the normalized light count $n/4$ are concatenated and fused into a 256-dimensional condition $c$. A linear layer maps $c$ to a 512-channel 8 × 8 spatial seed. Five residual blocks then decode the image:

| Stage | Spatial size | Output channels |
|---|---|---:|
| Seed and residual block 1 | 8 × 8 | 512 |
| 2× feature replication and block 2 | 16 × 16 | 256 |
| 2× feature replication and block 3 | 32 × 32 | 128 |
| 2× feature replication and block 4 | 64 × 64 | 64 |
| 2× feature replication and block 5 | 128 × 128 | 32 |
| GroupNorm, SiLU, 3 × 3 RGB head and sigmoid | 128 × 128 | 3 |

Each residual block contains two 3 × 3 convolutions with sigmoid linear unit (SiLU) activations and eight-group normalization. Scene-dependent channel scales and offsets implement FiLM:

$$
\operatorname{FiLM}(F,c)=\operatorname{GN}(F)\odot(1+\gamma(c))+\beta(c).
$$

A 1 × 1 skip projection handles channel changes, and the residual sum is divided by $\sqrt{2}$. Feature replication is internal decoder upsampling; it does not replace the low-pass preprocessing of target images.

The design addresses two properties of the task. First, active-masked shared-light pooling treats illumination as a set and makes the conditioning mathematically independent of light order. Second, spatial convolutions share information across neighboring output pixels, avoiding independently projected output patches. FiLM supplies the scene condition throughout decoding, while the compact shared encoder and convolutional stages offer an alternative latency/quality tradeoff. These are architectural motivations; no controlled ablation demonstrates elimination of quilting or attributes a particular quality difference to one component.

### 2.4 Training settings and process

The two models trained from fresh initialization in **separate Slurm jobs**, with identical formal optimization settings. Only train and validation caches were available to the training pipeline. The objective combines L1 with Learned Perceptual Image Patch Similarity (LPIPS), using the VGG perceptual network. Exponential moving average (EMA) weights are maintained for validation and final evaluation. The environment used Python 3.10.20, PyTorch 2.7.0+cu128, torchvision 0.22.0+cu128 and LPIPS 0.1.4 on A100 compute allocations with approximately 40 GB usable memory. Pretrained VGG weights were used only by the frozen perceptual loss, not to initialize either renderer.

| Setting | Both models |
|---|---|
| Training resolution | 128 × 128 |
| Optimizer updates / effective batch / micro-batch | 40,000 / 64 / 64 |
| Random seed | 4281 |
| Objective | $L_1+0.15\,\operatorname{LPIPS}_{\mathrm{VGG}}$ |
| Loss input ranges | L1: [0,1]; LPIPS: [−1,1] |
| Optimizer | AdamW; peak LR $2\times10^{-4}$; weight decay 0.01; betas (0.9,0.999) |
| Schedule | 1,000-step linear warmup, then cosine decay to $10^{-5}$ |
| Gradient clipping | Global gradient norm 1.0 |
| Precision | bfloat16 model autocast; float32 L1 and perceptual loss |
| EMA | Decay 0.999, updated after optimizer steps |
| Validation/model selection | Full validation PSNR every 2,000 steps; retain the best EMA |
| Checkpoint recovery | Full online/EMA/optimizer/RNG/data-order state every 1,000 steps |

Before formal training, 64px recovery diagnostics compared continuous updates with save/resume updates, reproducing the model, EMA, optimizer and random/data-order states exactly. A separate 128px resource profile established that micro-batch 64 fit both models. Diagnostic weights were isolated and never used to initialize the formal runs. Training used deterministic algorithms with TF32 disabled, and checkpoints supported resuming without changing the recipe or 40,000-step endpoint.

| Model | Training job | Elapsed | Completed updates | Best EMA step | Best validation PSNR |
|---|---:|---|---:|---:|---:|
| Query-token | 969358 | 05:15:59 | 40,000 | 40,000 | 38.393374 dB |
| FiLM | 969359 | 04:30:57 | 40,000 | 22,000 | 32.313426 dB |

Both jobs completed successfully with Slurm exit code 0:0. FiLM's best validation checkpoint occurred before the endpoint; its final training step was not substituted for the selected step. A separate readiness check rescored all 1,000 validation images and reproduced both recorded best PSNRs with **0.0 dB difference**. E1/E2/E5 then evaluated the fixed selected EMA checkpoints on the full test/OOD splits. Subsequent E3 figures reuse saved predictions; E4, E6 and speed tests use the same checkpoints for their prescribed evaluations. No test- or OOD-driven checkpoint reselection or hyperparameter tuning was performed.

### 2.5 Evaluation results

#### Evaluation convention

Quality evaluation uses 128 × 128 RGB, float32 EMA inference at batch 8, eval/inference mode, deterministic algorithms, TF32 disabled and automatic scaled dot-product attention. Targets are cached uint8 values converted to float32/255; model predictions are not quantized or additionally clipped for numerical metrics.

For each image, PSNR is computed from one float64 mean squared error over all RGB pixels, and dataset PSNR is the arithmetic mean of these per-image PSNRs. A $10^{-12}$ MSE floor caps identity at 120 dB. The structural similarity index measure (SSIM) uses an 11 × 11 Gaussian window, sigma 1.5, population covariance and data range 1, averaged over RGB channels. LPIPS uses the standard VGG v0.1 model on inputs mapped to [−1,1], with frozen weights. Reported LPIPS is the raw distance, without the training coefficient 0.15. All aggregate metrics weight images equally.

The mean-image baseline averages all 10,000 training targets. The nearest-neighbor baseline selects the image of the training input with minimum Euclidean distance in the original, fixed 62-dimensional encoding. Neither baseline uses test/OOD targets to construct its prediction.

#### E1: Test metrics and trivial predictors

| Predictor | Test images | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| Mean training image | 1,000 | 20.518474 | 0.813536 | 0.408113 |
| Nearest training input | 1,000 | 20.962814 | 0.773760 | 0.236313 |
| Query-token transformer | 1,000 | **38.442125** | **0.975137** | **0.025568** |
| FiLM convolutional decoder | 1,000 | 32.334418 | 0.939617 | 0.070650 |

Both renderers outperform both trivial predictors on all three metrics. This supports learning a scene-dependent image mapping beyond producing an average scene or retrieving the nearest encoded training example. Query-token improves PSNR over FiLM by **6.107708 dB**, with better structural and perceptual similarity. The differences are results of these trained architectures and this dataset; the experiment does not isolate model size, attention or another component as their cause.

#### E2: Results by light count

| Test light count | Images | Model | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ |
|---|---:|---|---:|---:|---:|
| 1 | 254 | Query-token | 37.864345 | 0.975186 | 0.023619 |
| 1 | 254 | FiLM | 33.432693 | 0.945370 | 0.055531 |
| 2 | 253 | Query-token | 37.812040 | 0.973680 | 0.025956 |
| 2 | 253 | FiLM | 31.346626 | 0.933092 | 0.079004 |
| 3 | 264 | Query-token | 38.887976 | 0.975332 | 0.026360 |
| 3 | 264 | FiLM | 32.098621 | 0.938342 | 0.075697 |
| 4 | 229 | Query-token | 39.265110 | 0.976469 | 0.026387 |
| 4 | 229 | FiLM | 32.479395 | 0.941915 | 0.072372 |

Query-token leads on all three metrics in every group, and both models outperform both baselines within each group. The overall scores agree with count-weighted group means. More lights do not uniformly reduce quality: FiLM's highest PSNR is in the one-light group, while the transformer's is in the four-light group. These groups also vary in lighting, shadow and material conditions, including the count-dependent power rule; they are not a controlled experiment isolating light count. Complete baseline/group tables are preserved in [the group CSV](report/evaluation_light_counts_971300.reported.csv).

#### E3: Qualitative comparison and failure cases

The two models share eight randomly selected test IDs: **734, 61, 34, 405, 119, 621, 367 and 995**. Each model also shows its four lowest saved test PSNRs, with sample ID breaking ties. The worst IDs are **657, 519, 526, 923** for query-token and **858, 830, 514, 58** for FiLM. The selections were not replaced after viewing the results.

Every row below shows **ground truth, prediction and $\operatorname{clip}(4|\hat y-y|,0,1)$**, in that order. Panels originate at 128 × 128 and are enlarged 3× by nearest-neighbor only for display. The fixed error gain allows comparison across rows/models. Labels contain sample ID, light count and the original numerical metrics.

![Query-token random test samples 1–4](outputs/qualitative_review/e3_v1/query_token/random_01.png)

*Figure 2. Query-token predictions for random IDs 734, 61, 34 and 405.*

![Query-token random test samples 5–8](outputs/qualitative_review/e3_v1/query_token/random_02.png)

*Figure 3. Query-token predictions for random IDs 119, 621, 367 and 995.*

![FiLM random test samples 1–4](outputs/qualitative_review/e3_v1/film_conv/random_01.png)

*Figure 4. FiLM predictions for the same first four random test samples.*

![FiLM random test samples 5–8](outputs/qualitative_review/e3_v1/film_conv/random_02.png)

*Figure 5. FiLM predictions for the same remaining four random test samples.*

On these common samples, query-token generally preserves the dragon's silhouette, horns/ridges and shading more closely. FiLM produces softer contours and small details, with broader errors on the ground and cast shadows. This is consistent with its lower PSNR/SSIM and higher LPIPS. The error panels also show why object recognition alone is insufficient: the surrounding floor and shadow field are part of the rendered image and contribute visible discrepancies.

![Query-token four worst test samples](outputs/qualitative_review/e3_v1/query_token/worst_01.png)

*Figure 6. Query-token's four lowest-PSNR test examples: 657, 519, 526 and 923.*

![FiLM four worst test samples](outputs/qualitative_review/e3_v1/film_conv/worst_01.png)

*Figure 7. FiLM's four lowest-PSNR test examples: 858, 830, 514 and 58.*

The worst query-token cases retain the overall dragon geometry but show contour/detail and cast-shadow errors. ID 526 has a conspicuous shadow-boundary residual; IDs 657 and 519 show illumination-boundary and object-detail differences. FiLM's worst cases have stronger blur and broader intensity/shadow mismatch, especially the foreground shadow in ID 858 and the ground residual in ID 514. These are descriptive failure cases, not evidence that a specific architectural change would remove them. The experiment does not demonstrate that FiLM eliminates the transformer's possible 4 × 4 quilting texture.

#### E4: Camera-orbit video, PSNR and temporal error

The orbit uses the **first test sample with exactly two lights, ID 1**, retaining its lights in the original order, ambient strength and roughness. The camera is fixed at radius **4.1**, elevation **31°**, height **2.111656** and focal length **45 mm**, near the middle of the training ranges. It faces the origin with zero roll. The 96 azimuths are $0°,3.75°,\ldots,356.25°$, with no duplicate 360° frame. All views passed bounding-box visibility checks. Ground truth was rendered from JSON at the frozen 512px settings and downsampled with the same area cache pipeline.

Both selected EMA models predict the same 96 encoded vectors. Temporal error compares the signed predicted change with the signed ground-truth change:

$$
E_{\mathrm{temp}}=\frac{1}{95}\sum_{t=0}^{94}
\operatorname{mean}_{\mathrm{RGB,pixels}}
\left| (\hat y_{t+1}-\hat y_t)-(y_{t+1}-y_t)\right|.
$$

Images are converted from float32 to float64 before differencing. All **95 adjacent pairs** are included; the closing pair from frame 95 to frame 0 is excluded. Metrics use original unquantized predictions, not compressed video frames.

| Model | Mean frame PSNR | Minimum frame PSNR | Maximum frame PSNR | $E_{\mathrm{temp}}$ ↓ |
|---|---:|---:|---:|---:|
| Query-token | 39.260050 dB | 37.890537 dB | 41.967134 dB | 0.003945931 |
| FiLM | 32.830981 dB | 30.699863 dB | 35.893678 dB | 0.005878165 |

![Per-frame orbit PSNR for both models](outputs/orbit_review/e4_media_975549/orbit_psnr.png)

*Figure 8. All 96 saved per-frame PSNRs at shared scales, with azimuth on the upper axis. The lines connect measured values without smoothing. Temporal errors use the 95 adjacent pairs in the equation above.*

The transformer is **6.429069 dB** higher in mean orbit PSNR and has **32.87% lower temporal error** on this fixed-light trajectory. Its lowest PSNR occurs at frame 50 (187.5°), while FiLM's occurs at frame 36 (135°), so viewpoint-dependent difficulty differs between the models. The lower temporal error indicates closer agreement with Cycles frame-to-frame changes on this orbit. It does not establish absence of perceptible flicker on all trajectories.

The accompanying [query-token video](outputs/orbit_review/e4_media_975549/query_token_orbit.mp4) and [FiLM video](outputs/orbit_review/e4_media_975549/film_conv_orbit.mp4) each contain **96 frames at 12 fps, lasting 8 seconds**. Each frame has truth/prediction/error ×4 panels, with labels and a 3× nearest display zoom. Lossless RGB masters were checked against every composed source frame. Local full decoding of both delivery MP4s reproduced all **192 cluster-recorded RGB frame hashes**; timestamps, dimensions and frame counts passed. Static visual review passed, and complete playback without obvious abnormalities was confirmed. Compression QA is separate from the model metrics reported above.

#### E5: OOD generalization

The higher-elevation OOD split is evaluated with the same checkpoints and encoding constants. Test and OOD results are placed side by side below; each cell lists **PSNR / SSIM / LPIPS**.

| Predictor | Test, 1,000 images | OOD, 500 images |
|---|---|---|
| Mean training image | 20.518474 / 0.813536 / 0.408113 | 18.249227 / 0.845001 / 0.416844 |
| Nearest training input | 20.962814 / 0.773760 / 0.236313 | 19.468438 / 0.786239 / 0.280723 |
| Query-token | **38.442125 / 0.975137 / 0.025568** | **33.056930 / 0.928643 / 0.090520** |
| FiLM | 32.334418 / 0.939617 / 0.070650 | 27.966067 / 0.887415 / 0.182889 |

Query-token PSNR drops by **5.385196 dB**, and FiLM by **4.368351 dB**. SSIM decreases and LPIPS increases for both networks, showing degradation beyond the training viewpoints. Although query-token has the larger PSNR drop, it retains better absolute OOD quality on every metric and both models exceed both OOD baselines. A smaller drop alone therefore does not make FiLM the more accurate OOD renderer. The baseline SSIM behavior also illustrates that aggregate metrics need not move together when viewpoint and image statistics change. No OOD data were used for model selection or tuning.

#### E6: Light-slot permutation

For all **746 test scenes with at least two lights**, the active light slots are reversed while global inputs and zero padding remain unchanged. The same EMA models run on the reversed inputs. The table reports PSNR against ground truth before/after reversal and PSNR between the two predictions, using only the eligible scenes.

| Model | Original vs truth | Reversed vs truth | Original vs reversed |
|---|---:|---:|---:|
| Query-token | 38.638850 dB | 38.639905 dB | 61.157147 dB |
| FiLM | 31.960474 dB | 31.960474 dB | 120.000000 dB (cap) |

Query-token is order-sensitive: the mean ground-truth PSNR changes by **+0.001055 dB**, and its maximum absolute pixel difference is **0.051559627**. The small mean score change does not imply identical predictions, as shown by the paired prediction PSNR and maximum difference.

FiLM is mathematically invariant because it sums shared, active-masked light features. Reordering floating-point sums nevertheless leaves a maximum pixel difference of **1.847744 × $10^{-6}$**, with a mean ground-truth PSNR change of approximately **$2.83\times10^{-8}$ dB**. Its 120 dB result is the metric cap, not proof of bitwise equality. All 254 one-light controls were identical. This evaluation supports the intended light-set conditioning behavior, alongside the image-quality/latency tradeoff measured elsewhere.

#### E7: Inference speed versus Cycles

Network and Cycles measurements used the **same A100 80GB Multi-Instance GPU (MIG) 3g.40gb device identity on xgph12**, with approximately 40 GB usable memory, driver 580.178.04 and CUDA 12.8. Network measurements use float32 EMA inference, deterministic algorithms and TF32 disabled. Each case has **20 warmups and 100 synchronized measurements**. The primary statistic is mean wall milliseconds per image, including dispatch/event/synchronization overhead, while excluding model loading, transfers, encoding, IO and metric calculations. Batch-64 latency is divided by 64 once.

| Model | Batch | Mean network ms/image | Speedup vs direct 128px Cycles |
|---|---:|---:|---:|
| Query-token | 1 | 14.650070 | 88.84× |
| Query-token | 64 | 9.504706 | 136.94× |
| FiLM | 1 | 3.259919 | 399.25× |
| FiLM | 64 | 1.038261 | 1253.57× |

Cycles used **16 validation scenes balanced across the four light counts**, three timed repeats per scene, 128 samples, adaptive threshold 0.01, CPU OpenImageDenoise and two host threads. Each resolution had four warmup renders followed by 48 timed renders. Renderer setup and later analysis were excluded.

| Cycles output resolution | Timed renders | Mean seconds/image | Interpretation |
|---|---:|---:|---|
| 128 × 128 | 48 | 1.301537 | Matches the neural output dimensions; used for the speedup table |
| 512 × 512 | 48 | 4.550375 | Different-resolution reference for the original dataset renderer |

FiLM is approximately **4.49× faster** than query-token at batch 1 and **9.15× faster per image** at batch 64. This accompanies lower image quality in E1/E5 and larger orbit temporal error. The speedups describe measured steady-state rendering/inference on this hardware, not total dataset generation or application end-to-end runtime. Matching output dimensions does not establish equal image quality, and the 512px timing is not treated as a same-resolution comparison. Raw wall/CUDA timing samples and distribution summaries are retained in the evidence records.

### 2.6 Discussion and deliverables

The required transformer gives the strongest quality results in this experiment: it leads on test/OOD PSNR, SSIM and LPIPS, in every test light-count group, and on the prescribed orbit's PSNR and temporal error. Its qualitative residuals are generally smaller, although difficult contours and cast shadows remain imperfect.

The second model offers a distinct result. FiLM uses about **17.47M parameters** versus **24.69M**, runs faster at both measured batch sizes, and is nearly invariant numerically to light-slot reversal. Its shared light-set representation achieves the intended symmetry, but the observed image quality does not match the transformer. The experiment therefore demonstrates a measured tradeoff between these implementations rather than a uniformly superior replacement.

The conclusions are limited to one fixed scene, one formal seed per architecture, the chosen sampling ranges and one prescribed orbit. No multi-seed uncertainty study or component ablation was performed. The OOD test changes only the camera-elevation proposal. Qualitative review samples selected views; full decoding and low temporal error do not guarantee absence of every perceptual artifact. The optional artifact-removal attempt below did not establish successful removal. Higher-resolution work was not attempted.

This report covers both models' architectures and design choices, identical training settings and the training/selection process, followed by E1–E7. The accompanying deliverables are the two E4 MP4 files linked above. Raw dataset images, cache arrays and pretrained/checkpoint files are not part of the report/video submission.

## Optional task: Remove artifacts

### Motivation and method

The original transformer's validation mean absolute-error map showed a periodic grid, while individual residuals also involved horns, contours and cast shadows. A small convolutional postprocessor was tested to share information across the transformer's 4 x 4 output-patch boundaries. This experiment is separate from the two required models and does not replace their E1-E7 results or E4 videos.

The query-token EMA selected at step 40,000 remains frozen. For its RGB prediction $p$, the refiner outputs

$$
\tilde p=\operatorname{clip}\bigl(p+g_\phi([p,c]),0,1\bigr),
$$

where $c$ contains four fixed coordinate channels: $\sin(\pi x/2)$, $\cos(\pi x/2)$, $\sin(\pi y/2)$ and $\cos(\pi y/2)$. These identify position within the known four-pixel period. They are image coordinates; the original renderer still receives exactly the prescribed 62-dimensional scene input.

The refiner uses **six overlapping 3 x 3 convolutions**, width **32**, zero padding and SiLU after the first five layers. Its receptive field is **13 x 13**. It has no normalization, resampling or dropout. The final convolution's weights and bias start at zero, making the initial output exactly equal to $p$. Only **39,907 parameters** are trained; the frozen transformer plus refiner contains **24,732,947 parameters**. Overlapping convolutions and phase coordinates are design choices for addressing local periodic errors; no ablation isolates their contributions.

### Training and selection

Unquantized float32 base predictions were cached for the original **10,000 training and 1,000 validation images**, using float32 inference, batch 8, deterministic algorithms and TF32 disabled. Targets remain the original 128px uint8 cache divided by 255. No augmentation, re-rendering or preprocessing change was introduced. The original renderer received no parameter updates.

The objective adds first-difference matching to the original reconstruction/perceptual loss:

$$
L=L_1+0.15L_{\mathrm{LPIPS}}+0.1L_{\mathrm{grad}},\qquad
L_{\mathrm{grad}}=\tfrac12\left(\operatorname{mean}|\Delta_x r|+\operatorname{mean}|\Delta_y r|\right),
\quad r=\tilde p-y.
$$

The means cover all horizontal/vertical RGB edges, including interiors and patch boundaries. This term matches local image changes against the target rather than directly penalizing all predicted edges.

| Setting | Optional refiner |
|---|---|
| Steps / batch and micro-batch / seed | 5,000 / 64 / 428104 |
| Optimizer | AdamW, LR 2e-4, weight decay 0.01, betas (0.9, 0.999), gradient clipping 1.0 |
| Schedule | 250-step linear warmup, then cosine decay to 1e-5 |
| Precision / EMA | bf16 convolutions; float32 residual addition and loss; EMA decay 0.999 |
| Validation selection | Float32 EMA PSNR on all 1,000 images every 500 steps, including the step-0 identity; earliest maximum retained |
| Recovery | Atomic state save every 250 steps; online/EMA/AdamW/RNG/shuffle state restored together |
| Completion | 5,000 updates; training job 979063, 14 min 14 s on xgpg7 / NVIDIA A100-PCIE-40GB |

The cache job completed in 1 min 13 s. All eleven validation passes, including step 0, were recorded. PSNR increased at each recorded pass, selecting **EMA step 5,000** with **38.413786 dB**, compared with **38.393374 dB** for identity. Synthetic recovery checks matched continuous and interrupted/resumed states exactly. This was one training attempt with the settings above; no additional tuning followed its evaluation.

### Validation results and visual review

The selected checkpoint was evaluated once for the full paired metric set, with float32/batch-8 inference and the same PSNR/SSIM/LPIPS definitions as Part 2. The baseline reproduced the earlier diagnosis exactly. Metrics use unquantized predictions; the refiner's output clamp is part of its architecture, and evaluation adds no further clipping or quantization. Because this validation split also selected the EMA, the table describes selection-set performance. **No optional test or OOD evaluation was performed.**

| Validation metric | Original transformer | Transformer + refiner | Change |
|---|---:|---:|---:|
| PSNR (dB), higher better | 38.393374 | 38.413786 | +0.020412 |
| SSIM, higher better | 0.975232514 | 0.975209541 | -0.000022972 |
| LPIPS, lower better | 0.025266359 | 0.024474581 | -0.000791777 (3.13% lower) |
| L1, lower better | 0.004964118 | 0.004900830 | -0.000063288 (1.27% lower) |

PSNR improved on **839/1000** images, LPIPS on **966/1000**, L1 on **745/1000**, and SSIM on **263/1000**. The small PSNR/perceptual-distance gains therefore coexist with a slight SSIM decrease; the metrics do not indicate uniform improvement.

For a patch-boundary diagnostic, let $r$ be prediction minus target. Absolute first differences $|\Delta_x r|$ and $|\Delta_y r|$ are grouped by the right/lower pixel coordinate modulo four. Phase 0 crosses patch boundaries; the remaining phases form the interior control. Aggregate means pool all applicable RGB edges across the 1,000 images using their actual counts.

| Residual-gradient statistic | Original | Refined | Relative change |
|---|---:|---:|---:|
| Boundary mean $B$ | 0.005337025 | 0.005353674 | +0.312% |
| Interior mean $I$ | 0.004446840 | 0.004472455 | +0.576% |
| Boundary excess $B-I$ | 0.000890185 | 0.000881219 | -1.007% |
| Boundary/interior ratio $B/I$ | 1.200184 | 1.197033 | -0.263% |

Although the excess and ratio decreased, **absolute boundary and interior errors both increased**. The smaller ratio partly reflects the larger relative increase in interior error. It does not establish removal of patch artifacts. This diagnostic describes residual structure and does not, by itself, identify its architectural cause.

![Validation mean error before and after residual refinement](outputs/optional_review/validation_eval_979252/mean_error_comparison.png)

*Figure 9. Mean absolute RGB error over all 1,000 validation images, before and after refinement, both displayed at fixed gain x20. Periodic grid structure remains in both maps. The right panel shows mean absolute correction at its separately labeled gain x100; its periodic/border patterns at this amplification do not establish a new artifact visible at native scale.*

Visual review retained the original diagnostic selections: eight random IDs from seed 428103, four lowest-baseline-PSNR IDs, and four largest-baseline-boundary-excess IDs. Overlaps were retained, giving **11 unique images** across four pages. No examples were replaced using the refiner's results. The original/refined predictions looked very similar at the displayed scale; dominant head/horn, contour and shadow discrepancies remained. No obvious severe new global blur was observed in these samples, without a claim covering every validation image.

![Fixed validation boundary-excess examples before and after refinement](outputs/optional_review/validation_eval_979252/largest_grid_excess.png)

*Figure 10. The four preselected largest-boundary-excess validation IDs, 72, 702, 985 and 8. Columns are truth, original, refined, original absolute error x4 and refined absolute error x4. Native 128px panels are enlarged 2x by nearest-neighbor only. Both error columns use the same fixed gain. Differences are subtle and the main geometric/shadow residuals remain; ID 985 also has a small PSNR decrease.*

### Outcome and limitations

**Successful artifact removal was not demonstrated.** The refiner produced modest validation PSNR, LPIPS and L1 improvements, with a slight SSIM decrease. The grid remained visible in aggregate error maps and there was no clear systematic removal in the fixed examples; the absolute boundary-error diagnostic also worsened. These results support a limited quality tradeoff from this single attempt, rather than completion of the optional removal objective.

The experiment covers one scene, one refiner seed and 5,000 updates. There was no component ablation, alternative restoration-method comparison or independent optional test/OOD evaluation. Original Part 2 checkpoints, E1-E7 measurements and E4 videos remain the mandatory submission results. Higher-resolution work was not attempted.

## Evidence and reproducibility index

The tables use saved experiment results, rounded for presentation. Part 1's final pixel statistics use the independent native-precision audit. Cluster job outputs were supplied by the project owner and preserved as reported records; copied E3/E4 and optional figures additionally passed local integrity/visual checks. This update uses the completed runs documented above; no additional training, rendering or test-based tuning was performed during writing. Reproduction commands are in [README.md](README.md).

| Evidence | Saved record |
|---|---|
| Frozen scene and sampling | [Configuration](calibration/scene_config.json), [sampler](sampler.py), [generator](generate.py) |
| Pilot extension and visual calibration | [Calibration completion](calibration/result.json), [pilot statistics](outputs/smoke_review/pilot_final/pilot_stats.json), [visual review](outputs/smoke_review/pilot_final/visual_review.json) |
| Dataset summaries and all parameter histograms | [Dataset summary](outputs/smoke_review/dataset_stats/dataset_summary.json), `outputs/smoke_review/dataset_stats/{split}/parameter_distributions.json` |
| Authoritative native pixel/re-render audit | [Part 1 independent result](report/part1_external_result.reported.json) |
| Encoding and cache | [Encoder](encoding.py), [preprocessing](preprocessing.py), [cache result](report/cache_build_result.reported.json) |
| Model implementations and training settings | [Query-token](models/query_token.py), [FiLM](models/film_conv.py), [query-token config](training/configs/query_token.json), [FiLM config](training/configs/film_conv.json) |
| Formal training and selected EMA verification | [Completion](report/training_completion_969358_969359.reported.json), [validation reproduction](report/evaluation_check_971044.reported.json) |
| E1/E2/E5 | [Full metrics](report/evaluation_metrics_971300.reported.json), [overall CSV](report/evaluation_metrics_971300.reported.csv), [group CSV](report/evaluation_light_counts_971300.reported.csv) |
| E3 | [Selections/metrics](report/qualitative_generation_971455.reported.json), [local review](report/qualitative_review_971455.local.json) |
| E4 | [Ground truth](report/orbit_ground_truth_973453.reported.json), [prediction metrics](report/orbit_predictions_975301.reported.json), [completed local media review](report/orbit_media_975549.local.json) |
| E6 | [Permutation metrics](report/permutation_971699.reported.json) |
| E7 | [Network timings](report/speed_network_971879.compact.reported.json), [Cycles timings](report/speed_cycles_972256.reported.json), [comparison CSV](report/speed_cycles_972256.reported.csv) |
| Optional artifact diagnosis and method | [Validation diagnosis](report/artifact_diagnosis_978783.reported.json), [refiner](optional_artifacts/refiner.py), [training recipe/adapter](optional_artifacts/refiner_training.py) |
| Optional training and selection | [Training result](report/refiner_training_979063.reported.json), [completion/selection review](report/refiner_training_979063.review.json) |
| Optional paired validation and visual review | [Evaluation result](report/refiner_evaluation_979252.reported.json), [paired score CSV](outputs/optional_review/validation_eval_979252/per_image.csv), [fixed selections](outputs/optional_review/validation_eval_979252/selection.json), [completed local review](report/refiner_evaluation_979252.local.json), [phase chart](outputs/optional_review/validation_eval_979252/phase_profile.png) |
