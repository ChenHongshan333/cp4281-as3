# Assignment 3: A Neural Renderer for One Scene

*Render a scene with Blender, then train a network that replaces the renderer.*

**Points:** 100 (Part 1: 40, Part 2: 50, optional tasks: 10) · **Suggested time:** 3 weeks

**Deadline:** 23:59, Oct 19, 2026

## Overview

A path tracer computes an image from scene parameters by simulating how light travels.
In this assignment you train a neural network to learn the same mapping for one fixed
scene: the Stanford dragon standing on a floor.

```
camera (position, orientation, focal length)
+ lighting (ambient strength, 1–4 square area lights)   ──►  network  ──►  128×128 RGB image
+ dragon roughness
```

The work has two steps:

1. **Generate the data (Part 1).** Write a Blender/Cycles pipeline that samples random
   cameras and lights, renders the scene, and saves every image with a JSON record of the
   parameters that produced it. Calibrate the lighting on small pilot runs, then render
   12,500 images.
2. **Train the networks (Part 2).** Encode each JSON record as 62 numbers, then train two
   networks that map it to the image: our reference model and one you design. Test both
   against Cycles: accuracy, failure modes, consistency along a camera orbit, and behavior
   outside the training ranges.

This handout is based on our reference implementation of both steps.

**You will learn to**

- design a synthetic dataset: parameter distributions, rejection sampling,
  reproducibility and exposure calibration;
- feed structured, variable-size input (a set of 1–4 lights) to a network;
- train and debug a conditional image generator;
- evaluate a learned renderer against the right baselines, both inside and outside the
  training distribution.

## 0. Setup

| Item | Requirement |
|---|---|
| Blender | 4.2 LTS or newer (reference: 5.0). Run it headless: `blender -b --python generate.py -- <your args>` |
| Python | 3.10+ with PyTorch 2.x (CUDA) |
| GPU | NVIDIA with ≥ 8 GB memory. Cycles runs on OptiX (or CUDA) |
| Disk | ≈ 10 GB for 12,500 16-bit 512×512 PNGs |
| Geometry | Stanford dragon from the [Stanford 3D Scanning Repository](http://graphics.stanford.edu/data/3Dscanrep/): `dragon_recon/dragon_vrip.ply` (437,645 vertices, 871,414 triangles). The lower-resolution `dragon_vrip_res2/3/4.ply` in the same archive are handy for quick tests. |

Blender runs its own bundled Python, not your environment. Write the generator with only
the standard library and NumPy (bundled with Blender), and run analysis and training
outside Blender.

Reference timings on one RTX 5090 are below. Older GPUs are several times slower, so plan
the full render as an overnight job.

| Task | Time |
|---|---|
| Cycles, 512×512, 128 samples, denoised | 0.42 s per image, so 10,000 images take ≈ 80 min |
| Training the reference network (40k steps, batch 64, 128×128) | ≈ 3 h |
| Reference network inference, 128×128, batch 1 | 7.8 ms |

---

## Part 1: Generate the data (40 points)

### 1.1 Fixed scene

These settings are the same in every image. The network never receives them as input; it
has to learn them.

| Item | Specification |
|------|---|
| Geometry | Import the dragon mesh and make it stand on the floor. Normalize it to fit inside [−1, 1]³. |
| Dragon material | Principled BSDF, metallic 0, base color (linear RGB) of your choice, for example (0.45, 0.60, 0.85). Roughness varies per sample (§1.2). |
| Floor | A plane touching the bottom of the dragon's bounding box. Principled BSDF, roughness 0.5, gray albedo of your choice. |
| World | Uniform background, color (1, 1, 1). Its strength sets the ambient light intensity and varies per sample. |
| Camera | Perspective, 36 mm sensor width, horizontal sensor fit, no depth of field |
| Cycles | GPU, 512 × 512, 128 samples, adaptive sampling (noise threshold 0.01), denoising on, no motion blur |
| Output | AgX view transform, exposure 0, 16-bit PNG, opaque background |

### 1.2 What to randomize

Randomize these parameters for every image:

| Group | Randomize |
|---|---|
| Camera | Position and focal length |
| World | Ambient strength |
| Dragon | Roughness |
| Lights | Number of square area lights (1 to 4), and each light's position, orientation, energy, color and size |

You choose the range and distribution of every parameter. Record your choices in a config
file and justify them in your report (§1.6). Follow these guidelines:

- The camera always looks at the origin, so its orientation follows from its position.
  Adding a random roll is up to you.
- The dragon must be mostly inside the frame: neither badly cut off nor tiny. You decide
  how to enforce this. One way is to project the dragon's bounding box into the image and
  redraw cameras that fail.
- Cameras go all the way around the dragon; the orbit video in §2.5 circles it.
- Cameras and lights stay above the floor.
- Lights mostly point toward the dragon, though some grazing or missed light is fine.

### 1.3 Generator requirements

The generator has only two requirements. You design everything else.

- **One JSON per image.** Save a JSON file for each image with every parameter needed to
  re-render it: camera, ambient strength, roughness and all lights. You choose the schema;
  the example below is one option.
- **Reproducibility.** Running the generator with the same seed must produce the same
  parameters, and re-rendering an image from its JSON must reproduce it (checked in
  §1.5). One way is to seed each sample's random generator from (global seed, split name,
  sample id).

Example JSON:

```json
{
  "sample_id": 42,
  "split": "train",
  "seed": 8349125312075,
  "image": "train/images/00000042.png",
  "camera": {
    "position": [2.15, -1.38, 1.22],
    "orientation_quaternion_xyzw": [0.468, 0.256, 0.406, 0.742],
    "focal_length_mm": 52.0
  },
  "world": {"ambient_strength": 0.047},
  "material": {"roughness": 0.61},
  "lights": [
    {
      "position": [1.4, -2.2, 2.5],
      "orientation_quaternion_xyzw": [0.377, 0.11, 0.257, 0.883],
      "energy_watts": 85.0,
      "color_linear_rgb": [1.0, 0.82, 0.65],
      "square_size": 0.75
    }
  ]
}
```

### 1.4 Pilot runs and exposure calibration

Look at a few hundred images before you render 12,500. Our first pilot (500 images) went
wrong in three ways:

- the dragon was lying on its side;
- it floated in empty space with no floor;
- lights of up to 2,500 W blew out its highlights, while the frames overall stayed dark.
  The median image mean was 0.15, and 12% of images had more than 1% of their values
  clipped.

It took several pilot rounds to fix.

1. **Smoke test.** Render 5 images at 64×64 with 4 samples and no denoising to check that
   the pipeline works end to end.
2. **Pilot rounds.** Render at least 100 images per round at full settings, which takes
   about a minute on a fast GPU.
3. **Adjust and log.** After each round, look at a grid of random samples (a contact
   sheet) and at the image statistics. Then adjust your lighting ranges and floor albedo,
   and record every change and its effect.

Meet these targets on a final pilot of at least 200 images. The per-image mean is the
average over all pixels and channels, with values in [0, 1]; a value counts as saturated
above 0.98.

| Statistic | Target |
|---|---|
| Median of the per-image means | 0.40–0.60 |
| 5th / 95th percentile of the per-image means | ≥ 0.20 / ≤ 0.80 |
| Images with more than 1% saturated values | ≤ 1% |
| Dragon vs. floor | Clearly separable in the contact sheet |

In our calibration, reducing light energy alone did not fix over-bright images. The floor
and the background cover much of the frame, so floor albedo and ambient strength moved the
image mean the most. Lowering the maximum light energy as the number of lights grows also
helped.

### 1.5 Final dataset

- **Splits.** Render train 10,000, validation 1,000 and test 1,000, all with your
  calibrated settings.
- **OOD split.** Render 500 images in a split named `ood` with its own seeds. Keep every
  setting the same except one parameter, which you move outside its training range; for
  example, place cameras higher than any in training. Justify your choice in the report.
- **Reproducibility check.** Re-render 5 random training samples from their JSON files
  (§1.3) and report the PSNR against the stored images. The re-renders should be
  near-identical, above about 40 dB. A lower value means your JSON is missing a parameter
  or the renderer applies it differently.

### 1.6 Deliverables

Your report must include a section covering:

- **Generator and sampler:** how you randomized each parameter, including its range and
  sampling method.
- **Dataset summary:** the statistics and distributions of your dataset.
- **Calibration log:** how you calibrated the exposure, round by round.
- **Reproducibility check:** the PSNR of your re-renders (§1.5).

Do not submit the images.

---

## Part 2: Train the neural renderer (50 points)

### 2.1 Input encoding

Encode each JSON record as a 62-dimensional float vector. Scale every value with constants
taken from your own training ranges, so that in-distribution inputs lie within [−1, 1]:

| Index | Content | Dims | Encoding |
|---|---|---|---|
| 0–2 | Camera position | 3 | ÷ D, the largest camera or light distance in your ranges |
| 3–6 | Camera quaternion (x, y, z, w) | 4 | Negate the quaternion if w < 0 (q and −q are the same rotation) |
| 7 | Focal length | 1 | Mapped to [0, 1] over your range |
| 8 | Ambient strength | 1 | Mapped to [0, 1] over your range |
| 9 | Roughness | 1 | Mapped to [0, 1] over your range |
| 10–61 | 4 light slots × 13 | 52 | Per slot: active flag (1), position ÷ D (3), quaternion with w ≥ 0 (4), energy (1), linear RGB (3), size (1), with energy and size mapped to [0, 1] over your ranges. An empty slot is all zeros. |

If you sampled a quantity log-uniformly, map its logarithm instead:
(ln x − ln x_min) / (ln x_max − ln x_min) turns a log-uniform variable into U[0, 1]. Use
the training constants for every split. On the OOD split some values fall outside the
training range, which is intended.

Unit-test that:

- the vector has shape (62,);
- the active flags sum to the number of lights in the JSON;
- every value is finite;
- in-distribution values lie in [−1, 1].

### 2.2 Data pipeline

Downsample every image once to 128×128. Use a low-pass filter such as Lanczos or area averaging, not nearest-neighbor. Store each split as a uint8 image array plus its N × 62 input matrix; the training split takes about 0.5 GB in memory. Train at 128×128, and use 64×64 while debugging. Do not use data augmentation: a flipped or cropped image no longer matches its camera parameters.

### 2.3 Models

Both models are deterministic: an image comes from a single forward pass, and the same
input always gives the same image. Each model outputs 3 × 128 × 128 values.

**Model 1 · Query-token transformer (our reference, required).**

- *Condition tokens (7):* camera (8 → MLP), ambient (1 → MLP), roughness (1 → MLP), and
  four light tokens (13 → one MLP shared by all lights). Each token gets a learned type or
  slot embedding.
- *Query tokens (1,024):* a 32 × 32 grid of learned tokens plus a 2-D sine-cosine
  positional embedding, one token per 4×4 output patch.
- *Blocks (10):* cross-attention from the queries to the condition tokens, then
  self-attention, then an MLP. Width 384, 6 heads, pre-LayerNorm, and RMSNorm on queries
  and keys.
- *Output:* a final linear layer maps each token to its 4×4×3 patch.
- 24.7M parameters.

**Model 2 · Your own design (required).** Design a different network with at most 50M
parameters, and explain your choices in the report (§2.6). You don't need to beat model 1,
but you must compare the two clearly. You might target a weakness you find in model 1,
such as the faint 4×4 grid texture ("quilting") left by its patch-wise output layer, or
try a different family of models.

### 2.4 Training

The recipe that worked for model 1 is a sensible starting point for both models:

| Setting | Value |
|---|---|
| Loss | L1 + 0.15 × LPIPS-VGG (L1 on images in [0, 1]; LPIPS on images rescaled to [−1, 1]) |
| Optimizer | AdamW, learning rate 2e-4, weight decay 0.01, betas (0.9, 0.999), gradient-norm clipping at 1.0 |
| Schedule | 1,000-step linear warmup, then cosine decay to 5% of the peak rate; 40k steps at batch 64 |
| EMA | Decay 0.999. Evaluate and save the EMA weights. |
| Model selection | Measure validation PSNR every 2k steps and keep the best checkpoint. Evaluate on the test split once, at the end. |

Our reference reached a validation PSNR of 24.5 dB after 10k steps, 26.1 dB after 20k and
26.6 dB after 40k. If you run out of GPU memory, halve the batch size.

### 2.5 Evaluation

Evaluate the EMA weights on the test split at 128×128. Report E1–E7 for both models.

- **E1 · Metrics.** PSNR on RGB in [0, 1], SSIM (Gaussian window 11, σ = 1.5) and
  LPIPS-VGG (`lpips` package). Also report two trivial predictors:
  - the mean training image;
  - the image of the nearest training sample in encoded 62-dim space (Euclidean distance).

  A model that scores close to these has learned nothing.
- **E2 · Light count.** The E1 metrics for each light count (1–4), with the number of test
  images in each group.
- **E3 · Qualitative.** Show three images side by side (ground truth, prediction, and
  absolute error × 4) for at least 8 random test images and for your 4 worst.
- **E4 · Orbit video.**
  - *Ground truth:* take the lights, ambient strength and roughness of the first test
    sample that has exactly 2 lights. Render 96 Cycles frames from JSON (§1.3) with the
    camera circling the dragon at azimuth 0°, 3.75°, …, 356.25°. Keep its height, distance
    and focal length fixed near the middle of your training ranges, and point it at the
    origin with zero roll. Downsample the frames exactly as in your cache.
  - *Prediction:* run the network on the same 96 input vectors.
  - *Submit:* a video with three panels side by side (ground truth, prediction, and
    absolute error × 4), a plot of per-frame PSNR, and the temporal error

    $$E_\text{temp} = \frac{1}{95}\sum_{t=1}^{95} \operatorname{mean}\left|(\hat y_{t+1} - \hat y_t) - (y_{t+1} - y_t)\right|.$$

    E_temp is zero when the prediction changes from frame to frame exactly as Cycles does.
    Flicker raises it even when per-frame PSNR looks fine.
- **E5 · OOD.** The E1 metrics on the `ood` split, next to the test-split numbers.
- **E6 · Light permutation.** On test samples with at least 2 lights, reverse the order of
  the active light slots in the input vector. Report the PSNR against ground truth before
  and after, and the PSNR between the two predictions.
- **E7 · Speed.** Network milliseconds per image (batch 1 and batched) compared with
  Cycles seconds per image.

### 2.6 Deliverables

Your report must include a section covering:

- **Model architecture:** the architecture of model 2 and why you chose it.
- **Training settings** for both models.
- **Training process:** how you trained the networks.
- **Evaluation results:** E1–E7 for both models (§2.5).

---

## Optional tasks (up to 10 points)

- **Remove artifacts.** Remove the artifacts you have seen and improve the quality of the
  network output.
- **Increase resolution.** Increase the resolution of the network output; this may require
  more data.

## Submission

A report and the orbit video from E4 (§2.5).

## Grading

| Part | Report | Oral test | Total |
|---|---|---|---|
| Part 1: Generate the data | 30 | 10 | 40 |
| Part 2: Train the neural renderer | 30 | 20 | 50 |
| Optional tasks | — | — | 10 |
| **Total** | **60** | **30** | **100** |

---

## Reference result: model 1 vs. ground truth

![Cycles ground truth (top) and model 1 predictions (bottom) for five test images](figures/model1_vs_gt.png)

*Cycles ground truth (top) and our model 1 predictions (bottom) for five test images that
the model never saw during training. They were chosen at the 10th, 30th, 50th, 70th and
90th percentiles of test PSNR; each column shows its PSNR and light count. Images are
shown at 128×128, enlarged 2× without smoothing, so the 4×4 quilting texture stays
visible.*