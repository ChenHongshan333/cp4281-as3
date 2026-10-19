# Assignment 3: A Neural Renderer for One Scene

Render a fixed Stanford dragon scene with Blender, then train two neural renderers.
See [assignment3.md](assignment3.md) for the full specification.

**Status (2026-10-19):** Part 1 evidence and Part 2 data checks complete; cache job 962507 reports PASS (Slurm final accounting pending). Both formal models completed 40k updates (969358/969359); readiness passed (971044). E1/E2/E5 passed (971300). Test PSNR: query_token 38.442125 dB, film_conv 32.334418 dB; OOD: 33.056930 / 27.966067 dB. E3 generation and local visual review passed (971455). E6 passed (971699). E7.1 network timing and record review passed (971879). E7.2 Cycles timing/comparison passed (972256); E7 is complete. E4.1 ground-truth rendering/native audit and local visual review passed (973453). E4.2 orbit predictions/metrics passed (975301). E4 completed: generation/automated checks (975549), local integrity/static review and user-confirmed playback passed. E1-E7 complete; final report and submission packaging pending. No packages installed.

## 0. Setup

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

## Part 1: Generate the data

**Pipeline:** fixed scene -> deterministic sampling -> smoke test -> exposure calibration -> formal rendering -> JSON re-render checks -> dataset statistics and visual review.

### 1.1 Fixed scene

Implemented in [generate.py](generate.py); frozen settings in [calibration/scene_config.json](calibration/scene_config.json).

- Full-resolution dragon rotated by `[90, 0, 0]` degrees, centered and normalized into `[-1, 1]^3`, standing on a floor at its lowest vertex.
- Principled dragon material: metallic 0, linear RGB `(0.45, 0.60, 0.85)`; floor RGB `(0.55, 0.55, 0.55)`, roughness 0.5.
- Perspective camera: 36 mm horizontal sensor, no depth of field. White world background with sampled ambient strength.
- Cycles CUDA, **512x512**, **128 samples**, adaptive threshold **0.01**, denoising enabled; AgX, exposure 0, opaque **16-bit RGB PNG**.

### 1.2 What to randomize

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

### 1.3 Generator requirements and reproduction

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

### 1.4 Pilot runs and exposure calibration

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

### 1.5 Final dataset and results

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

### 1.6 Deliverables and saved artifacts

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

Final report formatting and distribution figures remain to be assembled from saved evidence. Raw dataset images must not be submitted.

## Part 2: Train the neural renderer

**Both formal training runs and E1/E2/E5 completed.** Encoding/preprocessing, model, recovery and resource checks passed (960678/962224/963294/963589/969097/969218); cache job 962507 reports PASS, with final Slurm accounting pending. Formal jobs 969358/969359 and readiness 971044 passed. Evaluation 971300 passed on full test/OOD, including baselines and light-count groups. E3 generation and local visual review passed (971455), reusing saved predictions. E6 passed (971699). E7.1 network timing and record review passed (971879). E7.2 Cycles timing/comparison passed (972256); E7 is complete. E4.1 ground-truth rendering/native audit and local visual review passed (973453). E4.2 numerical evaluation passed (975301); E4 completed: generation (975549), local review and user-confirmed playback passed. E1-E7 complete.

| Assignment section | Planned implementation / required result |
|---|---|
| 2.1 Input encoding | Complete: `encoding.py`, 15/15 cluster tests passed without skips and all 12,500 formal JSON records verified (job 960678) |
| 2.2 Data pipeline | Four full caches built and verified: 12,500 pairs, 40/40 tests (job 962507); Slurm final accounting pending; no augmentation |
| 2.3 Models | Both passed synthetic checks: Model 1 24,693,040 parameters (job 963294); Model 2 FiLM convolutional decoder 17,466,499 parameters (job 963589), below 50M |
| 2.4 Training | Complete: both 40000 updates, jobs 969358/969359 COMPLETED / 0:0; best validation PSNR 38.393374 / 32.313426 dB |
| 2.5 Evaluation | E1/E2/E5 passed (971300). E3 generation and visual review passed (971455). E6 passed (971699). E7.1 passed (971879). E7.2 passed (972256); E7 complete. E4.1 ground truth and visual review passed (973453); E4.2 numerical evaluation passed (975301); E4.3 generation (975549), local review and user-confirmed playback passed; E4 complete |
| 2.6 Deliverables | Document architectures, training settings/process and all E1-E7 results |

Proceed one authorized step at a time: environment inspection; environment setup if needed (separate installation approval); encoding; caches; models and training/resume smoke checks; training with validation selection; E1-E7 evaluation; final report/video assembly. Wait for the user's explicit authorization before advancing.

Encoding constants are fixed across splits: **D=4.8**, focal length 36-54 mm, ambient 0.10-0.35, roughness 0.20-0.85, actual light energy **22.5-180 W**, size 0.40-1.20; canonical quaternion w >= 0 and all-zero inactive slots. OOD changes only camera elevation (12-50 to 60-70 deg); do not refit constants.

### 62-dimensional input encoding (verified)

[Encoder](encoding.py): `encode_values(record)` computes the fixed mapping with the standard library; `encode_record(record)` returns a fresh NumPy **float32 `(62,)`** vector. Neither uses the split, embedded config or observed extrema to change scaling. Scalar mappings are linear, quaternion handling only changes sign when w < 0, and no clipping or augmentation is applied. Malformed/nonfinite inputs and non-unit quaternions are rejected.

| Indices | Contents |
|---|---|
| 0-2 / 3-6 | Camera xyz / 4.8; canonical quaternion xyzw |
| 7 / 8 / 9 | Focal length, ambient, roughness mapped to [0,1] using the fixed ranges above |
| 10 + 13*i, i=0..3 | Light flag, xyz / 4.8, canonical xyzw, actual power mapped from 22.5-180 W, unchanged linear RGB, size mapped from 0.4-1.2 |

Preserve JSON light order for later E6; unused 13-value slots remain exactly zero. OOD elevation itself is not an encoded scalar: higher views can still produce all 62 values within [-1,1], without clipping. This does not undo the geometric distribution shift.

[Unit tests](tests/test_encoding.py) cover hand-calculated indices, all light counts/padding, global power bounds, quaternion signs, permutation order, fixed OOD mapping/no clipping, invalid inputs and NumPy shape/dtype/finiteness. Local result on 2026-10-17: **13 passed, 2 skipped because NumPy is absent**; no package was installed. Existing sampler tests: 3 passed. Five saved local smoke JSON files also passed arithmetic/schema checks; these are not formal-dataset verification. The 512 sampled metadata proposals used by unit tests are synthetic checks, not new renders or experimental results.

Cluster verification subsequently **passed**, job **960678**, CPU node **`xcnc17`**, Slurm **`COMPLETED`, exit `0:0`, elapsed 29 s**. Python 3.10.20 / NumPy 2.1.2 in existing `vipe`: **15 tests, zero skips/failures/errors**, then all **12,500 formal JSON records** passed shape `(62,)`, float32, finite-value, active-slot, exact zero-padding, canonical quaternion and applicable range checks.

| Split | Metadata records | Light-count groups (1 / 2 / 3 / 4) | Records outside [-1,1] |
|---|---:|---|---:|
| Train | 10,000 | 2474 / 2490 / 2521 / 2515 | 0 |
| Validation | 1,000 | 241 / 241 / 246 / 272 | 0 |
| Test | 1,000 | 254 / 253 / 264 / 229 | 0 |
| OOD | 500 | 105 / 128 / 134 / 133 | 0 |

Evidence: user-pasted `outputs/encoding_check/result_960678.json` and accounting output; remote artifacts were not independently retrieved. All five reported source/config SHA-256 values match the corresponding local files (`encoding.py`, encoder tests, `sampler.py`, checker and frozen config). No PNGs were read, cached images/input matrices written or training started. These are metadata checks, not model test-set evaluations. OOD's encoded bounds are expected under coordinate/quaternion encoding and fixed training constants.

Local Windows reproduction (with an already available Python):

```powershell
python -B -m unittest discover -s tests -p test_encoding.py -v
```

Reproduction only; no rerun is needed. Upload the encoding/check files from **local Windows PowerShell**. The SSH command is run by the user to create destination directories:

```powershell
ssh soc-cluster "mkdir -p /home/h/hongshan/cp4281/as3/tests /home/h/hongshan/cp4281/as3/outputs/encoding_check"
scp .\encoding.py soc-cluster:/home/h/hongshan/cp4281/as3/
scp .\tests\test_encoding.py soc-cluster:/home/h/hongshan/cp4281/as3/tests/
scp .\cluster\check_encoding.py soc-cluster:/home/h/hongshan/cp4281/as3/cluster/
```

[Read-only metadata checker](cluster/check_encoding.py) runs all 15 unit tests with **no skips**, then encodes all 12,500 formal JSON files and checks shape/dtype, finite values, active flags, zero padding, quaternion signs and in-distribution bounds. It verifies expected filenames/split counts and records source/config hashes and light-count summaries. OOD uses the same constants; any encoded range excursions are counted without clipping. It never reads PNGs, writes cached images/input matrices or evaluates trained models.

Submit in the **cluster Linux terminal** using the existing NumPy in `vipe`; no torch import or GPU is needed:

```bash
cd /home/h/hongshan/cp4281/as3
sbatch --job-name=as3_encode --partition=normal --cpus-per-task=2 \
  --mem=2G --time=00:15:00 --chdir=/home/h/hongshan/cp4281/as3 \
  --output=outputs/encoding_check/check_%j.log \
  --wrap="/home/h/hongshan/miniconda3/envs/vipe/bin/python -B -s -u cluster/check_encoding.py"
# After completion, replace JOBID with the submitted numeric job ID:
cat outputs/encoding_check/result_JOBID.json
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
# If failed, also inspect outputs/encoding_check/check_JOBID.log.
```

The supplied result meets all success criteria: `PASS`, all 15 tests without skips/failures/errors, 12,500 records and Slurm exit `0:0`. This step is complete. Do not proceed to image-cache creation or model work without the user's next authorization.

### Image preprocessing (small verification passed; full cache not built)

[Preprocessing](preprocessing.py) reuses the verified native OpenImageIO reader from [verify_part1_external.py](verify_part1_external.py). Read 512x512 uint16 RGB, without color/gamma transforms, flipping, rotation, cropping or channel permutation. For training, average each non-overlapping **4x4** area, then quantize once to **128x128 uint8 HWC RGB**. Debug 64x64 uses 8x8 areas directly from the native source. Future caches and E4 must call the same `preprocess_png` function.

For each channel, S is the sum of n native uint16 values. Since 65535 = 255*257, final round-half-up quantization is exactly `(2*S + 257*n) // (2*257*n)`. Use uint64 sums/arithmetic so no intermediate uint8 image or floating-point tie ambiguity is introduced. Filtering acts on stored AgX RGB numbers; no additional linearization is applied.

[Tests](tests/test_preprocessing.py) cover exact rational quantization/ties, a premature-8-bit counterexample, checkerboard low-pass behavior, asymmetric colors/directions, explicit block references, shape/dtype, unchanged sources and known 16-bit PNG scanlines with gamma metadata. Local result: **5 passed, 9 skipped** because NumPy/OpenImageIO are absent; no packages installed. Subsequent cluster result: **14 passed, zero skips/failures/errors** using existing standalone Blender Python (outside Blender).

[Small checker](cluster/check_preprocessing.py) then examines **8 fixed random training PNG/JSON pairs**, seed 4281. It checks native dtype, an independent float64 area reference, <=0.5/255 quantization error, channel means, selected exact blocks, prior Part 1 image means (tolerance 1e-7), and original PNG/JSON hashes before/after. It saves only a JSON report; fixtures are temporary, and no sample images, full cache or input matrix are saved. It does not inspect test/OOD images, evaluate models, render or train.

User-reported result **PASS**, job **962224**, CPU node **`xcnc18`**; Slurm **`COMPLETED`, exit `0:0`, elapsed 6 s**. Python 3.11.13, NumPy 1.26.4 and OpenImageIO 3.0.9.1. Training IDs: **979, 547, 6492, 1917, 9940, 5878, 7627, 6328**. All eight passed native `(512,512,3)` uint16 -> `(128,128,3)` uint8 checks and original-file hash preservation.

| Numerical check | Observed result |
|---|---|
| Max per-channel/pixel quantization error in [0,1] | 0.0019607843137255387; within the predeclared `0.5/255 + 1e-12` tolerance (only 4.86e-17 above the ideal half-step due to float64 reference arithmetic) |
| Max native image-mean difference from saved Part 1 analysis | 3.91659304987968e-9, below 1e-7 |
| Max whole-image mean change after filtering/uint8 quantization | 0.00015895386859787752 |
| Original PNG/JSON preservation | All eight before/after hash pairs unchanged; the first five also match prior reproduction-selection hashes |

Evidence: user-pasted `outputs/preprocessing_check/result_962224.json` and accounting output; remote artifacts were not independently retrieved. The four reported source hashes and Part 1 baseline hash match local files. This is a small preprocessing verification, not a full-cache check or a model experiment. No sample output images, full cache, input matrix or training were produced.

Reproduction only; no rerun needed. Upload from **local Windows PowerShell**:

```powershell
ssh soc-cluster "mkdir -p /home/h/hongshan/cp4281/as3/tests /home/h/hongshan/cp4281/as3/outputs/preprocessing_check"
scp .\preprocessing.py soc-cluster:/home/h/hongshan/cp4281/as3/
scp .\tests\test_preprocessing.py soc-cluster:/home/h/hongshan/cp4281/as3/tests/
scp .\cluster\check_preprocessing.py soc-cluster:/home/h/hongshan/cp4281/as3/cluster/
```

Run in the **cluster Linux terminal** using existing NumPy 1.26.4 / OpenImageIO 3.0.9.1 in Blender's standalone Python, not the Blender application; no GPU needed:

```bash
cd /home/h/hongshan/cp4281/as3
sbatch --job-name=as3_pixels --partition=normal --cpus-per-task=2 \
  --mem=2G --time=00:15:00 --chdir=/home/h/hongshan/cp4281/as3 \
  --output=outputs/preprocessing_check/check_%j.log \
  --wrap="tools/blender-5.0.1-linux-x64/5.0/python/bin/python3.11 -B -u cluster/check_preprocessing.py"
# After completion, replace JOBID with the submitted numeric job ID:
cat outputs/preprocessing_check/result_JOBID.json
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
# If failed, also inspect outputs/preprocessing_check/check_JOBID.log.
```

The supplied result meets all success criteria: `PASS`, 14 tests without skips/failures/errors, 8 training images passing, originals unchanged and Slurm exit `0:0`. This small-verification step is complete.

### Full data cache (verification passed; Slurm accounting pending)

[Builder](cluster/build_cache.py) and [cache I/O](cache_data.py) use existing standalone Blender Python, NumPy and OpenImageIO in a CPU Slurm job. For each split, write `data/cache128/SPLIT/images.npy` (uint8, `N x 128 x 128 x 3`) and `inputs.npy` (float32, `N x 62`); **row i = sample_id i**. Total array payload: **617,500,000 bytes (588.89 MiB)**, plus small headers/provenance files. Arrays are memory-mapped during construction; images are filtered once for production, with 14 image re-decodes for verification only. Raw sources remain read-only.

The contract pins the completed Part 1 manifest, frozen config, processing code, dependency versions and encoding/preprocessing specifications. Each split records all PNG/JSON SHA-256 values and cache-file hashes. Verification checks all 12,500 source pairs and input rows, plus 8 fixed training-image and 2 image checks per other split. A split is published only after verification; a kernel lock prevents concurrent builders. Rerun the same command after interruption: completed splits are verified/reused, and the interrupted split is rebuilt. Incompatible contracts or corrupt completed caches fail without overwriting them. Filesystem free-space checks do not measure personal quota.

[Cache tests](tests/test_cache_data.py) cover row alignment, source preservation, interruption/resume, reuse, changed sources/contracts and corruption. Local validation: syntax checks passed; 20 tests passed, 20 skipped because local NumPy/OpenImageIO are absent. Subsequent cluster job **962507**, CPU node **xcnc0**, reports **PASS: 40 tests, zero skips/failures/errors**, using Python 3.11.13, NumPy 1.26.4 and OpenImageIO 3.0.9.1. All four splits were created with counts **10000/1000/1000/500**, totaling **617,500,000 array bytes**; all 12,500 source hashes/input rows and 14 image spot checks passed, with originals unchanged and no augmentation or training.

Evidence: [user-reported result transcription](report/cache_build_result.reported.json), from pasted `outputs/cache_build/result_962507.json`; remote arrays were not independently retrieved. All eight reported processing/test-code hashes, the frozen config, formal manifest reference and specifications match local files. Light-count groups and input extrema agree with the earlier encoding check. The pasted result contains no final Slurm state, exit code or elapsed time; those remain unconfirmed. SSH disconnected during this job, but the supplied PASS result confirms the cache pipeline subsequently reached its successful result-writing stage.

Reproduction only; no resubmission is needed. Upload from **local Windows PowerShell** with one SCP authentication:

```powershell
scp -r .\cache_data.py .\encoding.py .\preprocessing.py .\verify_part1_external.py .\README.md .\tests .\cluster soc-cluster:/home/h/hongshan/cp4281/as3/
```

Submit in the **cluster Linux terminal**, from the project root:

```bash
cd /home/h/hongshan/cp4281/as3
mkdir -p outputs/cache_build
sbatch --job-name=as3_cache --partition=normal --cpus-per-task=2 \
  --mem=4G --time=01:00:00 --chdir=/home/h/hongshan/cp4281/as3 \
  --output=outputs/cache_build/build_%j.log \
  --wrap="env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 tools/blender-5.0.1-linux-x64/5.0/python/bin/python3.11 -B -u cluster/build_cache.py"
# After completion, replace JOBID with the submitted numeric job ID:
cat outputs/cache_build/result_JOBID.json
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
# If failed, also inspect outputs/cache_build/build_JOBID.log.
```

All cache-result criteria are met. A successful run also writes `data/cache128/manifest.json`. The only outstanding cache check is `sacct -j 962507 --format=JobID,JobName,State,ExitCode,Elapsed,NodeList` in the cluster Linux terminal; expect `COMPLETED` and `0:0`. No rebuild is needed. The user subsequently authorized the Model 1 implementation below.

### Model 1 (synthetic verification passed)

[Query-token renderer](models/query_token.py): seven condition tokens from camera **8** / ambient **1** / roughness **1** / four light slots **13** each. Lights share one MLP, with learned slot embeddings and unchanged ordering. The 32x32 learned query grid adds fixed 2-D sine-cosine positions; **10 blocks, width 384, 6 heads**, cross-attention -> self-attention -> MLP, pre-LayerNorm and learned per-head Q/K RMSNorm. A linear head emits 4x4 RGB patches assembled into BCHW **128x128** images. Explicit choices for unspecified details: GELU, MLP expansion 4, separate cross-context LayerNorm, final LayerNorm and sigmoid output. **Measured parameter count: 24,693,040 (24.7M), matching the analytical count.** `image_size=64` and smaller width/depth are separate debug configurations; production defaults remain prescribed.

Attention uses [PyTorch 2.7 SDPA](https://docs.pytorch.org/docs/2.7/generated/torch.nn.functional.scaled_dot_product_attention.html) with explicit zero dropout. [Sixteen tests](tests/test_query_token.py) cover input slicing/shared lights, positional and patch orientation, attention numerics, RMSNorm precision, block order, deterministic forwards, finite gradients, sample independence and in-memory state-dict round trips. Python 3.10 syntax checks passed locally; all 16 runtime tests skipped because local torch is absent. No package was installed.

[Synthetic checker](cluster/check_query_token.py) requires all 16 tests without skips, then measures the full default model on CUDA with four encoded synthetic scenes (1-4 lights), checking `(4,3,128,128)` output, exact repeat/train-eval agreement, float32 and bfloat16 forward/backward, finite gradients and unchanged parameters. It uses deterministic math attention for correctness; its memory observation is not a batch-size recommendation or E7 benchmark. No dataset/cache reading, optimizer, parameter updates, pretrained weights, training or model-quality evaluation.

User-reported **PASS**, job **963294**, node **xgpg0**, A100-PCIE-40GB, torch **2.7.0+cu128** / Python **3.10.20**; Slurm **COMPLETED**, exit **0:0**, elapsed **16 s**. All **16 tests passed without skips/failures/errors**. Full-model output `(4,3,128,128)` was finite in [0,1], exact on repeated and train/eval forwards; float32 and bfloat16 backward checks passed with finite nonzero input/component gradients. Parameters remained unchanged. Peak allocated CUDA memory was **1,005,916,672 bytes (0.937 GiB)** for this synthetic check only. Evidence: user-pasted `outputs/model1_check/result_963294.json` and Slurm accounting; all seven reported source/config hashes match local files. Remote artifacts were not independently retrieved. Synthetic probe losses are not image-quality results.

Reproduction only; no rerun needed. Upload from **local Windows PowerShell**, one SCP authentication:

```powershell
scp -r .\models .\tests .\cluster .\README.md soc-cluster:/home/h/hongshan/cp4281/as3/
```

Run in the **cluster Linux terminal** with the existing `vipe` interpreter:

```bash
cd /home/h/hongshan/cp4281/as3
sacct -j 962507 --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
mkdir -p outputs/model1_check
sbatch --job-name=as3_model1 --partition=gpu --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=8G --time=00:15:00 \
  --chdir=/home/h/hongshan/cp4281/as3 \
  --output=outputs/model1_check/check_%j.log \
  --wrap="env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /home/h/hongshan/miniconda3/envs/vipe/bin/python -B -s -u cluster/check_query_token.py"
# After completion, replace JOBID with the submitted numeric job ID:
cat outputs/model1_check/result_JOBID.json
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
# If failed, also inspect outputs/model1_check/check_JOBID.log.
```

All Model 1 synthetic-check success criteria are met; this step is complete.

### Model 2 (synthetic verification passed)

[FiLM convolutional renderer](models/film_conv.py) accepts the same frozen 62-dimensional encoding. A global MLP consumes the first 10 values; a shared MLP consumes each 13-value light slot. Sum the light features after active-flag masking, append light count / 4, and fuse with the global features into a **256-dimensional** condition. This is mathematically permutation invariant; floating-point reduction order may introduce small differences. Empty light features are masked, including MLP biases. Input encoding and stored JSON order remain unchanged.

A dense projection creates **512 x 8 x 8** features. Five FiLM residual blocks use channels **512/256/128/64/32**, with four spatial 2x replications followed by 3x3 convolutions, ending at **128x128**. GroupNorm (8 groups), conditional channel scale/offset, SiLU, projected residual shortcuts, and a final 3x3 RGB convolution plus sigmoid replace Model 1's attention/query/independent patch decoder. **Measured parameter count: 17,466,499**, matching the analytical count and below 50M. Debug 64x64 starts from 4x4 features. Feature replication is internal to the model; native image-cache preprocessing remains the same area filter.

Design rationale: shared spatial convolutions let neighboring output pixels interact across former patch boundaries, while set pooling addresses light-order sensitivity. These are hypotheses for later comparison, not measured improvements. [GroupNorm](https://docs.pytorch.org/docs/2.7/generated/torch.nn.GroupNorm.html) uses sample statistics in both train/eval modes; there is no BatchNorm or dropout. No claim is made that Model 2 beats Model 1.

[Fifteen tests](tests/test_film_conv.py) cover parameter count/limit, condition slices, masked sums/counts, inactive lights, reversal invariance, feature directions/gradients, FiLM, stage shapes, deterministic outputs, sample independence, finite gradients and in-memory state round trips. Local Python 3.10 syntax checks passed; all 15 runtime tests skipped because local torch is absent. [Synthetic GPU checker](cluster/check_film_conv.py) requires all tests without skips, then checks the full default model on four synthetic scenes (1-4 lights), float32/bfloat16 forward/backward, repeated/train-eval outputs, light reversal within `rtol=1e-5, atol=1e-6`, and unchanged parameters. This is not formal E6 or a quality/speed experiment. No dataset/cache reads, optimizer, parameter updates, pretrained weights or training.

User-reported **PASS**, job **963589**, node **xgpg5**, A100-PCIE-40GB, Python **3.10.20** / torch **2.7.0+cu128**; Slurm **COMPLETED**, exit **0:0**, elapsed **5 s**. All **15 tests passed with zero skips/failures/errors**. Full-model output `(4,3,128,128)` was finite in [0,1], exact on repeated and train/eval forwards. Float32/bfloat16 backward checks passed with finite nonzero input/component gradients; parameters remained unchanged. Synthetic light reversal passed (`rtol=1e-5, atol=1e-6`), maximum absolute output difference **9.834766387939453e-7**. Peak allocated CUDA memory was **1,327,309,824 bytes (1.236 GiB)** for this check only. Evidence: user-pasted `outputs/model2_check/result_963589.json` and accounting; all seven source/config hashes match local files. Remote artifacts were not independently retrieved. These synthetic probes are not training, formal E6, image-quality results or a speed benchmark. The earlier missing-file launch failure (963503) required source upload, with no model-code change.

Reproduction only; no rerun needed. Upload from **local Windows PowerShell**, one SCP authentication:

```powershell
scp -r .\models .\tests .\cluster .\README.md soc-cluster:/home/h/hongshan/cp4281/as3/
```

Run in the **cluster Linux terminal** with existing `vipe`:

```bash
cd /home/h/hongshan/cp4281/as3
mkdir -p outputs/model2_check
if [ -f cluster/check_film_conv.py ] && [ -f models/film_conv.py ] && [ -f tests/test_film_conv.py ]; then
sbatch --job-name=as3_model2 --partition=gpu --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=8G --time=00:15:00 \
  --chdir=/home/h/hongshan/cp4281/as3 \
  --output=outputs/model2_check/check_%j.log \
  --wrap="env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /home/h/hongshan/miniconda3/envs/vipe/bin/python -B -s -u cluster/check_film_conv.py"
else
  echo "Upload incomplete; job not submitted."
fi
# After completion, replace JOBID with the submitted numeric job ID:
cat outputs/model2_check/result_JOBID.json
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
# If failed, also inspect outputs/model2_check/check_JOBID.log.
```

All Model 2 synthetic-check success criteria are met; this step is complete.

### Training and checkpoint recovery (diagnostic passed)

[Entry point](train.py) and [framework guide](training/README.md): specified L1 + 0.15 LPIPS-VGG, AdamW, 1k warmup/40k cosine, clipping 1.0, EMA 0.999 and validation-only best selection. Formal defaults are batch 64 at 128x128; micro-batching preserves the effective batch. Resume restores model/EMA/optimizer, step/schedule, RNG and shuffle position, with source/cache/runtime checks. Latest saves are atomic; best files contain EMA weights. Frozen LPIPS loads only the approved local weights with downloads blocked. Formal runs use `checkpoints/`; diagnostics use `outputs/training_check/`.

[Tests](tests/test_training.py): local 6 passed/11 skipped; subsequent cluster job **969097** passed **17/17 with zero skips/failures/errors**. On **xgph14, A100 MIG 3g.40gb**, both models matched exactly between 3 continuous updates and 1 + fresh-process resume to 3: online/EMA/AdamW/RNG/shuffle state, diagnostics and best EMA tensors. Slurm **COMPLETED / 0:0**, elapsed **1m25s**. Debug only: **64x64, batch 2/micro 1, first 8 train and 4 validation rows**, 12 model updates across both branches/models. Caches unchanged; no test/OOD access or formal training. Artifacts: **1,425,775,772 bytes** under `outputs/training_check/job_969097/`. [User-reported result](report/training_resume_result.reported.json); all 11 source hashes match local files, remote checkpoints not independently retrieved. Diagnostic PSNR/loss is not formal evaluation evidence.

Reproduction entry: `cluster/check_training.py` with vipe in a GPU Slurm job; see the [framework guide](training/README.md). No rerun needed.

### Training resource profile (passed)

[Profiler](cluster/profile_training.py) measures both models at **128x128, effective batch 64, bf16, auto SDPA** using the unchanged training path. Each micro-batch candidate (64/32/16/8/4/2/1) gets a fresh process: **2 warmup + 5 timed updates**, then EMA inference on 64 validation rows. Stop after two candidates with tensor peak <=85% and reserved peak <=95% of initial free GPU memory; choose the fastest measured safe candidate. CUDA is synchronized for timing. Only OOM triggers a smaller candidate; other errors stop the profile.

User-reported job **969218**, **xgph14 / A100 MIG 3g.40gb** (39.25 GiB visible): **PASS**, five planning tests passed; Slurm **COMPLETED / 0:0**, elapsed **50 s**. Both micro-batches 64 and 32 fit safely for each model; 64 was faster in both cases. Selected **batch/micro 64**, with the default formal recipe unchanged.

| Model | Seconds/update | Images/s | Peak allocated / reserved GiB | Estimated 40k run | Suggested Slurm limit |
| --- | ---: | ---: | ---: | ---: | --- |
| Query-token transformer | 0.833 | 76.83 | 21.22 / 22.91 | 9.33 h | gpu-long, 12 h |
| FiLM convolutional renderer | 0.394 | 162.39 | 8.06 / 9.88 | 4.40 h | gpu-long, 6 h |

Estimates include 20 full validations extrapolated from 64 rows and 40 conservative full+best checkpoint writes. Planning budgets add 25% + 15 min (42,871 / 20,686 s), rounded up above; queue/startup time and future node/filesystem contention are excluded. These short training measurements are not E7 inference benchmarks or quality results. Diagnostic artifacts: **1,697,585,736 bytes** under `outputs/training_profile/job_969218/`, alongside proposed formal JSON configs. [User-reported result](report/training_profile_result.reported.json); all 11 source hashes, selected configs and estimate arithmetic verified locally. Remote checkpoints were not independently retrieved. Caches unchanged; no test/OOD reads, downloads or formal training. Formal runs must start fresh. See [protocol details](training/README.md#resource-profile-passed).

Upload from **local Windows PowerShell**, one SCP authentication:

```powershell
scp -r .\training .\tests .\cluster .\report .\README.md soc-cluster:/home/h/hongshan/cp4281/as3/
```

Reproduction in the **cluster Linux terminal**; no rerun needed. This command profiles resources only:

```bash
cd /home/h/hongshan/cp4281/as3
mkdir -p outputs/training_profile
if [ -f cluster/profile_training.py ] && [ -f training/profile_plan.py ] && [ -f tests/test_profile_plan.py ]; then
  sbatch --job-name=as3_profile --partition=gpu --gres=gpu:a100-40:1 \
    --cpus-per-task=2 --mem=16G --time=00:30:00 \
    --chdir=/home/h/hongshan/cp4281/as3 \
    --output=outputs/training_profile/profile_%j.log \
    --wrap="env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /home/h/hongshan/miniconda3/envs/vipe/bin/python -B -s -u cluster/profile_training.py"
else
  echo "Upload incomplete; job not submitted."
fi
# Replace JOBID with the submitted numeric job ID:
cat /home/h/hongshan/cp4281/as3/outputs/training_profile/result_JOBID.json
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
# If failed, also inspect outputs/training_profile/profile_JOBID.log.
```

Success: `PASS`, both models have a safe measured candidate and proposed config/runtime estimate, caches unchanged, no test/OOD access, Slurm `COMPLETED` / `0:0`. Job 969218 meets these checks. The subsequent formal-launch step has now been authorized.

### Formal training (completed)

User-reported completion on **2026-10-18**: both jobs and their batch/extern/Python steps are **COMPLETED / 0:0**. Both summaries report **40000 updates**, `formal_training_complete=true`, `stop_reason=requested_step`, and an existing selected EMA checkpoint. [Completion record](report/training_completion_969358_969359.reported.json); remote JSON/checkpoints were not independently retrieved or rehashed.

| Model | Job / node | Elapsed | Best validation PSNR | Selected EMA step |
| --- | --- | --- | ---: | ---: |
| query_token | 969358 / xgpg7 | 05:15:59 | 38.393374 dB | 40000 |
| film_conv | 969359 / xgph12 | 04:30:57 | 32.313426 dB | 22000 |

Selected files: `checkpoints/query_token_v1/best_step_00040000.pt` and `checkpoints/film_conv_v1/best_step_00022000.pt`. Preserve these for later evaluation; FiLM selection uses its 22k EMA rather than final-step weights. These are **validation PSNRs**, not test/OOD results. No resubmission is needed; E1-E7 requires the user's next authorization.

[Configs](training/configs/) exactly match the reviewed 969218 proposals: **128px, batch/micro 64, bf16, seed 4281**, full train/validation splits and the [40k recipe](training/README.md#recipe). Start both models from fresh initialization, in separate jobs/checkpoint directories. Each requests `gpu-long`, **gpu:a100-40:1**, 2 CPUs, 16 GiB host RAM; limits **12 h / 6 h** for query_token / film_conv. Slurm determines concurrency. No test/OOD evaluation is launched.

[Submitter](cluster/submit_training.py) uses system Python without importing torch on login. It checks the reviewed source hashes/configs, prevents duplicate active jobs and existing-run overwrites, and validates **both** jobs with `sbatch --test-only` before submitting either. Scheduler/resource errors stop submission; no automatic partition/GPU fallback. Each accepted job is immediately recorded in `outputs/training/submissions.jsonl`. Seven local tests passed (mocked scheduler, no jobs submitted); Python 3.10 syntax passed. Bash syntax and scheduler checks run on the cluster during submission.

Upload from **local Windows PowerShell**, one SCP authentication:

```powershell
scp -r .\training .\cluster .\tests .\report .\README.md soc-cluster:/home/h/hongshan/cp4281/as3/
```

Reproduction in the **cluster Linux terminal**; formal runs are complete, so do not resubmit:

```bash
cd /home/h/hongshan/cp4281/as3
/usr/bin/python3 -B -u cluster/submit_training.py
squeue -u hongshan -n as3_qtok,as3_film -o "%.18i %.12P %.12j %.2t %.10M %R"
# Once running and log files exist:
tail -n 20 outputs/training/*_*.log
```

Startup success: two recorded job IDs, then logs show the expected config and finite loss at step 1; `PD` means queued, not failed. Formal outputs: `checkpoints/{query_token,film_conv}_v1/` with `run.json`, periodic `latest.pt`/`progress.json`, validation-selected best EMA and final `last_invocation.json`. Completion requires **step 40000 and formal_training_complete=true**, plus Slurm `COMPLETED / 0:0`; an early graceful save exits the batch script with code 3. SSH disconnection after submission does not stop jobs. Keep training source/config files unchanged while jobs run. See [monitoring and recovery](training/README.md#formal-submission-and-recovery).

### Evaluation readiness (passed)

[Checkpoint/metric check](cluster/check_evaluation.py), **validation only**, before opening test/OOD arrays. Verify selected EMA hashes/metadata, all 20 validation records, unchanged training sources/config/runtime/assets and validation-cache identity. Recompute all 1000 validation images per model in float32, batch 8; require PSNR reproduction within **0.0001 dB**, with an independent NumPy per-image PSNR cross-check within **1e-8 dB**. Check PSNR/SSIM/raw LPIPS on the first eight validation rows only. Do not change checkpoint selection or train any parameters.

[Metric contract and remaining evaluation plan](evaluation/README.md): RGB [0,1], per-image float64 PSNR; SSIM Gaussian 11x11, sigma 1.5, range 1, population covariance, RGB mean; offline LPIPS-VGG on 2*x-1 without the training coefficient. [Tests](tests/test_evaluation.py): local 7 passed / 8 skipped, followed by cluster **15/15 with zero skips/failures/errors**. No dependency installation/download was needed.

User-reported **PASS**, job **971044**, **xgpg6 / A100-PCIE-40GB**, Slurm **COMPLETED / 0:0**, elapsed **29 s**. Both selected EMA hashes matched, repeated inference was exact, protected inputs were unchanged, and offline LPIPS checks passed. [Full reported result](report/evaluation_check_971044.reported.json); all five evaluation source hashes, 15 locally available protected-file hashes, metric contract and score arithmetic verified locally. Remote checkpoints/cache files were not independently retrieved.

| Model | Selected EMA step | Recomputed full-validation PSNR | Difference from training record |
| --- | ---: | ---: | ---: |
| query_token | 40000 | 38.39337414226308 dB | 0.0 dB |
| film_conv | 22000 | 32.313425632126105 dB | 0.0 dB |

Maximum per-image Torch/NumPy PSNR differences were **1.42e-14 / 7.11e-15 dB**, respectively. Prefix-eight SSIM/LPIPS values are validation diagnostics only. This readiness job read only validation; no test/OOD access, prediction arrays, optimizer/parameter updates or downloads. The subsequent authorized formal test/OOD evaluation has also completed below.

Upload from **local Windows PowerShell**, one SCP authentication:

```powershell
scp -r .\evaluation .\tests .\cluster .\report .\README.md soc-cluster:/home/h/hongshan/cp4281/as3/
```

Reproduction in the **cluster Linux terminal**; job 971044 already passed, no rerun needed:

```bash
cd /home/h/hongshan/cp4281/as3
mkdir -p outputs/evaluation_check
sbatch --job-name=as3_evalchk --partition=gpu --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=16G --time=00:15:00 \
  --chdir=/home/h/hongshan/cp4281/as3 \
  --output=outputs/evaluation_check/check_%j.log \
  --wrap="env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /home/h/hongshan/miniconda3/envs/vipe/bin/python -B -s -u cluster/check_evaluation.py"
# After completion, replace JOBID with the submitted numeric ID:
cat /home/h/hongshan/cp4281/as3/outputs/evaluation_check/result_JOBID.json
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
```

Success: **PASS**, all 15 tests pass, both selected EMA hashes match and validation PSNRs reproduce; protected inputs unchanged, `test_ood_read=false`, no training/downloads, Slurm **COMPLETED / 0:0**. Job 971044 meets these criteria. Result JSON records checkpoint identities for later evaluation; no image/prediction arrays were written.

### Formal E1/E2/E5 (completed)

User-reported **PASS**, job **971300**, **xgpg2 / A100-PCIE-40GB**, Slurm **COMPLETED / 0:0**, elapsed **1m36s**; **29/29 tests**, zero skips/failures/errors. All eight predictor/split phases completed fresh in this job (1000 test / 500 OOD each, no reused rows). Selected checkpoint hashes match readiness; protected inputs unchanged, no training/downloads or checkpoint reselection. Artifacts: **592,485,565 bytes** under `outputs/evaluation/formal_v1/`, including float32 model predictions for later reuse.

| Split | Predictor | PSNR (dB, higher better) | SSIM (higher better) | LPIPS (lower better) |
| --- | --- | ---: | ---: | ---: |
| test | Mean training image | 20.518474 | 0.813536 | 0.408113 |
| test | Nearest training image | 20.962814 | 0.773760 | 0.236313 |
| test | Query-token EMA 40k | 38.442125 | 0.975137 | 0.025568 |
| test | FiLM-conv EMA 22k | 32.334418 | 0.939617 | 0.070650 |
| ood | Mean training image | 18.249227 | 0.845001 | 0.416844 |
| ood | Nearest training image | 19.468438 | 0.786239 | 0.280723 |
| ood | Query-token EMA 40k | 33.056930 | 0.928643 | 0.090520 |
| ood | FiLM-conv EMA 22k | 27.966067 | 0.887415 | 0.182889 |

Light-count group sizes (1/2/3/4): **test 254/253/264/229**, **OOD 105/128/134/133**, identical for all predictors. Overall scores match count-weighted group means; models outperform both baselines on all three metrics in each split. Query-token leads FiLM on all three; PSNR drops from test to OOD by **5.385196 / 4.368351 dB**, respectively. E3 qualitative evidence is recorded below; E6 permutation evidence is recorded below; E7 speed evidence is complete below; E4 numerical prediction evidence is complete below; plots/videos and local review are complete (975549), with playback confirmed by the user.

[Full reported JSON](report/evaluation_metrics_971300.reported.json), [overall CSV](report/evaluation_metrics_971300.reported.csv), [light-count CSV](report/evaluation_light_counts_971300.reported.csv). All **12 source hashes**, **28 locally available protected-file hashes**, selected EMA identities, counts and weighted means verified locally. Remote prediction arrays/manifests were not independently retrieved. Contract SHA256: `a8c47e66ae04a5c9f5caf212b865c914c0577cdf6542bf3204bdb8aeb7422896`; final manifest SHA256: `b8ae04fece5809389b67ebe1440ef6b1093bd4e91488ceea1041a2b25a19604d`.

[Runner](cluster/evaluate_metrics.py): fixed **query_token 40k EMA / film_conv 22k EMA**, float32, batch 8, validated metric contract. Evaluate **1000 test / 500 OOD** images, plus two shared baselines fitted only on the 10000 training rows: mean training image and nearest training image by float64 Euclidean distance in fixed 62-D encoding (lowest training ID on ties). Save overall and light-count-group PSNR/SSIM/raw LPIPS, per-image CSV/JSON and unquantized model predictions. No E3 figures, E4 video or E6/E7 runs in this step.

[Protocol, storage and recovery](evaluation/README.md#formal-e1e2e5-completed). Outputs: `outputs/evaluation/formal_v1/`; predicted image payload **589,824,000 bytes (562.5 MiB)** plus small score/index files, with a 2 GiB shared-free-space preflight. Original data/caches/checkpoints are read-only. Atomic batch commits reuse completed rows after technical interruption; completed runs verify/reuse saved results without rescoring. No source/config changes or test-based selection. Source/runtime identities are pinned to readiness 971044.

[Tests](tests/test_evaluation_run.py): **29 total** including the established metric tests; local **13 passed / 16 skipped**, subsequently **29/29 passed on cluster**. Baselines, nearest-neighbor precision/ties, row/group aggregation, corruption detection and recovery are covered. No software/weights were installed/downloaded.

Upload from **local Windows PowerShell**, one SCP authentication:

```powershell
scp -r .\evaluation .\tests .\cluster .\report .\README.md soc-cluster:/home/h/hongshan/cp4281/as3/
```

Reproduction in the **cluster Linux terminal**; job 971300 passed, no resubmission needed:

```bash
cd /home/h/hongshan/cp4281/as3
mkdir -p outputs/evaluation
sbatch --job-name=as3_e125 --partition=gpu --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=16G --time=01:00:00 \
  --chdir=/home/h/hongshan/cp4281/as3 \
  --output=outputs/evaluation/metrics_%j.log \
  --wrap="env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /home/h/hongshan/miniconda3/envs/vipe/bin/python -B -s -u cluster/evaluate_metrics.py"
# After completion, replace JOBID with the submitted numeric ID:
cat /home/h/hongshan/cp4281/as3/outputs/evaluation/result_JOBID.json
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
```

Success: **PASS**, 29 tests with zero skips/errors/failures, four predictors x two splits with totals 1000/500 and correct group counts, saved prediction/score artifacts, protected inputs unchanged and Slurm **COMPLETED / 0:0**. Job 971300 meets these criteria. This substep is complete; E3 is recorded below. E7 is complete below; E4.1 ground truth and local visual review passed below.

### E3 qualitative figures (complete)

User-reported **PASS**, job **971455**, **xcnz5**, Slurm **COMPLETED / 0:0**, elapsed **11 s**; **11/11 tests**, zero skips/failures/errors. Generated **6 page PNGs, 2 PDFs and 24 native triptychs**, totaling **5,296,021 bytes (5.05 MiB)**. Exact PNG round trips and unchanged protected inputs passed; zero model forwards, metric recomputations, checkpoint loading or downloads. [Reported JSON](report/qualitative_generation_971455.reported.json). All **3 source hashes** and **16 locally available protected-file hashes** match. Approved local transfer and E3 visual review are complete.

Worst test IDs by saved PSNR: **query_token 657/519/526/923**; **film_conv 858/830/514/58**. Both random sets match the fixed seed and the selected worst rows are in ascending PSNR order.

**Local review PASS (2026-10-18):** pinned manifest/contract and **34 listed file hashes** match; all 30 PNGs decode as RGB at the prescribed dimensions. All 24 page triptychs match native pixels at exact 3x zoom, and shared random ground-truth panels match across models. All six real comparison pages and four native triptychs were visually inspected: readable captions, correct EMA steps/panel order, consistent orientation and no visible layout clipping. Both three-page PDFs contain the reviewed page pixels in the correct order/placement; checked by lossless stream decoding, not an independent PDF renderer. [Local evidence](report/qualitative_review_971455.local.json).

On these fixed examples, query-token preserves contours/details and shading more closely; FiLM shows more blur and broader shadow/background residuals. Both models' worst examples show silhouette and cast-shadow errors (notably query-token 526 and FiLM 858/514). These are descriptive E3 observations, not causal claims or new metrics. E3 artifacts are ready for final report layout; E6 and E7 passed below; E4.1 ground truth and local visual review passed below.

[CPU generator](cluster/make_qualitative.py) reuses the pinned test predictions and per-image scores from 971300; **no torch/model/checkpoint loading or image-metric recomputation**. Common random IDs (seed 4281): **734, 61, 34, 405, 119, 621, 367, 995**. Each model also gets its four lowest saved test PSNRs, ties by sample ID. Retain any overlap with the random set; no cherry-picking or resampling.

For each model, produce 12 native 128x384 RGB triptychs, two random pages, one worst page and a three-page PDF. Columns: ground truth / prediction / absolute error x4; error clips to [0,1] only for display, with no per-image normalization. Pages show exact 3x nearest pixel zoom; metrics/float32 predictions stay unchanged. [Protocol](evaluation/README.md#e3-qualitative-figures-complete). Output: `outputs/qualitative/e3_v1/` (**6 page PNGs, 2 PDFs, 24 native PNGs**, selection/contract/manifests). No E4/E6/E7 work in this step.

[Tests](tests/test_qualitative.py): **local 8 passed / 3 skipped** (NumPy absent); **cluster 11/11 passed**. Python 3.10 syntax passed. Synthetic layout and actual E3 visual checks passed. All 12 E1/E2/E5 source hashes remain unchanged. No installation/download is required to generate figures. Allow 256 MiB shared free space when reproducing generation.

Upload from **local Windows PowerShell**, one SCP authentication:

```powershell
scp -r .\evaluation .\tests .\cluster .\report .\README.md soc-cluster:/home/h/hongshan/cp4281/as3/
```

Reproduction in the **cluster Linux terminal**, CPU partition only; job 971455 passed, no resubmission needed:

```bash
cd /home/h/hongshan/cp4281/as3
mkdir -p outputs/qualitative
sbatch --job-name=as3_e3 --partition=normal --cpus-per-task=2 \
  --mem=4G --time=00:10:00 --chdir=/home/h/hongshan/cp4281/as3 \
  --output=outputs/qualitative/figures_%j.log \
  --wrap="env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /home/h/hongshan/miniconda3/envs/vipe/bin/python -B -s -u cluster/make_qualitative.py"
# After completion, replace JOBID with the submitted numeric ID:
cat /home/h/hongshan/cp4281/as3/outputs/qualitative/result_JOBID.json
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
```

Generation success: **PASS**, 11 tests without skips/failures/errors, correct random/worst selections and file counts, exact PNG round trips, protected inputs unchanged, zero model forwards, Slurm **COMPLETED / 0:0**. Job 971455 meets these criteria; the subsequent local integrity and real-image review also passed.

Approved figure transfer in **local Windows PowerShell**, one SCP authentication; 5.05 MiB to `outputs/qualitative_review/e3_v1/`. Already complete; reproduction only:

```powershell
cd "D:\NUS CS\Y3 S1\CP4281\assignments\as3"
New-Item -ItemType Directory -Force ".\outputs\qualitative_review" | Out-Null
scp -r soc-cluster:/home/h/hongshan/cp4281/as3/outputs/qualitative/e3_v1 .\outputs\qualitative_review\
if ($LASTEXITCODE -ne 0) { throw "E3 figure transfer failed; report the SCP output." }
```

The completed transfer matches the pinned manifest and every listed hash; all six actual comparison pages and selected native triptychs have been inspected. No further cluster commands are needed for E3.

### E6 light permutation (complete)

User-reported **PASS**, job **971699**, **xgpg5 / A100-PCIE-40GB**, Slurm **COMPLETED / 0:0**, elapsed **25 s**; **28/28 tests**, zero skips/failures/errors. Each model scored the same **746** multi-light test rows (2/3/4: **253/264/229**). The **254** unchanged single-light controls per model reproduced exactly (maximum pixel difference **0.0**). All 250 batch forwards were new; no training, downloads, LPIPS loading or checkpoint reselection. Protected inputs remained unchanged.

| Model | Original vs. truth (dB) | Reversed vs. truth (dB) | Original vs. reversed (dB) | Truth PSNR delta (dB) |
| --- | ---: | ---: | ---: | ---: |
| query_token | 38.638850 | 38.639905 | 61.157147 | +0.001055 |
| film_conv | 31.960474 | 31.960474 | 120.000000 | +2.83236e-8 |

These are **746-row subset means**, not the full-test E1 scores. Query-token has a small average response to slot reversal, with maximum absolute pixel change **0.0515596271**; mean ground-truth PSNR is effectively unchanged. FiLM is invariant within floating-point rounding: maximum absolute pixel change **1.847743988e-6**. Its **120 dB** prediction-pair PSNR reaches the MSE-floor cap and does **not** establish bitwise identity. No test-based tuning follows these results.

[Full reported JSON](report/permutation_971699.reported.json), [overall and light-count CSV](report/permutation_971699.reported.csv). All **4 E6 source hashes**, **33 locally available protected-file hashes**, selected EMA identities, E1 original group PSNRs and count-weighted group means verified locally. Remote E6 arrays/manifests were not independently retrieved. Artifacts: **294,149,270 bytes (280.52 MiB)**. Contract SHA256: `ec66b526be23f2902241e3ad038f92422afa8935989dc541a6e8bc151bb03c83`; manifest SHA256: `1df174efad180c9da9f36efcbff87752911b5376ed5cf85b9bbbb62140ed5179`.

[Runner](cluster/evaluate_permutation.py) evaluates only E6 with the fixed **query_token 40k EMA / film_conv 22k EMA**. Reverse whole 13-D **active** light slots; keep the camera/global encoding and all-zero empty slots unchanged. The scored subset is **746 test rows** with light counts **2:253, 3:264, 4:229**. Reuse original float32 predictions and per-image PSNR from job 971300; no new unpermuted multi-light pass or checkpoint selection.

Preserve E1's consecutive **batch-8** row layout, float32 eval, deterministic algorithms, auto SDPA and TF32 off. One forward pass over 1000 rows per model includes **254 unchanged one-light numerical controls**, excluded from the E6 scores; their maximum absolute prediction difference must be <=1e-5. This avoids changing batch shapes/order when testing light permutation. Original target conversion uses E1's CUDA float32 `/255` path; every saved original PSNR is checked within 1e-8 dB.

Report the equal-image mean PSNR of **original vs. truth**, **reversed vs. truth**, and **original vs. reversed**, overall and for light counts 2/3/4, with counts and after-minus-before PSNR. Float64 RGB MSE and the existing 1e-12 floor apply: identity is capped at **120 dB**; eligible maximum absolute pixel difference is also recorded. FiLM is mathematically invariant to light order, but exact floating-point identity is not assumed.

[Tests](tests/test_permutation.py): 13 new slot/subset/metric/recovery checks plus 15 established metric/selection checks, **28 total**. Locally **12 passed / 16 skipped** because numerical dependencies are absent; Python 3.10 syntax passed. Cluster job 971699 passed all 28 with **zero skips/failures/errors before formal test data access**. All 12 frozen E1/E2/E5 source hashes remain unchanged. No packages, LPIPS assets or model weights are downloaded or installed; no LPIPS weights are loaded. E4/E7 are outside this step.

Output: `outputs/permutation/e6_v1/{contract.json,summary.json,manifest.json}` and per-model `batch_XXXXXX.json`, `reversed_XXXXXX.npy`, `per_image.json`, `per_image.csv`, `summary.json`. Save reversed float32 predictions only for eligible rows: **293,339,136 bytes (279.75 MiB)** payload across both models, plus headers/scores/manifests. Require 1 GiB shared free space (not a quota measurement). Checksum-verified committed batches are reused after interruption; completed output is verified/reused without forwards. Protected E1/cache/checkpoint/source files are rehashed after execution.

Upload from **local Windows PowerShell**, one SCP authentication:

```powershell
cd "D:\NUS CS\Y3 S1\CP4281\assignments\as3"
scp -r .\evaluation .\tests .\cluster .\report .\README.md soc-cluster:/home/h/hongshan/cp4281/as3/
```

Reproduction in the **cluster Linux terminal**, using existing vipe and the verified GPU type; job 971699 passed, no resubmission needed:

```bash
cd /home/h/hongshan/cp4281/as3
mkdir -p outputs/permutation
sbatch --job-name=as3_perm --partition=gpu --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=8G --time=00:10:00 \
  --chdir=/home/h/hongshan/cp4281/as3 \
  --output=outputs/permutation/check_%j.log \
  --wrap="env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /home/h/hongshan/miniconda3/envs/vipe/bin/python -B -s -u cluster/evaluate_permutation.py"
# After completion, replace JOBID with the submitted numeric ID:
cat /home/h/hongshan/cp4281/as3/outputs/permutation/result_JOBID.json
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
# If failed, also read outputs/permutation/check_JOBID.log.
```

Success: **PASS**, all 28 tests without skips, both models scored on the same 746 eligible rows, group counts 253/264/229, 254 unchanged one-light controls per model passing tolerance, saved paired scores/predictions, protected inputs unchanged, Slurm **COMPLETED / 0:0**. Job 971699 meets these criteria. E6 is complete; E7.1 is complete and documented below. Cycles timing is complete below; E4.1 ground truth and local visual review passed below.

### E7.1 network speed (complete)

User-reported **PASS**, job **971879**, **xgph12**, Slurm **COMPLETED / 0:0**, elapsed **1m29s**; **11/11 tests** without skips/failures/errors, **488 model calls**, unchanged protected inputs and no Cycles measurement. Actual allocation: **A100 80GB PCIe MIG 3g.40gb**, **42,144,366,592 usable bytes**, driver **580.178.04**. Parent-GPU 81920 MiB is not usable allocation memory. All four cases have 20 warmup and 100 measured forwards, with exact repeated float32 outputs.

| Model | Batch | Mean wall ms/image | Mean CUDA ms/image | Images/s (wall) |
| --- | ---: | ---: | ---: | ---: |
| query_token | 1 | 14.650070 | 14.619177 | 68.259058 |
| query_token | 64 | 9.504706 | 9.504180 | 105.211039 |
| film_conv | 1 | 3.259919 | 3.242619 | 306.756087 |
| film_conv | 64 | 1.038261 | 1.037910 | 963.149022 |

Batch-64 values are batch latency divided by 64, not isolated single-image latency. FiLM is faster at both batch sizes on this allocation; E1 records query-token's higher image quality. No network/Cycles speedup is available yet.

[Four-case compact report](report/speed_network_971879.compact.reported.json), [statistics CSV](report/speed_network_971879.reported.csv), [review evidence](report/speed_network_971879.review.json). A read-only cluster export revalidated all **800** raw wall/event samples using the frozen timing checker, resolving the earlier truncated paste without rerunning inference. Locally, both query-token raw records (400 samples) and canonical case hashes match the compact export; all four summaries have consistent counts/units/throughput. All **four source hashes** and **33 locally available protected hashes** match. Full FiLM arrays and the original result/manifest bytes were not retrieved; their validation/hashes are user-reported. Cross-version population-std recomputation differs only by <=5.56e-17; original statistics are preserved in the evidence.

Artifacts: **42,851 bytes**. Reported original result SHA256: `71c129b69014b60ec7c4ca16536490d28990857d755bad85ce354545857148ec`; contract: `ecd432f0f00494fdd527a426a41ebcb1f4e9f71d689c5cdf1cffeba09c055cab`; manifest: `b88d0b1b29b40433554dbb7b5848029a758cc9b30936b52492b9b28122cb77e8`.

[Entry](cluster/benchmark_network.py), [runner](evaluation/speed_runner.py), [timing protocol](evaluation/speed.py). This substep measures the two fixed selected EMA networks at **128x128**, **batch 1 and batch 64**, on the same typed GPU allocation. This network-only job leaves `E7_complete=false`; the separate Cycles job 972256 below completes E7. Existing dataset chunk elapsed times include process/setup costs and are not isolated Cycles seconds/image. No Cycles renders or speedup claims in this substep.

Use **float32 eval/inference_mode, no autocast, TF32 off, deterministic algorithms and auto SDPA**, matching formal image-quality evaluation. Inputs are the frozen validation encodings **0-63** (batch 1 uses row 0), transferred to CUDA before timing; no target images, test/OOD inputs, image metrics or LPIPS weights are read. Each case has two untimed shape/range/repeatability forwards, **20 warmup forwards** and **100 separately synchronized timed forwards**. Fixed batches do not adapt on OOM.

Primary result: mean **synchronized wall ms/image**, including Python dispatch, event recording and synchronization overhead. Also report CUDA-event ms/image, batch ms, throughput, median/P05/P95/min/max/population standard deviation and every raw timing sample. Divide batch time by batch size exactly once. Model/checkpoint loading, encoding, input/output transfers, IO, metric calculations, lazy event initialization and warmup are outside measurement. Events are primed before warmup; each measured forward is synchronized before and after, following [PyTorch 2.7 CUDA timing guidance](https://docs.pytorch.org/docs/2.7/notes/cuda.html#asynchronous-execution). Keep all samples without filtering or selecting the fastest run.

[Tests](tests/test_speed.py): **11/11 local and reported cluster tests passed, zero skips**, covering units/throughput, quantiles, warmup exclusion, event priming, synchronization/clock order and invalid/corrupt timing records. Python 3.10 syntax and the non-Slurm guard passed; no local GPU benchmark is claimed. All 12 frozen E1 and four E6 source hashes are unchanged. No installation/download or training is needed.

Output: `outputs/speed/network_JOBID/` with a contract, four case JSON files (raw samples and summaries), combined summary and checksum manifest. Per-job record: `outputs/speed/network_result_JOBID.json`. Metadata should remain below 1 MiB; no prediction arrays are saved. Record actual usable GPU memory, device/MIG identity, driver inventory, runtime, selected EMA hashes and protected input/source hashes. Each job gets its own directory; partial results are preserved and never combined across allocations.

The locally prepared incremental ZIP contains **four new E7 files and two README files**, preserving their project-relative paths. Upload in **local Windows PowerShell**, one SCP authentication:

```powershell
cd "D:\NUS CS\Y3 S1\CP4281\assignments\as3"
scp .\.scratch_test\e7_network_upload.zip soc-cluster:/home/h/hongshan/cp4281/as3/
```

Reproduction in the **cluster Linux terminal**; job 971879 passed and record review is complete, no resubmission needed:

```bash
cd /home/h/hongshan/cp4281/as3
/usr/bin/python3 -m zipfile -e e7_network_upload.zip .
mkdir -p outputs/speed
sbatch --job-name=as3_speed --partition=gpu --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=8G --time=00:10:00 \
  --chdir=/home/h/hongshan/cp4281/as3 \
  --output=outputs/speed/network_%j.log \
  --wrap="env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /home/h/hongshan/miniconda3/envs/vipe/bin/python -B -s -u cluster/benchmark_network.py"
# After completion, replace JOBID with the submitted numeric ID:
cat /home/h/hongshan/cp4281/as3/outputs/speed/network_result_JOBID.json
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
# If failed, also read outputs/speed/network_JOBID.log.
```

Success: **PASS**, 11 tests without skips, four fixed model/batch cases with 100 finite positive wall and event samples each, correct timing summaries, repeatable float32 outputs, unchanged protected files and Slurm **COMPLETED / 0:0**. Job 971879 and its reviewed export meet these criteria. E7.1 is complete; `cycles_measured=false` and `E7_complete=false` are intentional for that record. E7.2 completed below; E4.1 ground truth and local visual review passed below.

### E7.2 Cycles speed (complete)

User-reported **PASS**, job **972256**, **xgph12**, Slurm **COMPLETED / 0:0**, **5 min 14 s**; **23/23 tests without skips**. E7 is complete. Same host, exact A100 MIG UUID, 42,144,366,592 usable bytes and driver as network job 971879. All 96 measurements and eight warmups completed; protected inputs were reported unchanged.

| Predictor (128x128) | Wall ms/image | Speedup vs direct 128px Cycles |
|---|---:|---:|
| Cycles | 1301.536714 | 1x |
| Query-token, batch 1 | 14.650070 | 88.84x |
| Query-token, batch 64 | 9.504706 | 136.94x |
| FiLM convolutional, batch 1 | 3.259919 | 399.25x |
| FiLM convolutional, batch 64 | 1.038261 | 1253.57x |

Cycles means: **1.301536714 s/image at 128px**, **4.550374798 s/image at 512px**, each from 48 calls across 16 scenes. Batch-64 numbers are batch time divided by 64, a throughput comparison. CUDA rendering includes **CPU OpenImageDenoise**, with two fixed CPU threads. Direct 128px renders differ from cached 512-to-128 targets; 512px speedups are a separate different-resolution reference.

Evidence: [reported result](report/speed_cycles_972256.reported.json), [review](report/speed_cycles_972256.review.json), [comparison CSV](report/speed_cycles_972256.reported.csv), [light-count CSV](report/speed_cycles_light_counts_972256.reported.csv). Local review matched all four new source hashes and 33 available prior protected files; verified hardware/checkpoint identities, counts, grouped means/variances/extrema and all eight speedup ratios. Raw per-render records and manifest bytes remain on the cluster; their coverage/reanalysis and unchanged remote inputs are reported by the matching supervisor. No new render, training, download or E4 work ran during review.

[Standard-Python supervisor](cluster/benchmark_cycles.py), [Blender worker](cluster/benchmark_cycles_worker.py), [protocol/analysis](evaluation/cycles_speed.py). Measure **direct 128x128 Cycles** for the primary comparison with E7.1 network outputs. Also measure **512x512** as a separate frozen-dataset production-cost reference. Direct 128px rendering is not identical to the 512-to-128 area-averaged targets; 512px ratios are explicitly labeled as a different-resolution reference. No E4 frames/video or new network forwards in this substep.

Select the **first four validation IDs of each light count within 0-63**: 16 fixed scenes, four each for counts 1/2/3/4. Hash all 64 original JSON records against the cache source index and confirm their packed float32 encodings match E7.1's exact input-pool digest. Reuse the frozen formal generator helpers, mesh and settings: **CUDA, 128 samples, adaptive threshold 0.01, denoising on**, persistent data disabled, two fixed CPU threads. Only resolution changes in a copied settings dictionary. Original PNG/JSON, config and rendering sources remain unchanged and are rehashed.

Per resolution: **four unmeasured warmups** (one per light count), then **three fixed shuffled passes over 16 scenes**, giving **48 measured renders** and 12 timings per light count. Total: **104 renders**, including eight warmups. Time the blocking `bpy.ops.render.render('EXEC_DEFAULT', write_still=False)` call: in-call scene sync/BVH/render/denoising included; process/scene setup, explicit record application/depsgraph update, warmup, PNG IO and downsampling excluded. Preparation is measured separately. No images are saved. See the [Blender render API](https://docs.blender.org/api/main/bpy.ops.render.html).

Use **xgph12**, the E7.1 host. Require exact `nvidia-smi` GPU/MIG inventory and driver agreement plus native CUDA **single-device count, MIG UUID and usable memory** checks before rendering; mismatches stop without CPU fallback. Record actual Blender/CUDA devices and settings. Analyze timings and speedups only **outside Blender**, in ordinary Python after the worker exits: `speedup = Cycles mean seconds/image * 1000 / network mean wall ms/image`. Reuse original E7.1 result SHA256; do not rerun networks or use dataset chunk wall time as rendering latency.

[Tests](tests/test_cycles_speed.py): **12 new + 11 existing timing tests = 23/23 local passes, zero skips**. Python 3.10 syntax and non-Slurm guard passed. No Blender process or render ran locally. Cluster passed all 23 before rendering; native-CUDA and Blender checks also passed. No downloads/installations. Output is JSON/CSV/logs only under `outputs/speed/cycles_JOBID/` (`request.json`, `raw.json`, `per_render.csv`, `summary.json`, `manifest.json`, `blender.log`) and `outputs/speed/cycles_result_JOBID.json`; expect metadata/logs only, not a new dataset. Each job is isolated; interrupted records are preserved without combining allocations or silently retrying renders.

Reproduction only; job 972256 is already complete and needs no rerun. Run in the **cluster Linux terminal**:

```bash
cd /home/h/hongshan/cp4281/as3
mkdir -p outputs/speed
sbatch --job-name=as3_cycles --partition=gpu --nodelist=xgph12 --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=16G --time=00:30:00 \
  --chdir=/home/h/hongshan/cp4281/as3 \
  --output=outputs/speed/cycles_%j.log \
  --wrap="env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /usr/bin/python3 -B -s -u cluster/benchmark_cycles.py"
# After completion, replace JOBID with the submitted numeric ID:
/usr/bin/python3 -B cluster/benchmark_cycles.py --show-result JOBID
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
# If failed: read outputs/speed/cycles_JOBID.log and outputs/speed/cycles_JOBID/blender.log.
```

Success: **PASS**, 23 tests without skips, matching E7.1 hardware/MIG, 48 valid measured renders per resolution, 16 scenes/four per light group, eight warmups, expected settings, unchanged originals/sources/network outputs, outside-Blender timing summaries and correctly labeled speedups, `E7_complete=true`, Slurm **COMPLETED / 0:0**. Job 972256 and the reviewed export meet these criteria. E7 is complete; no user command is needed to close E7. E4.1 ground truth and local visual review passed below.

### E4.1 orbit ground truth (complete)

User-reported **PASS**, job **973453**, **xgph14 / A100 MIG 3g.40gb**, Slurm **COMPLETED / 0:0**, **7 min 26 s**. Selected base: **test ID 1 (`00000001`)**, the first two-light record under the checked metadata prefix. All **96 frames** were newly rendered, fully visible and within the original training framing margin. All 96 RGB16 PNGs decoded outside Blender; uint8 image cache `(96,128,128,3)` and float32 inputs `(96,62)` passed. Supervisor **12/12** and standalone audit **41/41** tests passed without skips/failures/errors. Outputs total **95,654,960 bytes (91.22 MiB)**, including cache/logs/metadata.

[Reported result](report/orbit_ground_truth_973453.reported.json) and [local record review](report/orbit_ground_truth_973453.review.json). Four reported source hashes match local files; 24 prior E1/E6/E7 source hashes remain unchanged. Protocol, render/color settings, counts, cache shapes/dtypes/ranges and shared contract identity were checked. Raw assets/arrays and manifest bytes were not retrieved; their validation and unchanged remote inputs are reported by the matching worker/audit. This job elapsed time includes setup, PNG writes and cache checks; it does not replace isolated E7 latency measurements.

**Local visual review PASS:** user-approved copy [truth_preview.png](outputs/orbit_review/truth_preview.png), **159,026 bytes**, RGB **512x384**, SHA256 matches the cluster audit. All **12 panels** (frames 0,8,...,88; azimuths 0,30,...,330 degrees) were inspected: upright dragon, complete silhouettes, visible floor contact/shadows, no blank/corrupt panels or obvious framing issue. [Visual-review evidence](report/orbit_truth_visual_973453.local.json). This sampled static review does not establish continuity or absence of flicker across all 96 frames. E4.1 ground truth and E4.2 predictions/metrics are complete; plots/videos and local review are complete (975549), with playback confirmed by the user. Original stage results retain `E4_complete=false`; the final [local review](report/orbit_media_975549.local.json) records E4 completion.

This authorized substep prepares **ground truth only**: [orbit protocol](evaluation/orbit.py), [supervisor](cluster/render_orbit.py), [Blender worker](cluster/render_orbit_worker.py). Its original `E4_complete=false` records the ground-truth-only stage; E4.2/E4.3 completion is documented below.

| Setting | Fixed choice |
|---|---|
| Base scene | Lowest test ID with exactly two lights; verify the complete preceding metadata prefix against the original cache source hashes |
| Fixed illumination | Copy that JSON's two lights in order, ambient strength and roughness; do not resample |
| Camera | Radius 4.1, elevation 31 degrees, focal length 45 mm (training midpoints); height 2.111656107 and horizontal radius 3.514385933 |
| Orbit | 96 frames, azimuth `i * 3.75` degrees, i=0..95; no duplicate 360-degree closing frame; look at origin with zero roll |
| Render | Frozen generator/mesh/config, Blender 5.0.1 CUDA; 512x512 RGB16 PNG, 128 samples, threshold 0.01, denoising; two CPU threads |
| Ground-truth cache | Existing standalone Blender Python 3.11 / NumPy / OpenImageIO **outside Blender**; unchanged native RGB16 reader, exact area averaging, then one uint8 quantization |
| Destination | `outputs/orbit/e4_v1/`; original images, JSON, caches, models and frozen sources remain protected |

Check all 96 actual projected bounding boxes before the first render. Stop if any clips the image or lies behind the camera; do not silently adjust camera parameters. Record how many satisfy the stricter original training framing margin, separately from full visibility. Resume only hash-verified committed frames under an identical contract; preserve interrupted images separately. SSH disconnection does not stop the submitted job.

Outputs: per-frame `images/` and `metadata/`, frame commits, contract, job-specific Blender/audit logs, `cache128/images.npy` uint8 `(96,128,128,3)`, `cache128/inputs.npy` float32 `(96,62)`, audit and manifest. `truth_preview.png` is a 4-column x 3-row contact sheet of frames **0,8,...,88**, in row-major order, for the completed sampled visual review. Raw frames are intermediate assets, not submission files. Expect roughly 100-200 MB including metadata/logs/cache; the script requires 256 MiB filesystem headroom, which is not a personal-quota measurement. No package installation or external download.

Local validation: **12/12 orbit tests passed without skips** (selection, camera geometry/orientation, constant illumination, encoding/padding, PNG integrity and resume commits); Python 3.10 syntax and non-Slurm guard passed. Prior rendering, model and E1/E6/E7 sources are unchanged. Actual Blender framing, native decoding and cache checks passed on the cluster. Its standalone audit also passed the existing 15 encoding and 14 preprocessing tests: **41 tests total, zero skips**.

Reproduction only; job 973453 is already complete and needs no rerun. Use the deployed code in the **cluster Linux terminal**:

```bash
cd /home/h/hongshan/cp4281/as3
mkdir -p outputs/orbit
sbatch --job-name=as3_orbit --partition=gpu --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=16G --time=00:30:00 \
  --chdir=/home/h/hongshan/cp4281/as3 \
  --output=outputs/orbit/render_%j.log \
  --wrap="env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /usr/bin/python3 -B -s -u cluster/render_orbit.py"
# After completion, replace JOBID with the numeric submitted ID:
/usr/bin/python3 -B cluster/render_orbit.py --show-result JOBID
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
# On failure: inspect outputs/orbit/render_JOBID.log and
# outputs/orbit/e4_v1/{blender,audit}_JOBID.log.
```

Success: `PASS`, `ground_truth_complete=true`, all 96 cameras visible, 96 complete native RGB16 frames decoded outside Blender, expected cache shapes/dtypes, 12 supervisor and 41 standalone tests without skips, protected inputs unchanged and Slurm **COMPLETED / 0:0**. Job 973453 meets these rendering/native-audit criteria. The local preview review also passed; subsequent E4.2/E4.3 results and final media review passed below.

### E4.2 orbit predictions and metrics (complete)

User-reported **PASS**, job **975301**, **xgph12 / A100 MIG 3g.40gb**, Slurm **COMPLETED / 0:0**, **11 s**; **33/33 tests, zero skips/failures/errors**. Both models evaluated all **96 frames / 95 adjacent pairs**, with **26 fresh forward calls** including two exact-repeat batch controls. Checkpoint identities and ground-truth cache/contract hashes match E1/E4.1; protected inputs were reported unchanged. Prediction artifacts total **36.10 MiB**. This job elapsed time includes checks/loading/scoring and is not an E7 inference-latency measurement.

| Model | Mean frame PSNR (dB) | Frame PSNR range (dB) | Temporal error E_temp |
|---|---:|---:|---:|
| Query-token EMA 40000 | 39.260050 | 37.890537-41.967134 | 0.0039459310 |
| FiLM Conv EMA 22000 | 32.830981 | 30.699863-35.893678 | 0.0058781655 |

On this prescribed orbit, query-token has **6.429069 dB** higher mean PSNR and **32.87%** lower mean temporal error. These describe this fixed-light trajectory; video inspection remains necessary for visual continuity/flicker assessment. Per-frame/pair values and raw float32 predictions remain saved on the cluster.

Evidence: [reported result](report/orbit_predictions_975301.reported.json), [summary CSV](report/orbit_predictions_975301.reported.csv), [record review](report/orbit_predictions_975301.review.json). Four reported new source hashes and 28 prior source hashes match local files. Counts, protocol, runtime versions, identities and summary bounds/indices passed local review. Full arrays/manifest bytes were not retrieved; their rescoring and unchanged remote inputs are reported by the matching runner. No inference or rendering was repeated during review.

This authorized substep runs the **two existing validation-selected EMA models** on the shared 96-frame ground-truth cache. [Metric protocol](evaluation/orbit_prediction.py), [runner](evaluation/orbit_prediction_runner.py), [Slurm entry](cluster/evaluate_orbit.py). Query-token: **step 40000**; FiLM Conv: **step 22000**. Checkpoint hashes, training provenance, prior sources and the reviewed ground-truth contract/manifest/cache hashes must match before inference. Both models run sequentially in one GPU job; no training or checkpoint selection.

Use E1's **float32, batch 8, eval/inference_mode, no autocast, deterministic algorithms, TF32 off and auto SDPA**. Map cached uint8 truth to float32 using the existing `training.data.prepare_batch` on CUDA, preserving E1 normalization. Save predictions as float32 `(96,3,128,128)` without clipping/quantization; do not rerender, augment or reapply downsampling. Repeat the first batch once per fresh model and require exact outputs: **12 primary + 1 control forward per model**, **26 calls** for a fresh two-model run.

- Per-frame PSNR: unchanged E1 implementation; joint RGB float64 MSE, floor `1e-12`, cap 120 dB. Report the arithmetic mean of 96 frame PSNRs.
- Temporal error: cast the unquantized float32 prediction and target values to float64 **before** signed differencing; average `abs((p[t+1]-p[t])-(y[t+1]-y[t]))` over RGB pixels and **95 adjacent pairs**, from 0->1 to 94->95. No 95->0 closing pair.
- Save all 96 PSNRs and 95 pair errors as JSON/CSV per model, then re-score the saved prediction arrays and require matching results (1e-12 floating-point comparison tolerance; preserve original stored scores). Verify/reuse committed models on resubmission; preserve incomplete model outputs separately. Original orbit assets and E1/E6/E7 results remain unchanged.

Output: `outputs/orbit/e4_predictions_v1/{query_token,film_conv}/` contains `predictions.npy`, per-frame/per-pair JSON/CSV, summary and manifest; root contract/summary/manifest and per-job `outputs/orbit/prediction_result_JOBID.json`. Predictions total about **36 MiB** before small metadata; require **256 MiB** filesystem headroom for partial-result preservation (not a personal-quota check). This numerical-stage record retains `E4_complete=false`; subsequent media completion is recorded below.

Local checks: **12 passed, 6 skipped** because local NumPy/scikit-image are absent; no installation. Scalar tests cover identity, constant bias, signed changes, pixel means, the 95-pair denominator/no closing pair, row order and artifact integrity. Python 3.10 syntax and the non-Slurm guard passed; all **28 E1/E6/E7/E4.1 source hashes** remain unchanged. Cluster subsequently passed **33/33** tests without skips (15 existing metric/selection + 18 new orbit tests), including vectorized/reference agreement and float64-before-difference precision, before inference. Actual prediction/metric results are recorded above.

Reproduction only; job 975301 already passed and needs no rerun. Use the deployed code in the **cluster Linux terminal**:

```bash
cd /home/h/hongshan/cp4281/as3
mkdir -p outputs/orbit
sbatch --job-name=as3_orbit_eval --partition=gpu --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=16G --time=00:15:00 \
  --chdir=/home/h/hongshan/cp4281/as3 \
  --output=outputs/orbit/prediction_%j.log \
  --wrap="env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /home/h/hongshan/miniconda3/envs/vipe/bin/python -B -s -u cluster/evaluate_orbit.py"
# After completion, replace JOBID with the submitted numeric ID:
/usr/bin/python3 -B cluster/evaluate_orbit.py --show-result JOBID
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
# If failed, read outputs/orbit/prediction_JOBID.log.
```

Success: **PASS**, `numerical_evaluation_complete=true`, **33 tests without skips**, both fixed EMA models each scoring the same 96 frames/95 pairs, first-batch exact repeats, saved predictions reproducing metrics, protected inputs unchanged, Slurm **COMPLETED / 0:0**. Job 975301 and its reviewed export meet these criteria. E4.2 is complete; the subsequent E4.3 export/review passed below. No numerical evaluation rerun is needed.

### E4.3 orbit plot and videos (complete)

**Generation and automated checks PASS (975549):** Slurm **COMPLETED / 0:0**, CPU node `xcnf8`, **40 seconds**, **22 tests without skips**. Both MP4s fully decoded as **96 frames / 12 fps / 8 s / 1152x512**; all timestamps passed. Both lossless masters matched all 96 source RGB frames exactly. Original E4.2 scores/checkpoints and protected inputs were preserved; no model forwards or rendering. [Reported result](report/orbit_media_975549.reported.json), [automated result review](report/orbit_media_975549.review.json). **E4 complete:** local integrity, full decode and static visual review passed, and the user confirmed both 8-second clips play completely without obvious abnormalities. [Final local review](report/orbit_media_975549.local.json).

Exports use saved E4.2 predictions/scores through [media helpers](evaluation/orbit_media.py) and the [CPU Slurm entry](cluster/make_orbit_media.py). The exporter verifies job 975301, original model manifests, ground-truth hashes and every saved frame/pair score, including agreement between existing CSVs and JSON. It does not import torch/Blender, load models, infer predictions or recompute image metrics.

| Artifact | Specification |
|---|---|
| Submission videos | `query_token_orbit.mp4`, `film_conv_orbit.mp4`; 96 frames, **12 fps / 8 s** each; H.264 High, CRF 16, YUV420p, faststart |
| Video panels | Truth / prediction / absolute error x4 clipped to [0,1]; native 128x128 panels at **3x nearest display zoom**; labeled 1152x512 canvas |
| Frame labels | Model/EMA, mean PSNR, E_temp; frame index, azimuth and original per-frame PSNR |
| Lossless verification masters | FFV1 RGB/BGR0 MKV retained on cluster; all **96 decoded frames must exactly match source RGB bytes** |
| Timing/codec checks | Check all 96 PTS values, frame count, dimensions, 12 fps, 8 s and full decode for both formats; no interpolation or repeated closing frame |
| PSNR plot | `orbit_psnr.png` (1800x1000) and vector SVG; both original 96-point curves, common axes, azimuth labels and E_temp annotation; no smoothing |
| Review artifacts | Per-model 12-view triptych contact sheet, decoded MP4 frames 0/48/95, all 192 PSNR / 190 pair-error rows, codec checks and manifests |

Reuse frozen E3 `native_triptych` for display quantization/error gain. RGB composition has no new color transform. MP4 delivery uses an explicit full-RGB -> limited-range BT.709 matrix conversion and BT.709 primaries / sRGB transfer tags; lossless masters preserve the source RGB exactly. MP4 RGB-difference statistics measure **video compression**, not model accuracy. See [FFmpeg timestamp modes](https://ffmpeg.org/ffmpeg.html#Advanced-options), [scale/setparams](https://ffmpeg.org/ffmpeg-filters.html#setparams-1) and the [FFV1 specification](https://github.com/FFmpeg/FFV1/blob/master/ffv1.md).

Used existing `vipe` NumPy 2.1.2 / Pillow 11.0.0 / matplotlib 3.9.0 and system FFmpeg/ffprobe 6.1.1. **CPU only**, Slurm `normal`, two cores / 8 GiB. Outputs: `outputs/orbit/e4_media_975549/`, **31,544,515 bytes**. The exporter requires **512 MiB filesystem headroom** (not a personal-quota measurement). No new external download or installation.

Local preparation: **18 passes / 4 dependency skips**, Python 3.10 syntax/Slurm guard and 35 prior source hashes checked. The existing local FFmpeg/ffprobe also passed a synthetic-only 96-frame codec fixture. Actual cluster export passed **22/22 tests without skips**. Result review matched all three exporter source hashes and 31 prior experiment source hashes present in the selected reported records. Remote pixel/timestamp checks are exporter-reported until review files are copied locally.

Reproduction in the **cluster Linux terminal** (already completed; no resubmission needed):

```bash
cd /home/h/hongshan/cp4281/as3
mkdir -p outputs/orbit
sbatch --job-name=as3_orbit_media --partition=normal --cpus-per-task=2 \
  --mem=8G --time=00:15:00 --chdir=/home/h/hongshan/cp4281/as3 \
  --output=outputs/orbit/media_%j.log \
  --wrap="env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /home/h/hongshan/miniconda3/envs/vipe/bin/python -B -s -u cluster/make_orbit_media.py"
# After completion, replace JOBID with the numeric submitted ID:
/usr/bin/python3 -B cluster/make_orbit_media.py --show-result JOBID
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
# If failed, read outputs/orbit/media_JOBID.log and job-directory encoder logs.
```

Job 975549 meets the automated success criteria above. The **19-member review bundle** contains both MP4s, PSNR PNG/SVG, contact sheets, decoded frames and score/codec records; lossless masters remain remote. Remote path: `/home/h/hongshan/cp4281/as3/outputs/orbit/e4_media_975549/review_bundle.zip`. Size **6,698,762 bytes (6.39 MiB)**; SHA256 `98d38f18978d0af1c4aff9f57cca5d91b5eb60f386b13a6ec1d0f08fc071ad89`. **User-approved local transfer completed; bundle and all payload hashes verified.** Local destination: `outputs/orbit_review/e4_media_975549/review_bundle.zip`. Original exporter records retain `E4_complete=false` / `visual_review_complete=false` as generation-time state; the separate final local review records both as true. Final report assembly is a later step.

Completed transfer, for reproduction in **local Windows PowerShell** (one SCP authentication; no repeat needed):

```powershell
cd "D:\NUS CS\Y3 S1\CP4281\assignments\as3"
New-Item -ItemType Directory -Force -Path .\outputs\orbit_review\e4_media_975549 | Out-Null
scp soc-cluster:/home/h/hongshan/cp4281/as3/outputs/orbit/e4_media_975549/review_bundle.zip .\outputs\orbit_review\e4_media_975549\review_bundle.zip
```

**Local review PASS:** [evidence](report/orbit_media_975549.local.json). ZIP size/SHA256/CRC, 19 safe members, pinned review manifest and all 18 payload hashes match. Existing local FFmpeg 9.0.1 fully decoded both MP4s: 96 frames each, matching all **192 cluster RGB frame hashes**, including six supplied PNG keyframes. Frame counts, rates, duration, PTS and color tags passed. Recomputed **192 PSNR / 190 adjacent-pair CSV rows** reproduce both original model summaries. Inspected the PSNR plot, both 12-view contact sheets and decoded frames 0/48/95: legible labels, upright/framed content, no blank/corrupt sampled panels. Query-token has smaller visible detail/silhouette and floor/shadow errors than FiLM at the fixed error gain. These are sampled still observations; they do not establish absence of perceptible flicker. The user confirmed both clips played completely without obvious abnormalities. Playback evidence is user-reported; the agent performed static inspection and full decoding. No inference/export rerun or installation.

To reopen the reviewed videos in **local Windows PowerShell** (playback already confirmed):

```powershell
Invoke-Item .\outputs\orbit_review\e4_media_975549\query_token_orbit.mp4
Invoke-Item .\outputs\orbit_review\e4_media_975549\film_conv_orbit.mp4
```

### Training environment inspection

User-reported login inventory (2026-10-16), `/usr/bin/python3` on `xlogin2`:

| Check | Result |
|---|---|
| Python / pip | 3.12.3 / 24.0; no active venv or conda environment reported |
| Environment tools | `venv` and `ensurepip` modules discoverable; conda, mamba, micromamba and uv absent from PATH; environment creation not tested |
| Detected distributions | NumPy 1.26.4, Pillow 10.2.0, SciPy 1.11.4, Matplotlib 3.6.3 |
| Distributions not detected | torch, torchvision, lpips, OpenImageIO, OpenCV, imageio, scikit-image, tqdm |
| CUDA / video tools | `/usr/bin/nvcc` and `/usr/bin/ffmpeg` found; nvidia-smi absent from login PATH; login nvcc version not measured |
| Existing VGG cache | No `vgg*.pth` files in the checked default `~/.cache/torch/hub/checkpoints` directory |
| Storage | Initial inventory: shared `/home` filesystem 8.9 TB available, 95% used; later `quota -s` returned `no limited resources used` before the approved VGG download |

User-reported compute probe and Slurm accounting, job **957262** (2026-10-16):

| Check | Result |
|---|---|
| Allocation | `gpu`, `gpu:a100-40:1`; node `xgph13`; `CUDA_VISIBLE_DEVICES=0` |
| GPU / driver | NVIDIA A100 80GB PCIe parent GPU; allocated MIG profile `3g.40gb`; driver 580.178.04. The reported 81920 MiB is parent memory, not the allocation's usable memory |
| Python / dependencies | `/usr/bin/python3` 3.12.3, pip 24.0; detected/missing distribution versions match the login inventory; no active venv/conda reported |
| Tools | nvidia-smi and ffmpeg found; nvcc absent from compute PATH; conda/mamba/micromamba/uv absent from PATH |
| Probe outcome | `ModuleNotFoundError: No module named 'torch'`; Slurm `FAILED`, exit `1:0`, elapsed 1 s; CUDA arithmetic was not reached |
| Evidence | `outputs/training_env/gpu_957262.log` and user-pasted `sacct -j 957262` output; not independently retrieved |

This initial default-Python inspection established a missing dependency, not a failed CUDA computation. Later checks below identified an existing working `vipe` runtime, so installing PyTorch into the default Python is unnecessary. Later quota output is recorded with the approved download below; any further downloads/installations require separate consent.

[Probe](cluster/check_training_env.py): standard-library inventory on the login node, then existing PyTorch/CUDA and dependency import checks in a short typed GPU allocation. No model/weight loading, rendering, data modification or installation. Missing packages are diagnostic findings, not permission to install.

Upload only the new probe from **local Windows PowerShell**:

```powershell
scp .\cluster\check_training_env.py soc-cluster:/home/h/hongshan/cp4281/as3/cluster/
```

Run in the **cluster Linux terminal** (current/default Python; other discovered environments can be inspected after reviewing results):

```bash
cd /home/h/hongshan/cp4281/as3
mkdir -p outputs/training_env
command -v python3
# If python3 is absent, stop and report the output.
CP4281_PYTHON="$(command -v python3)"
"$CP4281_PYTHON" -B cluster/check_training_env.py 2>&1 | tee "outputs/training_env/login_$(date +%Y%m%d_%H%M%S).log"
sbatch --job-name=as3_env --partition=gpu --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=8G --time=00:05:00 \
  --chdir=/home/h/hongshan/cp4281/as3 \
  --output=outputs/training_env/gpu_%j.log \
  --wrap="\"$CP4281_PYTHON\" -B -u cluster/check_training_env.py --gpu"
squeue -u "$USER" -n as3_env
# After the job finishes, replace JOBID with the submitted numeric job ID:
cat outputs/training_env/gpu_JOBID.log
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
```

These commands reproduce the inspection; no rerun is currently needed. Python >=3.10, PyTorch 2.x with working CUDA, and compatible dependencies are training readiness checks, not assumed results. A missing local CUDA toolkit alone does not determine whether PyTorch CUDA works. A CUDA pass would not establish full training readiness or the safety of 16-bit image decoding.

### Existing-environment reuse inspection (complete)

The initial probe inspected PATH and `/usr/bin/python3`, not every existing environment. User-reported home scan, conda registry and candidate package metadata (2026-10-16) establish the following inventory; Miniconda exists but is not on the current PATH. Metadata was read from the user's pasted attachment, not independently retrieved from the cluster. Listed training distributions resolve inside their corresponding environment prefixes.

| Candidate | Cluster prefix |
|---|---|
| Miniconda base | `/home/h/hongshan/miniconda3` |
| lingbot-env | `/home/h/hongshan/miniconda3/envs/lingbot-env` |
| vipe | `/home/h/hongshan/miniconda3/envs/vipe` |
| trellis2 | `/home/h/hongshan/cp4281-as2/envs/trellis2` |
| hf-download-env | `/home/h/hongshan/cp4281-as2/tools/hf-download-env` |

| Candidate | Python | torch / torchvision | LPIPS | Other findings |
|---|---|---|---|---|
| vipe (preferred) | 3.10.20 | 2.7.0+cu128 / 0.22.0+cu128 | 0.1.4 | NumPy 2.1.2, SciPy 1.15.1, Pillow 11.0.0, Matplotlib 3.9.0, tqdm 4.66.5; CUDA arithmetic and core imports passed |
| trellis2 (backup) | 3.10.21 | 2.6.0+cu124 / 0.21.0+cu124 | 0.1.4 | NumPy 2.2.6, SciPy 1.15.3, Pillow 12.3.0, tqdm 4.70.1; Matplotlib absent |
| lingbot-env | 3.10.20 | 2.9.0+cu128 / 0.24.0+cu128 | Absent | NumPy 1.26.4, SciPy 1.15.3, Pillow 12.2.0, tqdm 4.68.3; Matplotlib absent |
| base / hf-download-env | 3.13.13 | Absent / absent | Absent | No NumPy/SciPy/Pillow/Matplotlib detected; poor candidates for direct training reuse |

OpenImageIO is absent from all five candidates; the already verified standalone Blender Python remains the proposed preprocessing interpreter. NumPy 2.1.2 interoperability passed in `vipe`, so no downgrade is needed. User-site imports were enabled in the conda candidates; use `-s` to exclude user-site additions, as in the passing probes.

Read package metadata using each exact interpreter in the **cluster Linux terminal**; no activation, package imports, weights or environment changes:

```bash
cd /home/h/hongshan/cp4281/as3
for prefix in "$HOME/miniconda3" \
  "$HOME/miniconda3/envs/lingbot-env" "$HOME/miniconda3/envs/vipe" \
  "$HOME/cp4281-as2/envs/trellis2" "$HOME/cp4281-as2/tools/hf-download-env"; do
  printf '\nCANDIDATE: %s\n' "$prefix"
  if [ ! -x "$prefix/bin/python" ]; then
    printf 'Interpreter missing or not executable\n'
    continue
  fi
  "$prefix/bin/python" -B - <<'PY'
import importlib.metadata as md
import json, site, sys
result = dict(executable=sys.executable, python=sys.version, prefix=sys.prefix,
              user_site_enabled=site.ENABLE_USER_SITE, packages={})
for name in ("pip", "torch", "torchvision", "lpips", "numpy", "scipy", "Pillow",
             "matplotlib", "tqdm", "OpenImageIO"):
    try:
        dist = md.distribution(name)
        result["packages"][name] = dict(version=dist.version, location=str(dist.locate_file("")))
    except md.PackageNotFoundError:
        result["packages"][name] = None
print(json.dumps(result, indent=2))
PY
done 2>&1 | tee "outputs/training_env/existing_$(date +%Y%m%d_%H%M%S).log"
```

User-reported `vipe` GPU probe **957726** on `xgph13`: Slurm `COMPLETED`, exit `0:0`, elapsed 18 s; CUDA 12.8, cuDNN 90701, one A100 MIG `3g.40gb`, **42,144,366,592 bytes (39.25 GiB)** visible to PyTorch, compute capability 8.0, BF16 supported. Float32 matrix multiply/backward and NumPy/torchvision/LPIPS imports passed, using packages inside `vipe`. OpenImageIO import failed as expected; use the standalone preprocessing interpreter. No weights loaded or training started. Default `~/.cache/torch/hub/checkpoints` contained no `vgg*.pth`; other weight locations remain unchecked. Evidence: `outputs/training_env/vipe_gpu_957726.log` and user-pasted accounting output, not independently retrieved.

Reproduce the `vipe` inspection without activation or modification in the **cluster Linux terminal** (GPU probe already passed; no rerun needed):

```bash
cd /home/h/hongshan/cp4281/as3
/home/h/hongshan/miniconda3/envs/vipe/bin/python -B -s -m pip check 2>&1 \
  | tee outputs/training_env/vipe_pip_check.log
sbatch --job-name=as3_vipe_env --partition=gpu --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=8G --time=00:05:00 \
  --chdir=/home/h/hongshan/cp4281/as3 \
  --output=outputs/training_env/vipe_gpu_%j.log \
  --wrap="/home/h/hongshan/miniconda3/envs/vipe/bin/python -B -s -u cluster/check_training_env.py --gpu"
# After completion, replace JOBID with the submitted numeric job ID:
cat outputs/training_env/vipe_gpu_JOBID.log
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
```

User-reported pip check: **`No broken requirements found.`** A supplemental NumPy/tensor test on login **`xlogin1`** failed at `import torch` with **`ImportError: libtorch_cuda.so: failed to map segment from shared object`**. No tensor conversion ran there. The cause remains undiagnosed; no packages, library paths or process limits were changed.

The compute-node retry **959584** on **`xgph11`** passed both the NumPy/Torch CPU bridge and NumPy/Torch CUDA round trip. Slurm: **`COMPLETED`, exit `0:0`, elapsed 9 s**; compute virtual-memory limit reported `unlimited`. The login limit was not supplied, so no causal comparison is claimed. Evidence: user-pasted `outputs/training_env/vipe_bridge_959584.log` and Slurm accounting output, not independently retrieved. This completes basic reuse checks; no further rerun is needed.

Reproduce the interoperability check in the **cluster Linux terminal**:

```bash
cd /home/h/hongshan/cp4281/as3
# Read the current login-shell limit; no argument means no limit change.
ulimit -v
sbatch --job-name=as3_vipe_bridge --partition=gpu --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=8G --time=00:05:00 \
  --chdir=/home/h/hongshan/cp4281/as3 \
  --output=outputs/training_env/vipe_bridge_%j.log <<'SBATCH'
#!/usr/bin/env bash
set -euo pipefail
hostname
ulimit -v
/home/h/hongshan/miniconda3/envs/vipe/bin/python -B -s -u - <<'PY'
import numpy as np
import torch
values = np.arange(12, dtype=np.float32).reshape(3, 4)
tensor = torch.from_numpy(values)
assert np.array_equal(tensor.numpy(), values)
print("NumPy/Torch CPU bridge: PASS")
assert torch.cuda.is_available()
assert np.array_equal(tensor.to("cuda").cpu().numpy(), values)
print("NumPy/Torch CUDA round trip: PASS")
PY
SBATCH
# After completion, replace JOBID with the submitted numeric job ID:
cat outputs/training_env/vipe_bridge_JOBID.log
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
```

These initial reuse probes did not instantiate LPIPS/VGG; the later offline loss check below passed. Reuse `vipe` without installing, upgrading or removing its packages. The separately approved backbone download is recorded below; no additional downloads are authorized. No training has run. The environment discovery scan was bounded to home depth 7 with common large data/cache directories pruned; it does not rule out other user-specified locations.

### Existing VGG-weight discovery (complete within search bounds)

The [torchvision 0.22 source](https://github.com/pytorch/vision/blob/v0.22.0/torchvision/models/vgg.py) identifies `vgg16-397923af.pth` as VGG16 ImageNet V1 (about 553 MB). Its expected SHA-256 prefix is `397923af`. The [LPIPS implementation](https://github.com/richzhang/PerceptualSimilarity/blob/master/lpips/lpips.py) additionally loads a separate small calibration file, `lpips/weights/v0.1/vgg.pth`; that file alone is not the pretrained VGG backbone.

User-reported search result (2026-10-16): the calibration file at `/home/h/hongshan/miniconda3/envs/vipe/lib/python3.10/site-packages/lpips/weights/v0.1/vgg.pth` is **7,289 bytes**, SHA-256 **`a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868`**. No additional VGG checkpoint candidates were printed by the bounded home scan below. Evidence: user-pasted output; remote log `outputs/training_env/vgg_weight_inventory.log`, not independently retrieved. No checkpoints were loaded, copied or downloaded.

Run in the **cluster Linux terminal**. This only lists/reads/hashes files; it does not import torch, load checkpoints, copy files or download anything:

```bash
cd /home/h/hongshan/cp4281/as3
{
  stat -Lc 'bytes=%s path=%n' \
    /home/h/hongshan/miniconda3/envs/vipe/lib/python3.10/site-packages/lpips/weights/v0.1/vgg.pth
  sha256sum \
    /home/h/hongshan/miniconda3/envs/vipe/lib/python3.10/site-packages/lpips/weights/v0.1/vgg.pth
  find "$HOME" -maxdepth 10 \
    -type d \( -name .git -o -name node_modules -o -name pkgs -o -name site-packages \
      -o -path "$HOME/cp4281/as3/data/final" \) -prune -o \
    \( -type f -o -type l \) \
    \( -iname '*vgg*.pth' -o -iname '*vgg*.pt' -o -iname '*vgg*.ckpt' \
      -o -iname '*vgg*.safetensors' \) \
    -print -exec stat -Lc 'bytes=%s' {} \; -exec sha256sum -- {} \;
} 2>&1 | tee outputs/training_env/vgg_weight_inventory.log
```

The search does not descend into directory symlinks and cannot rule out deeper, renamed, site-package-embedded or external-storage weights. No matches means only that this bounded search found none. The user subsequently approved the official-backbone download below; the later offline LPIPS-VGG check passed.

### Official VGG16 download (complete)

The user explicitly approved downloading only this additional weight file for standard pretrained LPIPS-VGG on 2026-10-16:

| Item | Verified user-reported result |
|---|---|
| Official source | `https://download.pytorch.org/models/vgg16-397923af.pth`, as specified in torchvision 0.22 |
| Size | **553,433,881 bytes**, about 553 MB / 528 MiB |
| Cluster destination | `/home/h/hongshan/cp4281/as3/.cache-training/torch/hub/checkpoints/vgg16-397923af.pth` |
| Cache setting for later compute jobs | `TORCH_HOME=/home/h/hongshan/cp4281/as3/.cache-training/torch` |
| SHA-256 | `397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0`; expected official prefix `397923af` passed |
| Verification record | `outputs/training_env/vgg16_download.json`; status `download_verified`; UTC `2026-10-16T14:12:37.584375+00:00` |
| Storage / execution | `/usr/bin/python3` on login `xlogin1`; preceding `quota -s` returned `no limited resources used` (not a numeric free-space measurement) |
| Scope | Official source and response URL match; `checkpoint_loaded=false`, `training_started=false`; no package changes |

[Download helper](cluster/fetch_vgg16.py) makes no network request or file write without `--download-approved`. It streams to a separate `.part` file and publishes the final filename only after response-size/prefix checks; existing mismatching files are preserved. It neither installs packages nor loads checkpoints. The official filename supplies only a hash prefix, not an independently verified full SHA-256. Syntax and the no-approval guard passed locally. The user executed the approved download and supplied its final JSON; the remote file/record were not independently retrieved by the agent. The later offline check rehashed both files and successfully loaded LPIPS-VGG.

Reproduction only; the download is already complete and no rerun is needed. Upload the helper from **local Windows PowerShell** if recreating the environment:

```powershell
scp .\cluster\fetch_vgg16.py soc-cluster:/home/h/hongshan/cp4281/as3/cluster/
```

Then use the **cluster Linux login terminal**; no GPU allocation or environment activation is required:

```bash
cd /home/h/hongshan/cp4281/as3
if command -v quota >/dev/null 2>&1; then
  quota -s
fi
# Ensure at least 1 GiB personal storage headroom before downloading.
# The helper checks filesystem free space; that does not measure personal quota.
/usr/bin/python3 -B -u cluster/fetch_vgg16.py --download-approved
```

The supplied result met the download success criteria: `download_verified`, the approved project-local path and expected hash prefix, with no checkpoint loading or training. An already valid target instead returns `existing_file_prefix_verified` without a new network request. Interrupted downloads retain their partial file for review.

### Offline LPIPS-VGG verification (passed)

[Probe](cluster/check_lpips_offline.py): recheck both full recorded weight hashes, set project-local `TORCH_HOME`, block Python URL/DNS/connect/sendto and download entry points, then load standard pretrained LPIPS-VGG v0.1. Freeze all loss parameters in eval mode. Use one pair of synthetic 128x128 float32 RGB images: check identity distance <=1e-6, finite positive different-image distance, repeated-forward consistency, finite nonzero LPIPS input gradient, and backward through `L1 + 0.15*LPIPS` with correct [0,1]/[-1,1] scaling. No dataset access, optimizer or parameter update; this is not a training or model-memory benchmark.

User-reported result: **PASS**, job **960313**, node **`xgpg3`**, Slurm **`COMPLETED`, exit `0:0`, elapsed 22 s**, UTC `2026-10-16T15:53:52.416077+00:00`. The device reported **NVIDIA A100-PCIE-40GB**, 42,404,806,656 bytes visible; do not label this job as the earlier MIG allocation. Both full weight hashes matched their recorded values. Evidence: `outputs/training_env/lpips_offline_960313.json`, job log and user-pasted accounting output; not independently retrieved.

| Synthetic check | Observed result |
|---|---|
| Shape / dtype | 1x3x128x128 / float32 |
| Identical / different-image LPIPS | 0.0 / 0.3640559911727905 |
| L1 / combined loss | 0.33356422185897827 / 0.38817262649536133 |
| Max absolute LPIPS / combined input gradient | 0.005452032200992107 / 0.0008381919469684362; finite and nonzero |
| Repeat consistency / frozen loss parameters | Passed / passed |
| Blocked network attempts / parameter updates | 0 / 0; no optimizer or training |

These numbers validate the synthetic probe only; they are not dataset evaluation results. Peak allocated CUDA memory was 141,028,864 bytes for this loss-only probe and does not establish neural-renderer batch-size feasibility. No rerun is needed. Reproduce by uploading from **local Windows PowerShell**:

```powershell
scp .\cluster\check_lpips_offline.py soc-cluster:/home/h/hongshan/cp4281/as3/cluster/
```

Submit in the **cluster Linux terminal** using existing `vipe` and the verified GPU type:

```bash
cd /home/h/hongshan/cp4281/as3
sbatch --job-name=as3_lpips --partition=gpu --gres=gpu:a100-40:1 \
  --cpus-per-task=2 --mem=8G --time=00:05:00 \
  --chdir=/home/h/hongshan/cp4281/as3 \
  --output=outputs/training_env/lpips_offline_%j.log \
  --wrap="/home/h/hongshan/miniconda3/envs/vipe/bin/python -B -s -u cluster/check_lpips_offline.py"
# After completion, replace JOBID with the submitted numeric job ID:
cat outputs/training_env/lpips_offline_JOBID.json
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
# If failed, also inspect outputs/training_env/lpips_offline_JOBID.log.
```

The supplied result meets all success criteria: `PASS`, no blocked network attempts, frozen loss parameters and Slurm exit `0:0`. Local checks covered syntax and guards; the user-run Slurm job supplied actual loading/CUDA results. Missing/mismatching files fail before model loading; no network retrieval fallback is permitted. No additional download, package installation or neural-renderer training is authorized by this completed probe.

The unused [new-environment proposal](requirements/train-cu126.txt) remains on hold; it is not a lockfile for the validated `vipe` environment and must not be used to overwrite it. No new Python environment or core-library installation is currently needed.

## Optional tasks

Not started. No optional improvement is claimed.

## Submission

**Deadline:** October 19, 2026, 23:59, according to the assignment.

**Requirement audit (2026-10-19): experiments/media complete; final submission not ready.** [Full checklist and evidence](report/submission_readiness.md). All mandatory Part 1 experiments, both training runs and E1-E7 are covered; no additional mandatory training/rendering was identified. The complete report has not been written/assembled; the existing E3 comparison PDFs are supporting figures.

| Deliverable | Current readiness |
|---|---|
| Part 1 report: sampler/range rationale, dataset statistics/distributions, calibration history, five re-render PSNRs | Evidence ready; final report text/tables/figures pending |
| Part 2 report: model 2 architecture/rationale, both training settings/processes, E1-E7 comparison | Evidence ready; final report text/tables/figures pending |
| E4 videos for both models | Complete; local hash/decode/static review and user-confirmed playback passed |
| Orbit per-frame PSNR plot and E_temp in report | Plot and values ready; report insertion pending |
| Final files / actual submission | Not assembled or confirmed uploaded |

Ready videos: [query-token](outputs/orbit_review/e4_media_975549/query_token_orbit.mp4), [FiLM](outputs/orbit_review/e4_media_975549/film_conv_orbit.mp4); [orbit plot](outputs/orbit_review/e4_media_975549/orbit_psnr.png). Each video has 96 frames with ground truth, prediction and absolute error x4.

Submit the complete report and both videos; do not submit dataset images. The handout does not request code/checkpoint uploads or specify report format, page limit or ZIP layout. Optional tasks remain unclaimed and are not a mandatory gap. Final report assembly and delivery organization await the next authorized step.
