# Assignment 3 — A Neural Renderer for One Scene

This README records project progress, decisions, and verification results. See [assignment3.md](assignment3.md) for the specification. Submission deadline: October 19, 2026, at 23:59, subject to the course instructions.

## Current status and immediate next action

Steps 1–4 and Part 1 data generation and verification are complete as of October 16. Final calibration passed on 200 full-quality images. All 12,500 formal PNG/JSON pairs were decoded and checked remotely; all five JSON re-renders exceed 115 dB with originals unchanged. The derived statistics and provenance are now copied into `outputs/smoke_review/dataset_stats/`. Local consistency checks and visual review of all eight preview sheets passed. The completion record is [review_result.json](outputs/smoke_review/dataset_stats/review_result.json), and the concise dataset report is [dataset_report.md](outputs/smoke_review/dataset_stats/dataset_report.md).

Wait for the user's next-step instruction before step 5: Part 2 input encoding and 128×128 cache preparation. No training environment installation, training cache, or model training has begun. The final assignment report, E1–E7 results, and orbit video still need to be produced after Part 2.

The user has selected cluster rendering and training and created `/home/h/hongshan/cp4281/as3`. The cluster runs Ubuntu 24.04.5 LTS on x86_64 with glibc 2.39. Slurm and Python are on PATH; Blender and the environment-module command are not. The quota query did not provide a numeric personal storage allowance.

Both approved archives have been downloaded and extracted. The user reported `blender-5.0.1-linux-x64.tar.xz: OK` and successful download of the 11,197,764-byte dragon archive. `assets/dragon_recon/dragon_vrip.ply` exists and is approximately 33 MB. `blender --version` crashed on login node `xlogin1`, but succeeded on compute node `xgpe6`. The reason for the login-node crash remains unknown. A generic GPU allocation on `xgpe6` reported no NVIDIA devices.

The explicit `gpu:a100-40:1` check succeeded on `xgph13`: NVIDIA driver 580.178.04, physical A100 80GB PCIe, and an allocated `NVIDIA A100 80GB PCIe MIG 3g.40gb` instance with approximately 40 GB usable GPU memory. Blender 5.0.1 (build hash `a3db93c5b259`) detected this instance as both CUDA and OptiX. The five-image smoke test subsequently completed CUDA rendering. A HIPEW warning did not prevent detection. Full-quality rendering speed is not yet measured. Use Slurm compute jobs with the tested typed GPU request. See [cluster/check_cuda.sh](cluster/check_cuda.sh) and the [official Slurm GRES documentation](https://slurm.schedmd.com/gres.html).

Completed upload procedure: transfer `generate.py`, `sampler.py`, `scene_config.json`, `README.md`, and the `cluster/` helper directory from the local workspace to the remote project. The command was supplied for the user's local Windows PowerShell, where the SSH alias is configured:

```powershell
cd 'D:\NUS CS\Y3 S1\CP4281\assignments\as3'
scp -r generate.py sampler.py scene_config.json README.md cluster soc-cluster:/home/h/hongshan/cp4281/as3/
```

The user confirmed file presence using this cluster Linux command. The listing reported approximately 15 KB for the generator, 5.1 KB for the sampler, 1.3 KB for the config, and 620 bytes for the smoke-test script:

```bash
cd /home/h/hongshan/cp4281/as3
ls -lh generate.py sampler.py scene_config.json cluster/smoke_test.sh
```

The five-image smoke test using [cluster/smoke_test.sh](cluster/smoke_test.sh) completed, according to the user's render log. It uses CUDA, 64×64 resolution, four samples, and no denoising. Output locations are `data/smoke/pilot/images/`, `data/smoke/pilot/metadata/`, and `outputs/smoke/render.log`. The completed command was:

```bash
cd /home/h/hongshan/cp4281/as3
bash cluster/smoke_test.sh
```

The final log reported five completed samples, Blender 5.0.1, successful PLY import, and normal exit. Local file inspection confirmed five images and five JSON files. This established program execution, but the visual review identified a floor-placement defect; these initial images are not valid dataset samples.

The user approved copying the five generated PNGs and their JSON records from `data/smoke/pilot/` on the cluster to `outputs/smoke_review/` in the local workspace. The receiving directory has been created. The purpose is to inspect dragon orientation, floor, framing, image format, and metadata before full-quality pilots. Run this from the user's local Windows PowerShell:

```powershell
cd 'D:\NUS CS\Y3 S1\CP4281\assignments\as3'
scp -r soc-cluster:/home/h/hongshan/cp4281/as3/data/smoke/pilot outputs/smoke_review/
```

The copy completed into `outputs/smoke_review/pilot/images/` and `outputs/smoke_review/pilot/metadata/`. Inspection artifacts are [the contact sheet](outputs/smoke_review/contact_sheet.png) and [file checks](outputs/smoke_review/file_checks.json). No external resource or package download was involved.

The assistant currently cannot connect using the user's local SSH alias, so remote checks are being performed through commands run by the user. Agree on project and data locations after checking quota and software availability. `Select-String` is a Windows PowerShell command and should not be run in the cluster's Linux shell.

The earlier decision to defer the mesh download was superseded by approval for remote downloads. Both archives are present remotely, with the Blender checksum verified. Only the separately approved five smoke images and JSON files were copied locally; no external resources or packages were downloaded locally.

Confirmed execution plan: render the full dataset and train both models on the cluster, while keeping local code and viewing results locally. This avoids uploading all 12,500 images (approximately 10 GB according to the assignment's estimate). GPU allocation and Blender CUDA detection are verified; actual rendering performance and storage policy for the full dataset still need checking. Local rendering followed by upload is the fallback if remote rendering or storage is unsuitable.

The remote project root is `/home/h/hongshan/cp4281/as3`; the user reported successful creation. Blender and mesh download destinations below are approved.

## Objectives and final submission

- Generate reproducible Blender/Cycles images of a fixed Stanford dragon scene: 10,000 training, 1,000 validation, 1,000 test, and 500 OOD images, totaling 12,500.
- Encode each image's JSON parameters as a 62-dimensional vector. Train the prescribed query-token transformer and a different model with at most 50 million parameters. Both output 128×128 RGB images.
- Complete E1–E7 for both models: image metrics and trivial baselines, light-count groups, qualitative comparisons, a 96-frame orbit video and temporal error, OOD evaluation, light-order permutation, and speed measurements.
- Submit the report and E4 orbit video. Do not submit dataset images. The report must cover sampling, calibration rounds, dataset statistics, five training-image re-render checks, model architecture, training, and evaluation.

## Workflow

Start each subsequent step only after the user's explicit go-ahead. Update this README after each step and whenever a material decision changes. Keep user instructions focused on the immediate task. Maintain this README entirely in English.

| Step | Task | Status |
|---|---|---|
| 1 | Inspect the local environment | Completed on 2026-10-07 |
| 2 | Choose execution locations and prepare the generator | Preparation completed on 2026-10-07; cluster CUDA detection verified |
| 3 | Run the dragon smoke test and calibration pilots | Completed on October 15: 200-image numeric and preview checks pass; config frozen |
| 4 | Generate the final dataset and verify JSON re-rendering | Completed on October 16: all 12,500 pairs, five re-renders, statistics, and eight preview sheets pass |
| 5 | Implement encoding, downsampling, and caches | Not started |
| 6 | Implement and train both models | Not started |
| 7 | Complete E1–E7 and produce the orbit video | Not started |
| 8 | Assemble and verify the final submission | Not started |

## Environment findings

The workspace initially contained only `assignment3.md` and `figures/model1_vs_gt.png`. It is not currently a Git repository.

| Item | Finding |
|---|---|
| Local Python | 3.13.15 |
| Local GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB VRAM; driver 616.92 |
| Blender | 5.0.1 at `D:\Blender\blender.exe`; not on PATH |
| Python packages | Pillow is available. The inspected Python environment lacks PyTorch, torchvision, NumPy, LPIPS, scikit-image, OpenCV, and imageio |
| Other commands | SSH, Git, and FFmpeg are available |
| Local disk | Approximately 41.55 GB free on D: at inspection; recheck before dataset generation |
| Cluster login | User `hongshan` is logged into `xlogin1`; home directory is `/home/h/hongshan` |
| Cluster OS | Ubuntu 24.04.5 LTS, x86_64, glibc 2.39; reported by the user |
| Cluster software | `/usr/bin/sbatch` and `/usr/bin/python3` are available; `blender` was not found on PATH. `type module` and `module avail blender` confirm that the `module` command is unavailable in the current shell |
| Cluster GPU partitions | `gpu` has a three-hour limit; `gpu-long` has a three-day limit. An allocation using `gpu:a100-40:1` on partition `gpu` succeeded. Other types and the long partition remain untested |
| Verified cluster device | `xgph13`, NVIDIA driver 580.178.04; Cycles detects A100 MIG `3g.40gb`; five smoke images completed using CUDA |
| Cluster storage | The shared `/home` filesystem reports approximately 11 TB free. `quota -s` returned `no limited resources used`, without a numeric personal allowance. Neither result establishes unlimited personal storage |

The local GPU is near the assignment's 8 GB minimum. CPU rendering was verified for the cube test; local GPU rendering remains untested. The cluster provides a verified allocation with approximately 40 GB GPU memory and completed CUDA smoke rendering. Full-quality performance and full-dataset storage checks remain outstanding.

## Generator implementation and preliminary checks

| File | Purpose |
|---|---|
| `scene_config.json` | Fixed scene settings, provisional sampling ranges, and render settings |
| `sampler.py` | Deterministic sampling based on global seed, split, and sample ID |
| `generate.py` | Blender scene construction, camera rejection sampling, rendering, per-image JSON, and JSON re-rendering |
| `tests/test_sampler.py` | Reproducibility, pose, light-count, and OOD checks |
| `.gitignore` | Exclude assets, datasets, checkpoints, and temporary files from a future Git repository |
| `cluster/setup_resources.sh` | Approved remote downloads, Blender checksum verification, archive extraction, and basic resource checks |
| `cluster/check_blender.sh` | Check Blender startup and report GPU/driver information on a Slurm compute node |
| `cluster/check_cuda.sh` | Request an A100 resource and check NVIDIA visibility and Cycles CUDA detection |
| `cluster/smoke_test.sh` | Run five 64×64 CUDA renders and preserve the render log |
| `diagnose_orientation.py` | Compare three mesh rotations from two fixed directions at 256×256, with 32 samples and denoising |
| `cluster/diagnose_orientation.sh` | Run the six orientation diagnostic images on a typed A100 CUDA allocation |
| `cluster/pilot_round.sh` | Snapshot the config, render a full-quality pilot, and verify image/JSON counts and settings |
| `analyze_pilot.py` | Measure stored 16-bit PNG values and generate random and extreme-sample review sheets |
| `cluster/analyze_pilot.sh` | Run image analysis with Blender's bundled NumPy on a compute node |
| `tests/check_pilot_analysis_blender.py` | Verify 16-bit precision, saturation rules, sheet colors/orientation, and a synthetic 100-image analysis |
| `prepare_pilot_extension.py` | Verify unchanged config/mesh, preserve original pair hashes, and validate the complete 200-image pilot |
| `cluster/extend_pilot.sh` | Render IDs 100–199 and analyze IDs 0–199 into separate final-pilot artifacts |
| `tests/test_pilot_extension.py` | Verify append/resume, config guards, and preservation of the original 100 image/JSON pairs |
| `calibration/scene_config.json` | Frozen scene and sampling config from the passing 200-image pilot |
| `calibration/result.json` | Final calibration statistics, config hash, and visual-review completion record |
| `dataset_jobs.py` | Prepare immutable formal-run snapshots, plan 25 chunks, validate/recover pairs, and inspect completion |
| `cluster/submit_dataset.sh` | Submit only incomplete formal-render tasks, with at most two simultaneous GPU tasks |
| `cluster/render_dataset.sbatch` | Run one 500-image chunk on a typed A100 CUDA allocation |
| `tests/test_dataset_jobs.py` | Verify exact split coverage, source/mesh guards, and interrupted-pair recovery |
| `repro_check.py` | Select five random training samples, re-render from their JSON with the frozen generator, and protect original-file hashes |
| `repro_metrics.py` | Measure full-resolution stored-PNG RGB PSNR for the five re-renders |
| `cluster/submit_repro.sh` and `cluster/repro_check.sbatch` | Save formal verification, prepare fixed sample selection, and submit the reproduction job |
| `tests/check_repro_metrics_blender.py` | Check 16-bit PSNR precision, threshold behavior, random selection, and source protection |
| `analyze_dataset.py` | Decode all formal images and produce split exposure statistics, parameter distributions, and preview sheets |
| `cluster/submit_dataset_stats.sh` and `cluster/dataset_stats.sbatch` | Freeze analysis sources and submit the full-dataset statistics job |
| `tests/check_dataset_stats_blender.py` | Validate four-split image statistics, histograms, OOD ranges, and conditional light-energy bounds |
| `inspect_smoke.py` | Check copied PNGs and JSON records and create a contact sheet |
| `tests/check_floor_blender.py` | Regression check for floor contact after mesh normalization |

The current sampling ranges passed exposure calibration on the final 200-image pilot and are frozen in `calibration/scene_config.json`. The OOD choice changes camera elevation from the training range of 12°–50° to 60°–70°; other sampling ranges stay the same. Formal rendering must use this calibrated config.

The generator rotates and centers the mesh, scales its largest dimension to fit within `[-1,1]^3`, and places the floor at the mesh's lowest point. The selected [90, 0, 0] degree rotation was verified visually on the actual dragon in two fixed diagnostic views. Cameras face the origin and must pass a projected bounding-box check. Each scene has one to four square area lights.

Each JSON stores sampled parameters, fixed configuration, render settings, Blender version, and mesh SHA-256. The corrected generator also records actual scene bounds, floor height, and vertex/face counts in `scene_geometry`. Image paths are relative to the dataset root. A relocated mesh can be supplied explicitly when re-rendering.

Verification completed on 2026-10-07:

- Three sampler tests passed using `python -m unittest discover -s tests -v`.
- Blender loaded the script and generated deterministic parameters with `--dry-run`.
- A temporary cube was rendered on the local CPU at 64×64, with four samples and denoising disabled. The generator saved a 16-bit RGB PNG and JSON. Re-rendering that JSON produced a maximum pixel difference of zero when both images were loaded in Blender.
- Temporary cube files and outputs were removed after verification.
- The real Stanford dragon smoke test completed five samples using CUDA. Every sample reported one camera attempt, and Blender exited normally.
- `python inspect_smoke.py` confirmed five matching image/JSON pairs, 64×64 16-bit RGB PNG format, finite metadata, unit quaternions, expected smoke settings, matching config/seeds, and sampled parameters within a 1e-12 floating-point tolerance. Light counts were 4, 2, 2, 2, and 2.
- Visual review of the contact sheet found an invalid scene: parts of the dragon were hidden by the floor. Four-sample noise is expected, but the floor defect must be corrected before pilots.

The initial cube check only verified program flow and did not expose the normalization bug because its source dimensions already matched the target dimensions. Corrected dragon smoke images and orientation diagnostics have now been inspected, establishing floor contact and upright posture. Exposure pilots and five final training-sample re-render checks remain outstanding.

The dragon smoke test ran on the cluster using the extracted full-resolution mesh and the CUDA script. It is separate from the later full-quality calibration pilots and formal training-sample reproducibility checks.

## Initial smoke review and floor correction

The original generator read `dragon.bound_box` immediately after normalizing the mesh vertices. Blender retained the source-scale object bounding box at that point, placing the floor too high and intersecting the dragon. This was reproduced with a small source-scale box: the normalized mesh bottom was -0.375, but the floor was at -0.030, a gap of +0.345.

The local fix updates the view layer and derives floor height directly from actual normalized world-space vertices. The regression check, run with local Blender 5.0.1 using `tests/check_floor_blender.py`, reports mesh bottom -0.375, floor height -0.375, and zero gap. The corrected real-dragon smoke run also completed on the cluster, as recorded below. Mesh rotation was unchanged during that floor-fix run; its subsequent correction is recorded under step 3g.

The smoke script now accepts a run name. The authorized corrected run is `smoke_floor_fix`, producing `data/smoke_floor_fix/pilot/` and `outputs/smoke_floor_fix/render.log`; this preserves the original images for debugging and reporting. The user must first upload the fixed generator and updated smoke script from local Windows PowerShell:

```powershell
cd 'D:\NUS CS\Y3 S1\CP4281\assignments\as3'
scp -r generate.py README.md cluster soc-cluster:/home/h/hongshan/cp4281/as3/
```

Then run this in the cluster terminal:

```bash
cd /home/h/hongshan/cp4281/as3
bash cluster/smoke_test.sh smoke_floor_fix
```

The user reported the corrected run's results: CUDA rendering on A100 MIG `3g.40gb`, 437,645 vertices (matching the assignment's specified dragon mesh), `dragon bottom=-0.447175; floor z=-0.447175`, completion of samples 0–4 on the first camera attempt, and normal Blender exit. This verifies the floor-height fix numerically on the real mesh. The corrected images were subsequently reviewed in step 3e.

The completed transfer copied this run's five PNGs and JSON records into `outputs/smoke_review/floor_fix/pilot/`, within the approved local review destination. The transfer command was run from local Windows PowerShell:

```powershell
cd 'D:\NUS CS\Y3 S1\CP4281\assignments\as3'
scp -r soc-cluster:/home/h/hongshan/cp4281/as3/data/smoke_floor_fix/pilot outputs/smoke_review/floor_fix/
```

The user confirmed transfer completion. `python inspect_smoke.py --root outputs/smoke_review/floor_fix` completed successfully, and the corrected contact sheet was reviewed alongside the original results and the assignment's example figure. Inspection artifacts are [the corrected contact sheet](outputs/smoke_review/floor_fix/contact_sheet.png) and [file checks](outputs/smoke_review/floor_fix/file_checks.json). The original smoke results stay in `outputs/smoke_review/pilot/` for comparison.

Verified results for step 3e:

- Five matching 64×64, 16-bit RGB PNG/JSON pairs passed the format, deterministic parameter, seed, and render-setting checks.
- Geometry metadata records 437,645 vertices and 871,414 faces, matching the required mesh. Normalized bounds fit inside [-1, 1] on every axis, and the floor matches the mesh's lowest Z coordinate (-0.44717511534690857).
- The corrected images expose the previously hidden lower geometry, and the dragon remains within the image frame in the reviewed views.
- Upright posture has not passed visual review: the dragon appears to lie sideways. Low resolution and four-sample noise limit confidence. The current rotation remains [0, 0, 0]; no orientation change was made during inspection.

The next substep, 3f, was authorized by the user's next-step instruction. Its preparation and commands are recorded below. Full-quality calibration pilots remain pending until the dragon visibly stands on the floor. These diagnostic and smoke images are not formal dataset samples.

## Orientation diagnostics (step 3f)

The prepared diagnostic renders compare the current config rotation with [90, 0, 0] and [-90, 0, 0] degrees, each seen from negative Y and positive X. Camera positions, 45 mm focal length, two white square area lights, ambient strength 0.2, roughness 0.5, and Cycles seed 0 are identical across orientation candidates. Cameras look at the origin. Every candidate is normalized and placed on its own correctly computed floor. Images use 256×256 resolution, 32 samples, denoising, AgX, exposure 0, and 16-bit RGB PNG. Each image has a JSON record containing its rotation, geometry, rendering settings, and scene parameters. These views are intended to establish posture; they are not exposure calibration or formal dataset samples.

`scene_config.json` was unchanged during diagnostic rendering; its rotation was corrected locally after visual review in step 3g. No new external downloads, packages, or local real-mesh copies were needed. Outputs are stored remotely under `/home/h/hongshan/cp4281/as3/outputs/orientation/images/` and `metadata/`, with the log at `outputs/orientation/render.log`. Existing diagnostic image/JSON files are protected from replacement; a new run directory can be selected through the shell script's run-name argument if a repeat is needed. The stored diagnostic label `current` refers to the original [0, 0, 0] rotation, as recorded in its JSON.

Local verification completed using Blender 5.0.1 and a temporary source-scale box: script syntax, normalization, floor contact for all three rotations, and framing for all six fixed views passed with `--check-only`. Temporary files were removed automatically. That preliminary check did not render the real dragon; the subsequent cluster run and step 3g review did.

Upload from local Windows PowerShell:

```powershell
cd 'D:\NUS CS\Y3 S1\CP4281\assignments\as3'
scp -r diagnose_orientation.py README.md cluster soc-cluster:/home/h/hongshan/cp4281/as3/
```

Then run in the cluster Linux terminal:

```bash
cd /home/h/hongshan/cp4281/as3
bash cluster/diagnose_orientation.sh
```

The user reported `Completed diagnostic x_minus_90_from_plus_x`, `Orientation diagnostics completed: 6/6`, Blender 5.0.1, three successful PLY imports, and normal Blender exit. The copied log confirms these results, and all six images were subsequently reviewed locally in step 3g.

## Orientation diagnostic transfer and review (step 3g)

The user's next-step instruction authorized copying and reviewing the six generated diagnostic PNGs, their JSON records, and the render log. The local destination is `outputs/smoke_review/orientation/`, within the existing approved review directory. The generated results were used to choose an upright mesh rotation before calibration; the Blender archive, mesh, and dataset were not part of this transfer. The user confirmed the copy, and transfer and visual inspection are complete.

Run from local Windows PowerShell:

```powershell
cd 'D:\NUS CS\Y3 S1\CP4281\assignments\as3'
scp -r soc-cluster:/home/h/hongshan/cp4281/as3/outputs/orientation outputs/smoke_review/
```

Review artifacts are [the orientation contact sheet](outputs/smoke_review/orientation/contact_sheet.png) and [file checks](outputs/smoke_review/orientation/file_checks.json). All six image/JSON pairs passed: 256×256, 16-bit RGB PNG; CUDA; 32 samples with denoising; correct rotation labels; the required 437,645 vertices and 871,414 faces; normalized bounds; and floor contact. For each view, the camera, material, world, lights, mesh hash, and render settings are identical across the three rotations.

| Rotation XYZ (degrees) | Visual result in both diagnostic views | Floor Z |
|---|---|---|
| [0, 0, 0] | Dragon lies sideways | -0.44717511534690857 |
| [90, 0, 0] | Dragon stands upright, with its feet/base on the floor | -0.7049800753593445 |
| [-90, 0, 0] | Dragon is upside down | -0.7049800157546997 |

The chosen rotation is [90, 0, 0], matching the verified `x_plus_90` diagnostic config. The source mesh's positive Y direction becomes world positive Z under this rotation. The floor height is recomputed automatically after rotation and normalization; it is not a hard-coded constant. Earlier smoke and diagnostic metadata preserve their original scene snapshots for the report, even though the working config has changed. The updated config was uploaded before the successful `pilot_01` round.

Step 3h was subsequently authorized to upload the corrected config and run the first full-quality calibration pilot of 100 random images (512×512, 128 samples, denoised). A final calibration pilot must contain at least 200 images and meet every exposure target. No pilot render was started during the orientation review.

## First full-quality pilot (step 3h, authorized October 8)

The prepared runner [cluster/pilot_round.sh](cluster/pilot_round.sh) uses the tested Slurm resource request: partition `gpu`, one `gpu:a100-40` GPU allocation, four CPUs, 16 GB host memory, and a one-hour job limit. Blender uses CUDA on a compute node. Actual full-quality runtime remains unknown, and Slurm may queue the request before execution. Keep the invoking terminal connected while this `srun` command runs.

Round `pilot_01` renders sample IDs 0–99 with the existing seed scheme and provisional sampling ranges. Settings are 512×512, 128 samples, adaptive threshold 0.01, denoising, AgX exposure 0, and 16-bit RGB PNG. The runner checks the selected upright rotation and these required settings before requesting the GPU. It preserves a scene config snapshot and render request, rejects incompatible reuse of the same round name, and uses the generator's existing completed-pair skipping behavior. A partial image/JSON pair still requires investigation before a retry.

All paths below are on the cluster, relative to `/home/h/hongshan/cp4281/as3`:

| Artifact | Destination |
|---|---|
| 100 pilot images | `data/pilot_01/pilot/images/` |
| 100 matching parameter records | `data/pilot_01/pilot/metadata/` |
| Round config snapshot | `outputs/pilot_01/scene_config.json` |
| Render request | `outputs/pilot_01/render_request.json` |
| Appended render log | `outputs/pilot_01/render.log` |

No new resource downloads, package installs, or generated-result transfers are needed for this rendering substep. The full dataset location and storage policy will be resolved before formal dataset generation.

Upload from local Windows PowerShell:

```powershell
cd 'D:\NUS CS\Y3 S1\CP4281\assignments\as3'
scp -r generate.py sampler.py scene_config.json README.md cluster soc-cluster:/home/h/hongshan/cp4281/as3/
```

Then run in the cluster Linux terminal:

```bash
cd /home/h/hongshan/cp4281/as3
bash -n cluster/pilot_round.sh
bash cluster/pilot_round.sh pilot_01 100
```

The user reported the final marker `Pilot round completed: pilot_01; 100 image/JSON pairs; 512x512 16-bit RGB PNG`, Blender 5.0.1, successful PLY import, and normal Blender exit. The runner's post-render checks therefore passed: sample IDs, pair counts, PNG dimensions/depth/color type, matching config/render settings, and CUDA metadata. The real pilot's statistics were subsequently reported in step 3i, and its preview sheets passed visual review in step 3j.

Local preparation checks passed: both embedded Python blocks parse, a valid config produces the expected snapshot, an old sideways config is rejected, and a changed config cannot silently reuse an existing round. The shell file has LF newlines. Git Bash was unavailable for local shell syntax checking; the supplied cluster commands check syntax with `bash -n` before running the job. Temporary verification files were removed. No pilot images were rendered locally or on the cluster by the assistant.

After render completion and the next-step instruction, review a random contact sheet and calculate per-image means and saturation fractions from the stored images. Report the median, 5th/95th percentiles, and fraction of images with more than 1% of channel values above 0.98. Targets are median 0.40–0.60, 5th percentile at least 0.20, 95th percentile at most 0.80, and at most 1% of images exceeding the saturation criterion. Dragon/floor separation must also pass visual review. Record any sampling or material changes and their effect before further rounds. The final calibration gate remains a pilot of at least 200 images.

## Pilot statistics and review artifacts (step 3i, authorized October 8)

The user authorized analysis after confirming completion of `pilot_01`. The prepared [analyze_pilot.py](analyze_pilot.py) reads all 100 full-resolution images with Blender's image loader and bundled NumPy. PNGs are read as `Non-Color` to measure their stored encoded RGB values normalized by 65535, without sRGB linearization, another AgX transform, alpha, downsampling, or an 8-bit conversion in the statistics. The threshold is strictly greater than 0.98 for each channel value; an image exceeds the saturation criterion only if strictly more than 1% of its RGB values exceed that threshold. The 5th and 95th percentiles use linear interpolation.

The analysis checks image/JSON sets, 512×512 16-bit RGB PNG headers, and consistency with the saved round config and request. It computes per-image means and saturation fractions, numeric exposure targets, a light-count histogram, and maximum camera attempts. Numeric target success alone does not establish final calibration: that requires at least 200 images and visual confirmation of posture, framing, and dragon/floor separation.

Generated analysis artifacts are under the remote `outputs/pilot_01/` directory and have been copied locally to `outputs/smoke_review/pilot_01/`:

| Artifact | Content |
|---|---|
| `pilot_stats.json` | Summary, numeric target checks, sample IDs, and pending visual/final gates |
| `per_image_stats.json` | Per-image mean, saturation fraction, light count, and camera attempts |
| `contact_sheet.png` | 25 distinct random samples, selected with seed 4281, in a 5×5 grid |
| `extremes_sheet.png` | Four darkest, four brightest, and four most saturated images, in that row order |
| `analysis.log` | Analysis output and Blender exit status |

The preview sheets average each 4×4 image block to make 128×128 thumbnails. This affects previews only; statistics use every original pixel. Numeric labels above each thumbnail are sample IDs. Extreme groups may repeat IDs where their selections overlap or saturation fractions tie.

No new downloads or package installation were needed. The analysis uses CPU image processing, with the previously tested typed GPU allocation solely to run Blender on a known working compute-node configuration; it launches no Cycles render. The helper requests two CPUs, 4 GB host memory, and at most ten minutes. The user reported successful real-pilot analysis and normal Blender exit. Generated-result transfer and preview review subsequently completed in step 3j.

Upload from local Windows PowerShell:

```powershell
cd 'D:\NUS CS\Y3 S1\CP4281\assignments\as3'
scp -r analyze_pilot.py README.md cluster soc-cluster:/home/h/hongshan/cp4281/as3/
```

Then run in the cluster Linux terminal:

```bash
cd /home/h/hongshan/cp4281/as3
bash -n cluster/analyze_pilot.sh
bash cluster/analyze_pilot.sh pilot_01
head -n 22 outputs/pilot_01/pilot_stats.json
```

The user reported normal Blender exit and the first 22 lines of the real `pilot_stats.json`. All four numeric target checks passed, while `has_at_least_200_images` is false and visual/final calibration gates are pending. Generated review sheets and small statistics/config files can be transferred for visual review after the next-step instruction; the full pilot images need not be copied locally.

Local verification passed with Blender 5.0.1 using `tests/check_pilot_analysis_blender.py`: known 16-bit values, including non-8-bit-aligned values, were decoded within 1e-7; values on either side of 0.98 were classified correctly; the strict per-image and inclusive population saturation rules passed; preview colors and vertical orientation survived export; and a synthetic 100-image run produced the correct medians, percentiles, light counts, and review artifacts. The synthetic run remained ineligible for final calibration at 100 images. Temporary fixtures were removed automatically. These verification numbers are synthetic and are not the real pilot's results.

## Calibration results log

### Round pilot_01 (100 images, October 8)

These are actual cluster results reported by the user from `outputs/pilot_01/pilot_stats.json`:

| Statistic | Measured | Target | Result |
|---|---|---|---|
| Median of per-image RGB means | 0.5892269121408352 | 0.40–0.60 | Pass |
| 5th percentile of per-image RGB means | 0.47694563745721724 | >=0.20 | Pass |
| 95th percentile of per-image RGB means | 0.6653677450111899 | <=0.80 | Pass |
| Images with >1% of channel values above 0.98 | 0/100 (0%) | <=1% | Pass |

Minimum and maximum image means are 0.3761508905330307 and 0.680495481311084. The median is near the target's upper bound. Both random and extreme-sample preview sheets subsequently passed visual review, so the existing lighting, ambient, and floor-albedo ranges are retained for the 200-image validation. No settings were changed at this checkpoint.

This round passes the initial numeric and preview checks. The user agreed to retain these 100 samples and render another 100 distinct sample IDs (100–199) with the identical config. The combined 200-image analysis subsequently completed in step 3k and its updated previews passed review in step 3l. The existing round runner freezes its request count; step 3k uses a separate extension runner and final-artifact directory while preserving that original request. The copied first-round stats/config artifacts agree with the user's pasted summary.

### Final combined pilot (200 images, results reported October 15)

The user reported `Pilot analysis completed: pilot_final; 200 images`, normal Blender 5.0.1 exit, and the first 22 lines of `outputs/pilot_final/pilot_stats.json`. These are the actual combined results for IDs 0–199:

| Statistic | Measured | Target | Result |
|---|---|---|---|
| Number of images | 200 | >=200 | Pass |
| Median of per-image RGB means | 0.5888521535867237 | 0.40–0.60 | Pass |
| 5th percentile of per-image RGB means | 0.4441870627947047 | >=0.20 | Pass |
| 95th percentile of per-image RGB means | 0.6560167769673899 | <=0.80 | Pass |
| Images with >1% of channel values above 0.98 | 0/200 (0%) | <=1% | Pass |

Minimum and maximum image means are 0.3761508905330307 and 0.6839767258397842. Both `numeric_targets_pass` and `has_at_least_200_images` are true. The final preview sheets, full statistics, config, and extension manifest were copied locally and verified in step 3l; independent calculations from the 200 per-image records reproduce the table above. Visual checks also passed, completing calibration. No config change was needed. Actual rendering time was not reported.

## First pilot visual review (step 3j, authorized October 8)

The user authorized transfer of the generated random and extreme-sample contact sheets, statistics, round config/request, and logs for visual review, then confirmed the copy. The remote `outputs/pilot_01/` artifact directory was copied; the 100 source images in `data/pilot_01/` were not. The local destination is `outputs/smoke_review/pilot_01/`, within the existing approved review directory. The artifacts were used to inspect upright posture, floor contact, framing, and dragon/floor separation across random and extreme cases. No new external resources or packages were needed.

Run from local Windows PowerShell:

```powershell
cd 'D:\NUS CS\Y3 S1\CP4281\assignments\as3'
scp -r soc-cluster:/home/h/hongshan/cp4281/as3/outputs/pilot_01 outputs/smoke_review/
```

Transfer and review are complete. Artifacts are [the random contact sheet](outputs/smoke_review/pilot_01/contact_sheet.png), [the extreme-sample sheet](outputs/smoke_review/pilot_01/extremes_sheet.png), and [the local visual-review record](outputs/smoke_review/pilot_01/visual_review.json). The random sheet contains 25 samples; the extreme sheet's three rows contain the darkest, brightest, and most saturated samples respectively. Together these sheets cover 31 distinct sample IDs; this was a preview review, not individual inspection of every full-resolution PNG.

Observed results in the reviewed views:

- Dragons stand upright and meet the floor; no return of the original sideways or floor-intersection defects is visible.
- Meshes remain within frame with no obvious cutoff. Front/rear views naturally show a narrower silhouette than side views.
- Dragon and floor are distinguishable across the reviewed camera directions and illumination levels. Dark examples retain visible silhouette and shape; bright examples preserve a visible boundary against the gray floor.
- The copied config exactly matches the current working config. An independent calculation from all 100 per-image records reproduces the summary median, 5th/95th percentiles, saturation count, light-count histogram, and maximum camera attempts.

Light counts are 24 images with one light, 20 with two, 24 with three, and 32 with four. Camera rejection sampling needed one attempt for 86 images, two for 13, and three for one. All recorded saturated-value fractions are zero. Both sheet dimensions and image decoding passed local checks.

The initial 100-image pilot passes numeric and preview checks, so retain the current config for the planned 100-image extension. The source `pilot_stats.json` still records visual review as pending because it was produced before human/assistant inspection; the separate `visual_review.json` records this completed review without changing the source analysis output. Final calibration remains pending until 200 distinct images have been measured and reviewed. No new rendering began during this substep.

## Extension and combined final-pilot analysis (step 3k, authorized October 8)

The user authorized extending the pilot with 100 additional samples and recomputing statistics over the complete 200-image set. [cluster/extend_pilot.sh](cluster/extend_pilot.sh) renders only IDs 100–199 using the unchanged first-round scene config, CUDA, 512×512 resolution, 128 samples, adaptive threshold 0.01, denoising, and 16-bit RGB PNG. The original IDs 0–99 are retained. No new resource downloads or package installs are required.

[prepare_pilot_extension.py](prepare_pilot_extension.py) verifies that the working config equals the original round snapshot, the original request is still for 100 images, the mesh hash matches every existing record, and all existing image/JSON pairs have consistent settings and seeds. It saves SHA-256 hashes for all original image/JSON files before rendering and checks them again afterward. It accepts completed additional pairs for a compatible retry, but rejects partial pairs and changes to the original files. First-round config, request, statistics, and preview artifacts under `outputs/pilot_01/` remain available for the report.

The combined data stays under `data/pilot_01/pilot/`, now extending from IDs 0–99 to IDs 0–199. A separate final-round request (`run_name: pilot_final`, `start: 0`, `count: 200`) and config snapshot are saved in `outputs/pilot_final/`. Its `extension_manifest.json` links the first round and its protected file hashes to the added IDs. The analyzer receives `--data-root data/pilot_01 --output-root outputs/pilot_final`, so it measures all 200 images together without altering the first-round analysis.

Final artifacts, all on the cluster:

| Artifact | Destination |
|---|---|
| Original and added image/JSON pairs | `data/pilot_01/pilot/images/` and `metadata/`, IDs 0–199 |
| Final config and 200-image request | `outputs/pilot_final/scene_config.json` and `render_request.json` |
| Preservation/extension manifest | `outputs/pilot_final/extension_manifest.json` |
| Added-image render log | `outputs/pilot_final/render.log` |
| Combined statistics and previews | `outputs/pilot_final/pilot_stats.json`, `per_image_stats.json`, `contact_sheet.png`, and `extremes_sheet.png` |
| Combined-analysis log | `outputs/pilot_final/analysis.log` |

The runner makes a typed A100 allocation with four CPUs, 16 GB host memory, and a one-hour limit for rendering, followed by a separate allocation with two CPUs, 4 GB host memory, and a ten-minute limit for analysis. Slurm may queue each request. Keep the invoking terminal connected. Final calibration still requires the combined numeric targets to pass and the expanded preview sheets to be reviewed.

Local verification passed with `python -m unittest discover -s tests -p test_pilot_extension.py -v`: preparation can resume; changed settings are rejected; an incomplete 100-image set cannot pass the 200-image completion gate; a synthetic extension completes with the original files and request unchanged; and even a whitespace-only change to an original JSON is detected by the preservation hash. The test used synthetic PNGs and metadata, rendered no images, and automatically removed its temporary fixtures. The user subsequently reported successful real 200-image analysis on October 15.

Upload from local Windows PowerShell:

```powershell
cd 'D:\NUS CS\Y3 S1\CP4281\assignments\as3'
scp -r prepare_pilot_extension.py analyze_pilot.py README.md cluster soc-cluster:/home/h/hongshan/cp4281/as3/
```

Then run in the cluster Linux terminal:

```bash
cd /home/h/hongshan/cp4281/as3
bash -n cluster/extend_pilot.sh
bash cluster/extend_pilot.sh
head -n 22 outputs/pilot_final/pilot_stats.json
```

The user reported `Pilot analysis completed: pilot_final; 200 images`, normal Blender exit, and passing combined numeric statistics. The copied render log subsequently confirmed `Pilot extension completed: 200 image/JSON pairs; original 100 pairs unchanged`. The complete manifest and final artifacts were verified locally during step 3l.

## Final pilot transfer and visual review (step 3l, authorized October 15)

The user authorized copying and reviewing the generated final-pilot artifacts and confirmed completion. The remote `outputs/pilot_final/` directory was copied, containing the two preview sheets, statistics, config/request, extension manifest, and logs. The 200 full-resolution source images remain in remote `data/pilot_01/`. The local destination is `outputs/smoke_review/pilot_final/`, within the existing approved review directory. These files were used to verify the reported summary, unchanged calibration settings, extension record, and final visual quality. No new external resource downloads or package installs were needed.

Run from local Windows PowerShell:

```powershell
cd 'D:\NUS CS\Y3 S1\CP4281\assignments\as3'
scp -r soc-cluster:/home/h/hongshan/cp4281/as3/outputs/pilot_final outputs/smoke_review/
```

Transfer and review are complete. Artifacts are [the final random sheet](outputs/smoke_review/pilot_final/contact_sheet.png), [the final extreme-sample sheet](outputs/smoke_review/pilot_final/extremes_sheet.png), and [the completed visual-review record](outputs/smoke_review/pilot_final/visual_review.json). Together the sheets cover 34 distinct sample IDs, including new IDs above 99. This is a preview review of the selected random and extreme cases, not individual inspection of every full-resolution image.

Final checks passed:

- Reviewed dragons stand upright, touch the floor, remain within frame without obvious cutoff, and are distinguishable from the floor across the displayed lighting conditions.
- The final config matches the first-round config and current working config. The final request covers 200 distinct IDs, 0–199.
- All 200 per-image statistics were checked. Their median, 5th/95th percentiles, saturation count, light histogram, and camera-attempt maximum reproduce the summary. The first 100 per-image statistics exactly match their preserved first-round records.
- The extension manifest has hashes for all 200 original files (100 PNGs and 100 JSONs). Its original config/request file hashes match the copied first-round files. The cluster render log confirms the original pairs remained unchanged; source images/metadata stay remote, so that byte-preservation check was performed by the cluster script rather than repeated locally.
- Final light counts are 54 images with one light, 32 with two, 51 with three, and 63 with four. Camera attempts are one for 174 images, two for 23, and three for three. Every recorded saturated-value fraction is zero.

The numeric, count, consistency, and visual calibration gates all pass. The raw analyzer's `pilot_stats.json` retains its pre-review pending strings; the separate `visual_review.json` and `calibration/result.json` record the completed review without altering the source analysis output.

The selected config is frozen in [calibration/scene_config.json](calibration/scene_config.json). Its file SHA-256 is `d04aa0ba86b18dd93a4248131f249d930eac2be37e4569917e4d9d445780f9f6`, and its contents equal the current working config. [calibration/result.json](calibration/result.json) records the actual statistics, provenance, and final pass. No sampling, lighting, or material settings were changed after the passing pilot. These pilot samples remain separate from formal train/validation/test/OOD samples.

Formal dataset generation is the next step and has not begun. Confirm its remote storage destination and allowance, then prepare Slurm generation jobs using the frozen calibrated config, only after the user's next-step instruction.

## Formal dataset storage preparation (step 4a, authorized October 15)

The user authorized the next step after calibration completion and provided current project-filesystem, quota, and pilot-size output from login node `xlogin2`. The existing remote project is `/home/h/hongshan/cp4281/as3`. The selected working destination for the formal dataset is its `data/final/` subdirectory, separate from smoke and pilot samples. No directory creation or rendering has been performed in this substep.

Run these read-only commands in the cluster Linux terminal:

```bash
cd /home/h/hongshan/cp4281/as3
df -h .
quota -s
du -sh data/pilot_01
du -sb data/pilot_01/pilot
```

Reported results on October 15:

| Check | Result |
|---|---|
| Project filesystem | `cfs.comp.nus.edu.sg:/mnt/storpool/home`, mounted at `/home` |
| Filesystem size / used / available | 156 TB / 147 TB / 8.9 TB, 95% used |
| Quota output | `no limited resources used`; no numeric personal allowance supplied |
| Human-readable pilot directory size | 179 MB as printed by `du -sh` (`179M`) |
| Apparent byte size of 200 pilot image/JSON pairs | 181,977,826 bytes |

Scaling by 12,500 / 200 = 62.5 gives an estimated 11,373,614,125 bytes: about 11.4 GB or 10.6 GiB for the formal image/JSON dataset. This estimate includes pilot directory overhead and varies with PNG compression and JSON size. Retained pilots, caches, checkpoints, and evaluation artifacts require additional space. The shared filesystem has sufficient free capacity for this estimate at the time of the check; that figure is not a personal allocation or a future availability guarantee. No numeric personal quota or additional storage policy was established by the output.

No downloads, installations, deletions, or render jobs were part of this substep. Next, prepare resumable Slurm rendering jobs with the frozen calibrated config, split counts train 10,000 / validation 1,000 / test 1,000 / ood 500, and later five training-sample JSON re-render checks. Formal samples will use their own split seeds and remain separate from calibration samples. Advance only after the user's next-step instruction.

## Formal dataset rendering jobs (step 4b, authorized October 15)

The user authorized preparation of the resumable formal-render jobs, uploaded them, and successfully submitted array job `950178` on October 15 from `xlogin2`. The preparation message confirmed 12,500 images, 25 tasks of 500, and destination `data/final`. No downloads or package installation were needed. The job uses the unchanged calibrated config, full-quality Cycles/CUDA settings, and the existing approved dragon mesh. The mesh SHA-256 from the verified pilot extension manifest is recorded in `calibration/result.json` so preparation can reject a different PLY without requiring local mesh downloads.

The formal plan contains 25 disjoint 500-image chunks:

| Slurm array task IDs | Split | Sample IDs | Images |
|---|---|---|---|
| 0–19 | `train` | 0–9,999 | 10,000 |
| 20–21 | `validation` | 0–999 | 1,000 |
| 22–23 | `test` | 0–999 | 1,000 |
| 24 | `ood` | 0–499 | 500 |

Each task requests partition `gpu`, one `gpu:a100-40` allocation, four CPUs, 16 GB host memory, and a one-hour limit. The array runs at most two tasks simultaneously. This respects the normal partition's three-hour maximum by using shorter chunks. Job execution and queue time remain dependent on cluster availability. `sbatch` runs jobs in the background; the SSH session can be closed after successful submission.

`dataset_jobs.py prepare` verifies the completed calibration, config checksum, and mesh hash. It snapshots the calibrated config and `generate.py`, `sampler.py`, and `dataset_jobs.py` into `outputs/final_render/`, with hashes and an exact task plan in `manifest.json`. Workers use these code/config snapshots rather than mutable root files. Every worker checks their integrity, the mesh, and Blender 5.0.1 before generating its samples. The scene and sampling distributions are unchanged from calibration. Train/validation/test/OOD have distinct split-derived seeds; OOD changes only the camera elevation range from 12°–50° to 60°–70°.

Resume and integrity behavior:

- Valid existing image/JSON pairs are checked and skipped. Checks cover PNG dimensions/depth/color/end marker, finite JSON, split/ID/seed, config and render settings, mesh hash/geometry, floor contact, Blender version, CUDA, and camera elevation.
- An interrupted lone image or JSON is moved into `outputs/final_render/partial/` before deterministic regeneration. Files are archived, not deleted. Invalid complete pairs stop with an error instead of being silently replaced.
- Task file locks prevent simultaneous workers from rendering the same chunk. Submission is locked, refuses a second array while `as3_final` jobs are queued/running, and submits only incomplete chunks after a previous array finishes.
- Config/code/mesh changes cannot silently reuse the run. A compatible retry uses the same submission command. Status and verification inspect the actual image/JSON pairs, rather than trusting task completion markers alone.

Locations, relative to the remote project root:

| Artifact | Destination |
|---|---|
| Formal images and JSON | `data/final/{train,validation,test,ood}/{images,metadata}/` |
| Immutable manifest/config/calibration snapshot | `outputs/final_render/` |
| Frozen generator, sampler, and worker code | `outputs/final_render/source/` |
| Slurm logs | `outputs/final_render/logs/<array-job-id>_<task-id>.log` |
| Submission IDs | `outputs/final_render/job_ids.txt` |
| Validated task completion records | `outputs/final_render/completed/` |
| Preserved incomplete files | `outputs/final_render/partial/` |

Local verification passed with `python -m unittest discover -s tests -p test_dataset_jobs.py -v`: exact coverage of 12,500 distinct split/ID pairs; compatible preparation and pending-task planning; rejection of incomplete final verification; root-code edits cannot change frozen workers; changed mesh or source plans are rejected; interrupted files are archived; valid completed pairs remain untouched; and mismatched metadata is rejected. Tests used synthetic fixtures and executed no Blender renders or Slurm commands. Linux task/submission locks and real scheduling remain to be verified on the cluster. Shell files use LF newlines; the supplied commands check syntax on the cluster before submission.

Upload from local Windows PowerShell:

```powershell
cd 'D:\NUS CS\Y3 S1\CP4281\assignments\as3'
scp -r generate.py sampler.py dataset_jobs.py README.md calibration cluster soc-cluster:/home/h/hongshan/cp4281/as3/
```

Then submit from the cluster Linux terminal:

```bash
cd /home/h/hongshan/cp4281/as3
bash -n cluster/submit_dataset.sh
bash cluster/submit_dataset.sh
squeue -u "$USER" -n as3_final
```

The user reported `Submitted formal rendering: 950178`. The initial queue row was `950178_[0-24%2]`, partition `gpu`, state `PD`, runtime `0:00`, and node/reason `(None)`. This indicates successful submission awaiting scheduling; it is not a failure report. No specific waiting reason or execution node was shown in that snapshot. The array covers tasks 0–24 with at most two running simultaneously. Check the existing job rather than resubmitting it while it is pending/running. A compatible retry after an unsuccessful array finishes uses `bash cluster/submit_dataset.sh`; no complete valid samples are rerendered.

On October 16, the user ran `python3 outputs/final_render/source/dataset_jobs.py status` from the cluster and reported:

| Split | Verified pairs | Required |
|---|---|---|
| train | 10,000 | 10,000 |
| validation | 1,000 | 1,000 |
| test | 1,000 | 1,000 |
| ood | 500 | 500 |
| Total | 12,500 | 12,500 |

`pending_task_ids` was empty and `all_pairs_complete` was true. Formal dataset rendering is complete and no render retry is needed based on this output. Status checks inspect the actual files and metadata against the frozen manifest, including the expected split/ID/seed, config, mesh, PNG header/end marker, and camera elevation. This is not a full decode/CRC inspection of every PNG. The status command does not save `verification_summary.json`; the `verify` command will do that in the next substep. Five training-sample JSON re-render checks are explicitly still pending. Actual render duration and final Slurm accounting were not provided.

Progress can later be inspected with:

```bash
squeue -u "$USER" -n as3_final
python3 outputs/final_render/source/dataset_jobs.py status
```

After all render tasks finish, formal verification is `python3 outputs/final_render/source/dataset_jobs.py verify`, which saves `outputs/final_render/verification_summary.json` only when all 12,500 pairs pass. This does not complete the assignment's separate requirement to re-render five random training samples and report their PSNR. Those checks and formal dataset statistics will be handled after render completion, following the user's step-by-step instructions. No training or evaluation work begins in this substep.

## Five training-sample reproduction checks (step 4c, authorized October 16)

The user authorized the reproducibility check required by assignment section 1.5. The prepared submission helper first runs the frozen formal worker's `verify` command, saving `outputs/final_render/verification_summary.json`. It then selects five distinct IDs uniformly from the entire 10,000-image training split using `random.Random(4281).sample(range(10000), 5)`: **979, 547, 6492, 1917, 9940**. Selection is fixed before any re-render and is not filtered by light count, appearance, or expected PSNR.

The job launches the frozen `outputs/final_render/source/generate.py` in a fresh Blender 5.0.1 process for each selected sample, with `--rerender-json`, a separate output file, the original verified mesh, and CUDA. Scene configuration, camera, world, roughness, lights, and full-quality render settings are restored from each original JSON; no new scene parameters are sampled. The original 512×512 PNGs and JSON files remain in `data/final/train/`. SHA-256 checks before and after the job ensure those selected originals have not changed.

Metrics use full 512×512 RGB arrays read from the 16-bit PNGs as encoded channel values normalized to [0,1], without sRGB linearization, another AgX transform, downsampling, or alpha. PSNR is `-10 log10(MSE)` with data range 1. Every selected image must exceed 40 dB. Identical pixels give infinite PSNR, represented in JSON as `psnr_db: null`, `psnr_display: "inf"`, and `identical_pixels: true`, so result files remain valid JSON. Failed thresholds preserve the measured results and make the job exit with an error for diagnosis.

The checker and metric/helper sources are snapshotted into `outputs/repro_check/source/`, with hashes in `selection.json`. The formal code/config/mesh manifest is verified again before execution. This job requests one `gpu:a100-40` allocation on partition `gpu`, four CPUs, 16 GB host memory, and a 20-minute limit. It runs through `sbatch` in the background and continues after SSH disconnects. No downloads or new Python packages are needed; metric processing uses Blender's bundled NumPy.

Remote output locations:

| Artifact | Destination |
|---|---|
| Saved formal-dataset verification | `outputs/final_render/verification_summary.json` |
| Fixed selection and original/code hashes | `outputs/repro_check/selection.json` |
| Five new re-rendered PNGs | `outputs/repro_check/images/<training-id>.png` |
| Per-sample render logs | `outputs/repro_check/logs/<training-id>.log` |
| Slurm job output | `outputs/repro_check/logs/job_<job-id>.log` |
| Raw metric results | `outputs/repro_check/metrics.json` |
| Results plus original-file preservation confirmation | `outputs/repro_check/result.json` |

Local verification passed with Blender 5.0.1 using `tests/check_repro_metrics_blender.py`: 16-bit one-step differences match the analytic PSNR; differences on opposite sides of 40 dB are correctly classified; identical images serialize safely; mismatched shapes, original-image overwrite paths, and modified original JSON are rejected; and selection is deterministic with five distinct training IDs. Synthetic test files were removed automatically. No real dragon was rendered locally. The subsequent real cluster reproduction job passed, as recorded below.

Upload from local Windows PowerShell:

```powershell
cd 'D:\NUS CS\Y3 S1\CP4281\assignments\as3'
scp -r repro_check.py repro_metrics.py analyze_pilot.py README.md cluster soc-cluster:/home/h/hongshan/cp4281/as3/
```

Then submit from the cluster Linux terminal:

```bash
cd /home/h/hongshan/cp4281/as3
bash -n cluster/submit_repro.sh
bash cluster/submit_repro.sh
squeue -u "$USER" -n as3_repro
```

Report `Submitted reproducibility check: <job-id>` and the queue output or any error. A queued job is not a failure. Once the job finishes, its expected success marker is `Reproducibility checks passed: 5/5 training samples above 40 dB; originals unchanged`, and the individual PSNR values are in `outputs/repro_check/result.json`. The frozen formal worker's generic status field still says reproduction checks are pending; the separate reproduction result is the authoritative record for this check. Part 1 also needs formal dataset statistics, to be prepared after this substep according to the user's instructions.

### Reproduction job pending: scheduler diagnosis (October 16)

The user reported reproduction job `956031` in state `PD` with reason `Resources`. Its request is `gpu:a100-40:1`, four CPUs, 16 GB host memory, and 20 minutes. `squeue --start` listed the scheduler's estimated start `2026-10-16T12:15:38` and planned node `xgpg0`; this is an estimate in the cluster's displayed time, not evidence of execution or a guaranteed start. The node snapshot showed the typed A100 nodes mostly in mixed states, while `xgpi17` was `idle` with `gpu:h100-47:4`. This provides a reasonable candidate for an alternative typed allocation, though availability may change before submission. See the official [Slurm job reason codes](https://slurm.schedmd.com/job_reason_codes.html).

Run these read-only commands in the cluster terminal:

```bash
squeue -u "$USER" -n as3_repro -o "%.18i %.2t %.60R"
squeue --start -u "$USER" -n as3_repro
sinfo -p gpu -N -o "%N %t %G"
```

The user provided all output. No remote cancellation or replacement has been performed by the assistant. Node state and configured GRES do not alone prove available GPUs on mixed-use nodes, so those nodes are not assumed to be free. The idle typed H100 node supports trying `gpu:h100-47:1` rather than an untyped request. The earlier generic `gpu:1` probe found no visible NVIDIA device, while the typed A100 allocation worked.

### Prepared GPU-request switch for pending job 956031

The submission helper now accepts a typed GPU request and an optional existing pending-job ID. The default remains `gpu:a100-40:1`. Calling `bash cluster/submit_repro.sh gpu:h100-47:1 956031` performs formal verification and reproduction preparation before cancelling anything, checks that the only active reproduction job belongs to the current user and is the specified pending job, and uses `scancel --ctld --state=PENDING --user=... --name=as3_repro 956031`. These [Slurm cancellation filters](https://slurm.schedmd.com/scancel.html) restrict cancellation to the selected job while it is pending. A job that has started is kept, and an additional queue check prevents duplicate submission. If the job is no longer pending/queued when the helper runs, it stops and reports the changed state rather than submitting blindly.

The replacement requests `gpu:h100-47:1` through the `sbatch --gres` override, without pinning to a particular node. CPU, memory, time limit, selected sample IDs, original JSON, frozen generator, and 40 dB threshold are unchanged. The reproduction therefore uses different GPU hardware from the original A100 run; actual PSNR must be measured and reported, rather than assumed identical. Submission GPU requests are recorded in `outputs/repro_check/submissions.tsv`, and batch logs include an NVIDIA hardware/driver query. Per-image Cycles logs identify the CUDA device actually used.

Local Git Bash syntax checks passed after locating Bash under `D:/Git/Git/`. Mock scheduler checks passed for a pending-job replacement, an already running job, and a pending-to-running race during preparation. Only the pending scenario cancelled and resubmitted; the running/race scenarios kept the existing job and submitted no duplicate. These were local mock commands; no real scheduler mutation occurred. Temporary fixtures were removed.

Upload the revised helpers from local Windows PowerShell:

```powershell
cd 'D:\NUS CS\Y3 S1\CP4281\assignments\as3'
scp -r README.md cluster soc-cluster:/home/h/hongshan/cp4281/as3/
```

Then run in the cluster terminal:

```bash
cd /home/h/hongshan/cp4281/as3
bash -n cluster/submit_repro.sh
bash cluster/submit_repro.sh gpu:h100-47:1 956031
squeue -u "$USER" -n as3_repro
```

Report the new submission ID and queue output or the guard/error message. Actual replacement and H100 execution are pending; immediate scheduling is not guaranteed.

### Job 956031 no longer appears in squeue (October 16)

Before proceeding with the GPU switch, the user reported a header-only result from `squeue -j 956031`. This shows the job is no longer in the active queue, but does not distinguish successful completion, failure, or cancellation. No replacement job or H100 execution has been reported. Hold the switching procedure and inspect the original job's accounting state and reproduction log:

```bash
cd /home/h/hongshan/cp4281/as3
sacct -j 956031 --format=JobID,State%20,ExitCode,Elapsed
tail -n 30 outputs/repro_check/logs/job_956031.log
```

Successful completion should report `COMPLETED` with exit code `0:0`, plus the log marker `Reproducibility checks passed: 5/5 training samples above 40 dB; originals unchanged`. The numerical results are in `outputs/repro_check/result.json`. Inspect the actual output before declaring the reproduction check complete or submitting another job. These diagnostic commands do not cancel or submit anything.

### Reproduction results: passed (October 16)

The user reported `sacct` output showing job `956031`, its batch step, and its external step all `COMPLETED` with exit code `0:0`. Elapsed execution time was `00:00:56`, excluding the preceding queue wait. The job log identifies node `xgpg0`, Blender 5.0.1 build `a3db93c5b259`, the selected five IDs, and the final original-preservation success marker. This was the original A100-requested job; no H100 replacement or duplicate job is needed.

| Training sample ID | PSNR (dB, as printed) | Maximum absolute RGB channel difference | Above 40 dB |
|---|---|---|---|
| 979 | 115.148427 | 0.000015318394 | Pass |
| 547 | 115.431352 | 0.000015318394 | Pass |
| 6492 | 115.624219 | 0.000015318394 | Pass |
| 1917 | 115.123250 | 0.000015318394 | Pass |
| 9940 | 115.347783 | 0.000015318394 | Pass |

The minimum reported PSNR is 115.123250 dB and the mean of the printed values is 115.3350062 dB. The images are near-identical, with a maximum difference of approximately one 16-bit quantization step; they are not claimed to be pixel-identical. All five exceed the assignment's approximate 40 dB reproducibility target by a large margin. The job's checker confirmed the original training PNGs and JSON records were unchanged.

These entries are based on the user's pasted accounting and job log. The complete JSON results, fixed selection/hashes, and detailed per-image logs remain remotely under `outputs/repro_check/` and have not been copied locally. Formal verification is saved by the submission helper before scheduling. The static pending label in the frozen dataset worker does not override the separate passing reproduction result. Formal dataset statistics remain the last Part 1 preparation item; advance to that substep only after the user's next-step instruction.

## Formal dataset statistics (step 4d, authorized October 16)

The user authorized formal dataset statistics after all five reproduction checks passed. [analyze_dataset.py](analyze_dataset.py) reads and decodes every original 512×512 16-bit PNG and its JSON, with Blender's image loader and bundled NumPy. This analyzes existing files; it does not render scenes, modify source images/metadata, build training caches, or download the 12,500 originals to the local machine. The stored RGB measurement and saturation thresholds are the same as the verified pilot analyzer, with no linearization, alpha, or downsampling in the statistics.

For each split, the script checks the frozen manifest and exact sample IDs, validates each image/JSON pair, checks camera/light parameter bounds and canonical unit quaternions, and verifies camera/lights stay above the floor. Seeds must be unique across all four splits. The completed summary confirms how many full PNGs were decoded, beyond the prior header/end-marker checks.

Outputs per split include image-mean median/percentiles/min/max, saturation counts, statistics grouped by light count, light-count and camera-attempt histograms, file byte sizes, and scalar parameter distributions (count, min/max, mean, standard deviation, median, 5th/95th percentiles, and histogram counts/edges). Scalar parameters cover camera position/quaternion/azimuth/elevation/radius/focal length, ambient strength, roughness, light count, and each active light's position/quaternion/azimuth/elevation/radius/energy/color/size, plus total light power. Light statistics pool active lights rather than treating absent slots as zero-valued lights.

The report verifies OOD camera elevation against 60°–70° and other splits against 12°–50°, with all other bounds unchanged. Camera-elevation histogram edges span both ranges so their shift can be compared. Energy validation reverses the generator's division by `sqrt(light_count)`: the raw uniform draw is 45–180 W, while individual active-light energy can lie within 22.5–180 W across all counts. This conditional scaling must also be accounted for when choosing input-encoding constants in Part 2. No sampling ranges are changed based on formal test/OOD statistics. Numeric pilot-target checks are descriptive references here, not instructions to recalibrate or regenerate data.

Only 25 random thumbnails per split are retained during streaming analysis, then extreme cases are loaded for review. Each split gets a random 5×5 sheet and a three-row extreme sheet (four darkest, four brightest, four most saturated). Preview values average 4×4 blocks to 128×128; the full source pixels are used for all measurements. Numeric labels are sample IDs, and selections are saved in the summaries.

All derived files remain remotely under `outputs/dataset_stats/`:

| Artifact | Destination |
|---|---|
| Combined machine-readable summary | `dataset_summary.json` |
| Concise report table and five reproduction PSNRs | `dataset_report.md` |
| Per-split summaries | `{train,validation,test,ood}/summary.json` |
| Per-image mean/saturation/camera parameters | `{train,validation,test,ood}/per_image_stats.json` |
| Parameter distribution statistics and histogram data | `{train,validation,test,ood}/parameter_distributions.json` |
| Random and extreme preview sheets | `{train,validation,test,ood}/contact_sheet.png` and `extremes_sheet.png` |
| Supporting formal/reproduction/config records | `formal_verification.json`, `reproduction_result.json`, `reproduction_selection.json`, `scene_config.json` |
| Frozen analysis request/sources | `request.json` and `source/` |
| Job log and submission requests | `logs/job_<id>.log` and `submissions.tsv` |

The submission helper checks passing formal verification and five passing reproduction results, then snapshots `analyze_dataset.py` and `analyze_pilot.py`. The job uses CPU image processing in Blender on a known compatible GPU compute-node environment; no CUDA render is launched. It requests four CPUs, 8 GB host memory, and a one-hour limit. The supplied command requests one `gpu:h100-47` resource, using the typed alternative observed in the user's node inventory. Availability may change, so immediate scheduling is not guaranteed. The helper also accepts the tested `gpu:a100-40:1` request and refuses duplicate active `as3_stats` jobs. No package installation or new resource download is needed; SSH can disconnect after successful `sbatch` submission.

Local verification passed with Blender 5.0.1 using `tests/check_dataset_stats_blender.py`: four synthetic splits produced the expected 16-bit means, categorical/scalar histogram counts, per-light distributions, preview files, and distinct seeds; ordinary camera elevations were rejected as OOD; and energy values outside the underlying uniform bounds after count scaling were rejected. Group statistics contain no irrelevant pending calibration gate. Git Bash syntax checks passed for both new shell files, and the embedded preparation Python parsed. Temporary fixtures were removed. No real formal-data statistics have been computed locally or by the assistant.

Upload from local Windows PowerShell:

```powershell
cd 'D:\NUS CS\Y3 S1\CP4281\assignments\as3'
scp -r analyze_dataset.py analyze_pilot.py README.md cluster soc-cluster:/home/h/hongshan/cp4281/as3/
```

Then submit from the cluster Linux terminal:

```bash
cd /home/h/hongshan/cp4281/as3
bash -n cluster/submit_dataset_stats.sh
bash cluster/submit_dataset_stats.sh gpu:h100-47:1
squeue -u "$USER" -n as3_stats
```

Report `Submitted dataset statistics: <job-id>` and the queue output or any error. After completion, the log marker is `Dataset statistics completed: 12500 image/JSON pairs decoded and summarized`, and the concise results are in `outputs/dataset_stats/dataset_report.md`. Transfer and review of these derived report artifacts will be a subsequent authorized substep. Part 1 is not marked complete until actual summary results are reviewed; training and model setup have not begun.

The user subsequently reported that the statistics job had finished, without providing its job ID, exit state, or summary yet. To view the report directly in the cluster terminal:

```bash
cd /home/h/hongshan/cp4281/as3
cat outputs/dataset_stats/dataset_report.md
```

The report contains split sizes, mean-brightness medians/percentiles, saturation counts, camera elevation ranges, and the five reproduction PSNRs. The user subsequently pasted the complete report, recorded below. No new analysis job, data transfer, or training was needed to display this file.

### Actual formal dataset results (reported October 16)

The report states that all 12,500 original PNG/JSON pairs were decoded and checked. Reported measurements are:

| Split | Images | Median RGB mean | P05 | P95 | Images with >1% saturated values | Camera elevation |
|---|---|---|---|---|---|---|
| train | 10,000 | 0.577713 | 0.461244 | 0.660475 | 0 | 12.000–49.990 degrees |
| validation | 1,000 | 0.581430 | 0.462010 | 0.660198 | 0 | 12.053–49.991 degrees |
| test | 1,000 | 0.576712 | 0.459363 | 0.664153 | 0 | 12.003–49.994 degrees |
| ood | 500 | 0.648433 | 0.528157 | 0.720434 | 0 | 60.058–69.974 degrees |

The train/validation/test summaries are close and satisfy the reference pilot exposure ranges. The OOD camera elevations are outside and disjoint from the in-distribution elevations. OOD has a higher median image mean (0.648433); the pilot calibration targets apply to the calibrated ordinary distribution, so this OOD shift is not a reason to retune or regenerate the frozen dataset. A causal explanation for the brightness shift has not been separately tested.

The report also reproduces all five training-sample PSNRs (115.148427, 115.431352, 115.624219, 115.123250, and 115.347783 dB) and `Original files unchanged: True`, consistent with the earlier job log. The job ID, accounting duration, complete distribution JSONs, and preview images have not yet been inspected locally. Summary review passes; preserve the derived artifacts and review the formal previews before closing step 4 and proceeding to Part 2. No render, sampler, material, or OOD-range changes are needed based on this report.

## Formal statistics artifact transfer and review (step 4e, authorized October 16)

The user authorized copying and reviewing the completed report artifacts. Copy only remote `outputs/dataset_stats/`, including the report/summary, four splits' parameter distributions and per-image statistics, random/extreme preview sheets, frozen analysis provenance, and the copied reproduction result/selection and config. The local destination is `outputs/smoke_review/dataset_stats/`, within the existing approved review directory. Its parent exists. The 12,500 original image/JSON pairs remain on the cluster under `data/final/`.

This transfer is needed to preserve evidence for the final report and inspect formal previews and full distribution summaries before closing Part 1. It requires no external resource downloads, packages, new rendering, or training. Run from local Windows PowerShell:

```powershell
cd 'D:\NUS CS\Y3 S1\CP4281\assignments\as3'
scp -r soc-cluster:/home/h/hongshan/cp4281/as3/outputs/dataset_stats outputs/smoke_review/
```

The user confirmed the copy. Transfer and final local review are complete, as recorded below. Step 4 is closed; begin Part 2 input encoding and cache preparation only after another next-step instruction.

### Final Part 1 review: passed (October 16)

Statistics job `956526` requested `gpu:h100-47:1` and ran on `xgpi16`. Its copied log contains the successful completion marker for all 12,500 decoded image/JSON pairs and normal Blender exit. The original full-resolution dataset remains remotely under `data/final/`; local review used the copied derived artifacts and did not repeat full-image decoding.

Local integrity checks passed for:

- Exact counts and consecutive IDs: 10,000 train, 1,000 validation, 1,000 test, and 500 OOD; all 12,500 seeds are distinct and match the deterministic seed formula.
- Every per-split summary matches the combined summary. Brightness medians, percentiles, extrema, saturation counts, light-count groups, and camera-attempt counts were recomputed from the copied per-image records and agree.
- All 124 scalar distributions have consistent histogram totals and bounds. Statistics and histogram bins for parameters present in the per-image records were independently recomputed; pooled light distributions have the expected number of active lights.
- Camera elevations are within 12°–50° for train/validation/test and 60°–70° for OOD. Available per-image camera quaternion and other scalar bounds checks pass. Complete light pose/color/conditional-energy checks are recorded by the remote analyzer; individual light records were not copied locally.
- The copied config matches both the frozen calibration config and working config, including SHA-256 `d04aa0ba86b18dd93a4248131f249d930eac2be37e4569917e4d9d445780f9f6`. Analysis-source hashes match the frozen request. The analysis request and reproduction selection reference the same formal-manifest hash.
- The fixed five reproduction IDs match the seeded random selection; PSNRs agree with their saved MSEs and all exceed 40 dB. Minimum PSNR is 115.12324958744617 dB. The copied reproduction result records original PNG/JSON preservation and job `956031`. This passing result supersedes the frozen formal verifier's generic pending reproduction label.

All eight preview PNGs decode successfully and were visually inspected: a 25-sample random sheet and a 12-cell extreme sheet for each split. Extreme rows contain the four darkest, brightest, and most saturated samples. Duplicate selections yield 37 unique reviewed training samples, 37 validation samples, 37 test samples, and 35 OOD samples (146 total). These thumbnails show an upright dragon, floor contact, complete framing, and visible dragon/floor separation. OOD views have the expected higher viewing angles. Visual review covers these selected samples, not every dataset image.

Actual formal dataset size is 11,338,293,443 image bytes plus 54,999,854 metadata bytes: **11,393,293,297 bytes**, approximately **11.39 GB / 10.61 GiB**, excluding tools, pilot data, previews, future caches, and checkpoints. No image has more than 1% of stored RGB values above 0.98; this does not imply that every image has zero values above 0.98. OOD's higher median brightness remains a descriptive result and does not change the frozen config.

The local [review_result.json](outputs/smoke_review/dataset_stats/review_result.json) records the completion scope, checks, reviewed sample IDs, and copied artifact hashes. Raw cluster-generated records remain unchanged. Part 1 data generation and verification are complete; final report assembly remains step 8. No additional download or installation was performed during this review.

## Downloads and installation policy

Before downloading or installing resources locally or on the cluster, explain whether they are required, their purpose, and their proposed destination, and obtain the user's confirmation.

The assignment requires `dragon_recon/dragon_vrip.ply`. Its official source is the [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/). The official `dragon_recon.tar.gz` archive is listed at approximately 11 MB. The proposed local archive and extraction paths were `assets/source/dragon_recon.tar.gz` and `assets/dragon_recon/`, but the user deferred the download. Those locations have not been used.

Approved remote downloads are complete: both archives are extracted, the Blender checksum passed, the dragon PLY is present, and Blender CUDA detection succeeded on compute node `xgph13`. All paths below are relative to `/home/h/hongshan/cp4281/as3`:

| Resource | Purpose and size | Archive destination | Extraction destination |
|---|---|---|---|
| Blender 5.0.1 Linux x64 | Required to render on the cluster under the chosen plan; official archive is 374,154,072 bytes (about 374 MB) | `tools/downloads/blender-5.0.1-linux-x64.tar.xz` | `tools/blender-5.0.1-linux-x64/` |
| Stanford dragon reconstruction | Required scene geometry; about 11 MB compressed and 43 MB extracted | `assets/source/dragon_recon.tar.gz` | `assets/dragon_recon/` |

Blender source: [official Blender 5.0 release directory](https://download.blender.org/release/Blender5.0/). Download the small official SHA-256 manifest alongside the Blender archive to verify it. Dragon source: [official Stanford dragon archive directory](https://graphics.stanford.edu/pub/3Dscanrep/dragon/). No resource will be downloaded to the local laptop under this proposal.

## Outstanding decisions

- After the user's next-step instruction, begin Part 2 encoding and cache preparation by checking the cluster Python/PyTorch environment and the assignment's exact preprocessing requirements. Explain any required installation and its destination before requesting download approval.
- Preserve detailed remote reproduction logs for the report if needed; job 956031 has passed all five checks.
- Account for caches, checkpoints, and evaluation artifacts in addition to the measured 10.61 GiB of image/JSON data. The last measured shared free space was 8.9 TB; personal numeric quota and any additional storage policy remain unspecified.
