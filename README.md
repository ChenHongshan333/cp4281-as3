# Assignment 3 — A Neural Renderer for One Scene

This README records project progress, decisions, and verification results. See [assignment3.md](assignment3.md) for the specification. Submission deadline: October 19, 2026, at 23:59, subject to the course instructions.

## Current status and immediate next action

Step 2 preparation is complete. Steps 3a–3c covered upload, the initial smoke render, and inspection, which exposed a floor-placement bug. The floor correction was verified in steps 3d–3e. Steps 3f–3g (six orientation diagnostics, transfer, and review) are complete. The diagnostic images confirm that [90, 0, 0] degrees makes the dragon stand upright; the original [0, 0, 0] rotation leaves it sideways and [-90, 0, 0] turns it upside down. The local `scene_config.json` now uses [90, 0, 0]. This config change has not yet been uploaded to the cluster. The next proposed step is upload and a first full-quality pilot of at least 100 images, pending the user's next-step instruction. Exposure is not calibrated, and no model has been trained.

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
| 3 | Run the dragon smoke test and calibration pilots | In progress: 3g complete; upright rotation selected locally; config upload and calibration pilots pending |
| 4 | Generate the final dataset and verify JSON re-rendering | Not started |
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
| `inspect_smoke.py` | Check copied PNGs and JSON records and create a contact sheet |
| `tests/check_floor_blender.py` | Regression check for floor contact after mesh normalization |

Sampling ranges are provisional and have not passed exposure calibration. The current OOD choice changes camera elevation from the training range of 12°–50° to 60°–70°; other sampling ranges stay the same.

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

The chosen local rotation is [90, 0, 0], matching the verified `x_plus_90` diagnostic config. The source mesh's positive Y direction becomes world positive Z under this rotation. The floor height is recomputed automatically after rotation and normalization; it is not a hard-coded constant. Earlier smoke and diagnostic metadata preserve their original scene snapshots for the report, even though the working config has changed. The updated working config still needs upload to the cluster.

The next proposed substep is to upload the corrected config and run a first full-quality calibration pilot of at least 100 random images (512×512, 128 samples, denoised), followed by contact-sheet review and the specified image statistics. A final calibration pilot must contain at least 200 images and meet every exposure target. No pilot render was started during this review; begin the next substep only after the user's explicit instruction.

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

- Upload the selected upright rotation config to the cluster before the first calibration pilot.
- Choose the full dataset location and clarify applicable storage policy before the full dataset render.
- Confirm storage quota and available space for the dataset, caches, checkpoints, and videos.
- Validate random-camera framing, exposure, and dragon/floor separation in full-quality calibration pilots; upright posture and floor contact are established by the real-mesh diagnostics.
