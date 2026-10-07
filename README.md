# Assignment 3 — A Neural Renderer for One Scene

This README records project progress, decisions, and verification results. See [assignment3.md](assignment3.md) for the specification. Submission deadline: October 19, 2026, at 23:59, subject to the course instructions.

## Current status and immediate next action

Step 2 preparation is complete: the execution plan is chosen, the generator is implemented locally, both resources are present on the cluster, and Cycles detects an allocated CUDA GPU. Step 3a (code upload) is complete: the user confirmed the expected remote paths for `generate.py`, `sampler.py`, `scene_config.json`, and `cluster/smoke_test.sh`. Step 3b (five-image smoke rendering) awaits the user's next explicit go-ahead. No dragon images or model training have been completed.

The user has selected cluster rendering and training and created `/home/h/hongshan/cp4281/as3`. The cluster runs Ubuntu 24.04.5 LTS on x86_64 with glibc 2.39. Slurm and Python are on PATH; Blender and the environment-module command are not. The quota query did not provide a numeric personal storage allowance.

Both approved archives have been downloaded and extracted. The user reported `blender-5.0.1-linux-x64.tar.xz: OK` and successful download of the 11,197,764-byte dragon archive. `assets/dragon_recon/dragon_vrip.ply` exists and is approximately 33 MB. `blender --version` crashed on login node `xlogin1`, but succeeded on compute node `xgpe6`. The reason for the login-node crash remains unknown. A generic GPU allocation on `xgpe6` reported no NVIDIA devices.

The explicit `gpu:a100-40:1` check succeeded on `xgph13`: NVIDIA driver 580.178.04, physical A100 80GB PCIe, and an allocated `NVIDIA A100 80GB PCIe MIG 3g.40gb` instance with approximately 40 GB usable GPU memory. Blender 5.0.1 (build hash `a3db93c5b259`) detected this instance as both CUDA and OptiX and exited normally. A HIPEW initialization warning did not prevent this CUDA detection. Actual GPU rendering remains to be verified by the smoke test. Use Slurm compute jobs for Blender execution, with the tested typed GPU request. See [cluster/check_cuda.sh](cluster/check_cuda.sh) and the [official Slurm GRES documentation](https://slurm.schedmd.com/gres.html).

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

The next substep, after the user's go-ahead, is to run the five-image smoke test using [cluster/smoke_test.sh](cluster/smoke_test.sh). It uses CUDA, 64×64 resolution, four samples, and no denoising. Output locations are `data/smoke/pilot/images/`, `data/smoke/pilot/metadata/`, and `outputs/smoke/render.log`. The script is uploaded but has not been executed. Inspect dragon orientation, floor, framing, and JSON records before proceeding to full-quality pilots. No new resource downloads are required for this smoke test.

The assistant currently cannot connect using the user's local SSH alias, so remote checks are being performed through commands run by the user. Agree on project and data locations after checking quota and software availability. `Select-String` is a Windows PowerShell command and should not be run in the cluster's Linux shell.

The earlier decision to defer the mesh download has been superseded by explicit approval for the remote download. Both remote archives have been downloaded, with the Blender checksum verified by the user. No local downloads or package installations have been performed.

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
| 3 | Run the dragon smoke test and calibration pilots | In progress: 3a upload complete; 3b smoke rendering awaits go-ahead |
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
| Verified cluster device | `xgph13`, NVIDIA driver 580.178.04; Cycles detects A100 MIG `3g.40gb` as CUDA and OptiX. Actual rendering is pending |
| Cluster storage | The shared `/home` filesystem reports approximately 11 TB free. `quota -s` returned `no limited resources used`, without a numeric personal allowance. Neither result establishes unlimited personal storage |

The local GPU is near the assignment's 8 GB minimum. CPU rendering was verified for the cube test; local GPU rendering remains untested. The cluster provides a verified allocation with approximately 40 GB GPU memory and successful Cycles CUDA detection. Runtime rendering and full-dataset storage checks remain outstanding.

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

Sampling ranges are provisional and have not passed exposure calibration. The current OOD choice changes camera elevation from the training range of 12°–50° to 60°–70°; other sampling ranges stay the same.

The generator rotates and centers the mesh, scales its largest dimension to fit within `[-1,1]^3`, and places the floor at the mesh's lowest point. The rotation must be checked with the actual dragon to ensure it stands upright. Cameras face the origin and must pass a projected bounding-box check. Each scene has one to four square area lights.

Each JSON stores the sampled parameters, fixed configuration, render settings, Blender version, and mesh SHA-256. Image paths are relative to the dataset root. A relocated mesh can be supplied explicitly when re-rendering.

Verification completed on 2026-10-07:

- Three sampler tests passed using `python -m unittest discover -s tests -v`.
- Blender loaded the script and generated deterministic parameters with `--dry-run`.
- A temporary cube was rendered on the local CPU at 64×64, with four samples and denoising disabled. The generator saved a 16-bit RGB PNG and JSON. Re-rendering that JSON produced a maximum pixel difference of zero when both images were loaded in Blender.
- Temporary cube files and outputs were removed after verification.

The cube check verifies the program flow only. The required dragon smoke test, exposure pilots, and five final training-sample re-render checks remain outstanding.

The upcoming dragon smoke test will run on the cluster using the extracted full-resolution mesh and CUDA. Code transfer is confirmed; smoke-test execution awaits the user's next go-ahead.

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

- After the user's next go-ahead, run the real dragon smoke test on CUDA.
- Choose the full dataset location and clarify applicable storage policy before the full dataset render.
- Confirm storage quota and available space for the dataset, caches, checkpoints, and videos.
- Validate dragon orientation, floor placement, framing, and the render device with the real mesh.
