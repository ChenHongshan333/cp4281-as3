# Part 1 report evidence audit

Checked against `assignment3.md` sections 0 and 1.1-1.6 on 2026-10-16. This is an evidence inventory and writing guide, not a claim that the final report has been submitted.

**Conclusion:** all identified Part 1 data-generation and report-evidence checks are closed. Standalone reanalysis passed as reported by the user. Report formatting and figures remain to be assembled from saved evidence; no additional Part 1 rendering was identified as necessary.

## Required report contents

| Requirement | Evidence and writing action | Readiness |
|---|---|---|
| Generator and sampler, including ranges and sampling method | [README 1.1-1.3](../README.md), [sampler.py](../sampler.py), [generate.py](../generate.py), [frozen config](../calibration/scene_config.json); use the explanations below | Available |
| Dataset statistics and distributions | [Combined summary](../outputs/smoke_review/dataset_stats/dataset_summary.json); per-split `parameter_distributions.json` and `per_image_stats.json` in the same directory | Available: 31 scalar distributions per split, 124 total |
| Exposure calibration, round by round | [100-image results](../outputs/smoke_review/pilot_01/pilot_stats.json), [200-image results](../outputs/smoke_review/pilot_final/pilot_stats.json), [extension manifest](../outputs/smoke_review/pilot_final/extension_manifest.json), [calibration completion](../calibration/result.json) | Available; first 100 per-image statistics unchanged |
| Five random training JSON re-renders and PSNR | [Selection and original-file hashes](../outputs/smoke_review/dataset_stats/reproduction_selection.json), [native-integer results](part1_external_result.reported.json); earlier float32-loader results remain in the original records | Available: IDs 979, 547, 6492, 1917, 9940; 115.12-115.62 dB; originals unchanged |
| Justify the OOD choice | Config and measured elevation distributions, explanation below | Available: only the proposed camera-elevation range changes |
| Final pilot exposure and visual checks | [Final pilot visual review](../outputs/smoke_review/pilot_final/visual_review.json), its random/extreme sheets, and calibration completion | Available: 200 images; all numeric targets pass; 34 unique previews reviewed |
| Formal-data visual examples | Random/extreme sheets for four splits; [review record](../outputs/smoke_review/dataset_stats/review_result.json) | Available: eight sheets, 146 unique samples |
| Analysis outside Blender (Setup requirement) | [Standalone verifier](../verify_part1_external.py), [submission helper](../cluster/submit_part1_audit.sh), [user-reported passing result](part1_external_result.reported.json) | Passed: all formal pairs, distributions, both pilots and five re-renders |

The full-resolution originals and detailed rendering/reproduction logs remain on the cluster. The required numerical report evidence and preview figures are already copied locally. No missing image rendering or failed exposure target was found in this audit.

## Sampling decisions to explain

These are design rationales consistent with the implementation and measured calibration. They are not claims of an exhaustive parameter search or controlled ablation experiment.

- **Camera coverage and framing:** uniform azimuth from 0 to 360 degrees covers every side. Elevations of 12-50 degrees provide ordinary oblique views. Radius 3.4-4.8 and focal length 36-54 mm give distance and perspective variation; projected bounding-box rejection enforces a 3% margin and a minimum 35% extent along the larger image dimension. Cameras always look at the origin with zero roll.
- **Actual camera distribution:** radius, azimuth, elevation and focal length are uniform proposals, not independent uniform variables after rejection. For train, 10,000 accepted cameras required 11,569 proposals (86.44% acceptance). State this distinction when showing empirical histograms. Uniform elevation is not uniform surface-area sampling on a sphere.
- **Illumination:** use a discrete-uniform light count of 1-4 and uniform light azimuth, elevation (20-75 degrees), radius (2-4), and size (0.4-1.2). All square lights aim at the origin. This varies shadow direction and softness while keeping light positions above the floor. Each RGB channel is uniform over 0.75-1.0, introducing modest color variation.
- **Energy scaling:** an active light receives `Uniform(45,180)/sqrt(n)` W. This moderates the increase in total power with light count. Its unconditional possible range is 22.5-180 W; total power is not constant across counts. Avoid describing the final energy as unconditionally uniform over 45-180 W.
- **Exposure and materials:** ambient strength 0.10-0.35, floor linear RGB (0.55,0.55,0.55), dragon linear RGB (0.45,0.60,0.85), and the above light ranges were retained because the measured pilot met all exposure targets with visible dragon/floor separation. Roughness 0.20-0.85 varies highlight appearance while geometry and base color remain fixed. These exact values were not demonstrated to be uniquely optimal.
- **OOD:** change only the camera-elevation proposal to 60-70 degrees, beyond the 50-degree training maximum. This tests generalization to higher viewpoints while preserving scene, materials and lighting proposal rules. Split-specific seeds provide fresh samples. Other accepted empirical distributions need not be numerically identical, since sampling is finite and camera rejection conditions the joint distribution. Do not attribute OOD's higher brightness to a proven causal mechanism.

## Calibration account to preserve

1. Five 64x64, four-sample, non-denoised smoke renders established execution but exposed an invalid floor placement. Correct the floor using actual normalized world-space vertices; do not treat those invalid images as a full-quality calibration pilot.
2. Six diagnostic views compared rotations 0, +90 and -90 degrees about X. Select +90 degrees for an upright dragon. These are orientation diagnostics, not exposure rounds.
3. Render 100 full-quality pilot samples. Median/P05/P95 were 0.589227/0.476946/0.665368; no image exceeded the saturation criterion. Visual checks passed.
4. Keep the same scene and sampling settings, append 100 distinct samples, and analyze all 200. Median/P05/P95 were 0.588852/0.444187/0.656017; saturation criterion remained 0%. Final numeric targets and sampled visual review passed, then freeze the config.

There was **no exposure retuning between the 100- and 200-image analyses**. The final 200 include the first 100; they are not two independent pilot datasets. Do not invent intermediate failed exposure rounds or use the handout's reference pilot failures as this project's measurements. Raw analysis files contain generic pending visual-review fields; use the separate visual-review and calibration-completion records for the actual final gate.

## Suggested report tables and figures

- Fixed-scene/render settings and the complete sampling-range table from README.
- The two-row calibration table plus final pilot contact sheet; smoke/floor/orientation comparisons can document the actual fixes if space permits.
- Formal split counts, brightness median/P05/P95, saturation counts and camera-elevation ranges from the dataset summary.
- Empirical distributions for camera elevation/radius/focal length, ambient, roughness, light count and active-light energy/size. Histogram counts and edges are saved; charts can be formatted later without new rendering or sampling. Full position/quaternion/color distributions are also available.
- Five sample IDs and individual PSNR values, with the formula `-10*log10(mean((original-rerender)^2))`, RGB range 1, full 512x512 resolution, and no linearization or alpha.
- State visual-review scope: full numerical checks on 12,500 pairs; formal thumbnail review on 146 unique samples, rather than a claim that every full-resolution image was visually inspected.

## Standalone analysis: passed

The handout explicitly says analysis should run outside Blender. Earlier analyses used Blender's CPU image loader to preserve 16-bit values. No problem with the data has been demonstrated, but that execution method differs from the Setup instruction.

The verifier ran with the **standalone Python interpreter** shipped in the existing Blender installation, using Python 3.11.13, NumPy 1.26.4 and OpenImageIO 3.0.9.1, with no `bpy` import or Blender process. Local tests passed for native 16-bit precision, color/order preservation, the strict saturation threshold and one-quantization-step PSNR. The user supplied the complete passing remote result; it is preserved in [part1_external_result.reported.json](part1_external_result.reported.json) as a transcription, rather than an independently downloaded or hash-verified original file.

The job decoded all 12,500 formal PNG/JSON pairs with 12,500 distinct seeds, recomputed all 124 parameter distributions, confirmed the 100/200 pilot statistics, and passed all five existing re-render comparisons. The maximum per-image mean difference from the previous loader was `6.17052309248578e-9`; all displayed six-decimal brightness summaries remain unchanged. Original images and JSON were unchanged. The original result, request and job log remain under `outputs/part1_external_audit/`; frozen rendering sources and earlier results are preserved.

Use **native uint16 PNG /65535 in float64, without color transformation or alpha**, as the final report's pixel-measurement method. This replaces the earlier float32-loader PSNR values for report purposes:

| Train ID | Native-integer PSNR (dB) |
|---|---:|
| 979 | 115.148439 |
| 547 | 115.431364 |
| 6492 | 115.624191 |
| 1917 | 115.123268 |
| 9940 | 115.347749 |

The minimum is 115.12326759658993 dB. Maximum absolute channel difference is `1/65535`, exactly one native 16-bit quantization step. The result references request SHA-256 `84c417306de7a2b4cc275941095ef11984d2a0605306e5df6547d5cb3d1ff542`.

To reproduce this check in the cluster project:

```bash
bash cluster/submit_part1_audit.sh
# After the job finishes:
cat outputs/part1_external_audit/result.json
```

This passing external audit closes the execution-method gap. No new downloads, package installations or scene renders were required.

## Items belonging to Part 2 / final assembly

The final typeset report and distribution charts are not assembled yet. They can be produced from saved evidence. E7.1 network timing passed (971879); E7.2 Cycles timing/comparison passed (972256); E7 is complete. Cycles means are 1.301536714 s/image at 128px and 4.550374798 s/image at 512px, with the latter labeled as a different-resolution reference. See the [review](speed_cycles_972256.review.json). E4.1 ground-truth rendering/native audit and sampled visual review passed (973453, 96 rendered frames / 12 inspected views); E4.2 predictions/metrics passed (975301); E4.3 plot/video generation and automated checks passed (975549, 40 seconds, 22 tests without skips); local integrity/full decoding, CSV verification and static visual review passed, and the user confirmed complete playback without obvious abnormalities. E4 is complete; original generation-time records remain unchanged. See the [automated media review](orbit_media_975549.review.json) and [local review](orbit_media_975549.local.json). See the [numerical review](orbit_predictions_975301.review.json). See the [record review](orbit_ground_truth_973453.review.json) and [visual review](orbit_truth_visual_973453.local.json). These are Part 2 tasks, not missing Part 1 experiments. Existing chunk timing includes job/process/setup costs and should not be presented as isolated per-image Cycles rendering latency.

Submit the report and E4 video, not the raw dataset image files. Sample contact sheets or qualitative figures embedded in the report provide visual evidence.
