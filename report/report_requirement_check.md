# REPORT.md requirement check

**Checked:** 2026-10-19. **Authority:** local [assignment3.md](../assignment3.md). **Result:** all explicitly required report content is present in [REPORT.md](../REPORT.md); no mandatory report-content omission was identified.

This checks the completed Markdown report, superseding the earlier pre-draft readiness conclusion about an absent report. It does not record a final upload or verify a future PDF export.

| Requirement | Location in REPORT.md | Result |
|---|---|---|
| 1.6 Generator/sampler: parameter ranges, sampling methods and rationale | 1.1-1.3: fixed scene, all proposal ranges, derived orientations, framing rejection, power scaling, seeds and complete JSON records | Present |
| 1.6 Dataset statistics and distributions | 1.5: all split sizes/brightness/saturation/elevation summaries, accepted training parameter means/standard deviations/quantiles and light-count distribution | Present |
| 1.6 Calibration log, round by round | 1.4: smoke/floor correction, orientation diagnostics, 100-image pilot and unchanged extension to 200; target/result table and contact sheet | Present |
| 1.6 Reproducibility check | 1.5: five random training IDs, all five native-precision PSNRs, formula, measurement method and one-quantization-step difference | Present |
| OOD: one changed proposal, independent seeds and justification | 1.2-1.3 and E5: elevation 12-50 to 60-70 degrees; other rules preserved; higher-viewpoint extrapolation rationale | Present |
| 2.1 Input encoding and unit checks | 2.1: all 62 entries, fixed constants, D=4.8, actual power 22.5-180 W, canonical quaternion, zero slots, OOD behavior and full-record checks | Present |
| 2.2 Low-pass cache, array types, 128px training, 64px diagnostics, no augmentation | 2.2 | Present |
| Required model 1 architecture | 2.3: seven conditions, 1,024 queries, ten blocks, width/heads/normalization, patch head and parameter count | Present |
| 2.6 Model 2 architecture and design rationale; different family, at most 50M | 2.3: masked light-set encoder, FiLM, spatial stages/residual convolutions, 17,466,499 parameters and rationale/limits | Present |
| 2.6 Training settings for both models | 2.4: objective/ranges, optimizer, schedule, precision, batch, steps, EMA, clipping and seed | Present |
| 2.6 Training process | 2.4: fresh separate runs, diagnostics/profiling, recovery, train/validation scope, completion, validation-selected steps/scores and fixed test evaluation | Present |
| E1 for both models and both trivial predictors | E1: PSNR/SSIM/LPIPS table; evaluation convention defines metrics and both training-only baselines | Present |
| E2 for both models, all light counts and group sizes | E2: eight model/group rows, three metrics and counts | Present |
| E3: at least eight random plus four worst per model, three panels | E3: six embedded pages, twelve selected rows per model, specified IDs/selection and fixed error x4 | Present |
| E4 ground truth protocol | E4: first two-light test ID 1, unchanged illumination/material, exact orbit angles/fixed camera/zero roll, rendering and identical cache preprocessing | Present |
| E4 predictions and required submission evidence | E4: both 96-frame predictions, per-frame PSNR figure, both temporal errors and formula, links to both reviewed three-panel videos | Present |
| E5: full OOD metrics beside test | E5: all model/baseline metrics side by side and interpretation | Present |
| E6: reverse active light slots on eligible test scenes; before/after/paired PSNR for both | E6: all three requested PSNRs, 746-scene scope and floating-point/cap interpretation | Present |
| E7: batch-1 and batched network ms/image compared with Cycles s/image | E7: both model/batch cases, hardware, method, direct 128px Cycles and separately labeled 512px reference | Present |
| 2.6 Clear comparison of both models | E1-E7 discussion and 2.6: quality, generalization, temporal behavior, permutation sensitivity, speed and limitations | Present |
| Submission: report and E4 video; exclude raw dataset images | 2.6 and accompanying local MP4s; original dataset excluded, selected report figures embedded | Ready content/media; final delivery pending |
| Optional tasks | 2.6 explicitly does not claim optional artifact-removal or higher-resolution work | Not a mandatory gap |

## Asset and numerical verification

- All **46 local links** resolve, including **eight embedded figures**: one final-pilot contact sheet, six E3 pages, and the E4 PSNR plot.
- The six E3 pages represent **eight random and four worst samples for each model**, with truth/prediction/error x4 in every row. Their IDs and supplied local artifacts match the saved E3 selection/review records.
- Both E4 MP4 payload hashes match the reviewed manifest. Each is 96 frames / 12 fps / 8 seconds. Prior full decoding/static review and explicit user playback confirmation remain recorded.
- Displayed pilot/split statistics, empirical training distribution rows, five re-render PSNRs, E1/E2/E5 tables, E4 scores, E6 PSNRs and E7 latencies match saved results at the displayed precision. Derived PSNR differences, temporal reduction and speed ratios are consistent.
- Two scene-table descriptions were clarified during this check: floor Principled BSDF and camera 36 mm sensor width with horizontal sensor fit. No experimental result was changed.

The handout does not require a specific report format/page count, extra experiments, training-curve plots, statistical significance tests, code/checkpoint uploads or optional tasks. Empirical distribution tables satisfy the stated statistics/distributions content requirement; no specific histogram figure is mandated.

## Delivery boundary

The Markdown report references existing local image assets. A submission/export must preserve or embed those figures; copying `REPORT.md` alone to another directory does not package them. The two MP4s must accompany the report as actual files; hyperlinks alone are not video submission. No raw dataset tree should be included. Actual upload and visual verification of a future exported report remain separate from this content check. No new training, rendering, download or installation was performed.
