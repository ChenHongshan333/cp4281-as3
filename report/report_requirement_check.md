# REPORT.md requirement check

**Checked:** 2026-10-19. **Authority:** local [assignment3.md](../assignment3.md). **Result:** all explicitly required report content is present in [REPORT.md](../REPORT.md); no mandatory report-content omission was identified.

This checks the current Markdown report, including the documented optional attempt and its added contents navigation. Part 1 and Part 2 through E7 retain their checked experimental content; their numerical audit is retained. Optional tables were compared with saved records at displayed precision. The final 27-page PDF and two actual MP4 files are prepared in `as3_submission/`; export checks are recorded separately in [submission_package_check.json](submission_package_check.json). This does not record an upload.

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
| Submission: report and E4 video; exclude raw dataset images | `as3_submission/REPORT.pdf` and both E4 MP4s; original dataset excluded, ten report figures embedded | Prepared; actual upload not recorded |
| Optional tasks | Separate Remove artifacts section: diagnosis, refiner architecture/loss, 5,000-step training and EMA selection, paired validation metrics/grid diagnostic, two reviewed figures and limitations | Attempt documented; successful removal not demonstrated; no optional test/OOD or higher-resolution claim |

## Asset and numerical verification

- All **58 local links** resolve, including **ten embedded figures**: one final-pilot contact sheet, six E3 pages, the E4 PSNR plot, and two optional before/after figures. Image payloads decode and captions are numbered 1-10.
- The six E3 pages represent **eight random and four worst samples for each model**, with truth/prediction/error x4 in every row. Their IDs and supplied local artifacts match the saved E3 selection/review records.
- Both E4 MP4 payload hashes match the reviewed manifest. Each is 96 frames / 12 fps / 8 seconds. Prior full decoding/static review and explicit user playback confirmation remain recorded.
- Displayed pilot/split statistics, empirical training distribution rows, five re-render PSNRs, E1/E2/E5 tables, E4 scores, E6 PSNRs and E7 latencies match saved results at the displayed precision. Derived PSNR differences, temporal reduction and speed ratios are consistent.
- Optional PSNR/SSIM/LPIPS/L1, metric changes, per-image improvement counts and boundary/interior means/excess/ratio agree with evaluation 979252. Selected step 5,000 and training settings match 979063 and the frozen implementation. No measured result was changed.
- Optional figures match the locally verified review manifest. The 13-member ZIP, all 1,000 paired rows, baseline pixel identity and all six PNGs were checked during the completed local review. Clear grid removal was not observed.
- The report distinguishes validation selection-set measurements from mandatory test/OOD results. Slightly better PSNR/LPIPS/L1, slightly worse SSIM and larger absolute residual-gradient errors are all disclosed; the smaller boundary/interior ratio is not presented as successful removal.

The handout does not require a specific report format/page count, extra experiments, training-curve plots, statistical significance tests, code/checkpoint uploads or optional tasks. Empirical distribution tables satisfy the stated statistics/distributions content requirement; no specific histogram figure is mandated.

## Delivery boundary

The final PDF embeds all ten image assets, with pixel identity checked against the source figures. Its single-page contents has correct page references and internal links; body text and captions are justified. All 27 rendered pages were visually inspected, with higher-resolution checks of the contents, orbit formula/chart and optional formula/settings. The two copied MP4 hashes match the previously decoded and playback-reviewed originals. The submission folder contains exactly those three files, without raw dataset images, caches or weights. Actual upload remains the owner's next action. This preparation performed no new experiments, downloads or installations. All experiment sources and recorded measurements remain unchanged.
