# Submission readiness audit

Checked on **2026-10-19** against the complete local [assignment3.md](../assignment3.md), including sections 1.6, 2.6 and Submission.

**Conclusion: required experiments and E4 media are complete; the submission is not ready because the final report has not been assembled.** Existing README/evidence records and the two E3 comparison PDFs are supporting material, not the complete report. No additional mandatory training or rendering was identified by this audit.

The handout requests **a report and the E4 orbit video**, and explicitly excludes dataset images. It does not specify a report file format, page limit, ZIP layout, code upload or checkpoint upload. PDF is a practical report format, not an additional handout requirement. Both models must be covered; the two existing MP4s provide their respective E4 comparisons. Deadline stated in the handout: **October 19, 2026, 23:59**. No upload receipt or completed submission is available in this workspace.

## Experiment and evidence coverage

| Handout requirement | Audit result | Evidence |
|---|---|---|
| Setup: supported Blender, Python/PyTorch/CUDA, analysis outside Blender | Complete | Existing Blender 5.0.1; validated vipe Python 3.10/PyTorch 2.7/CUDA environment; [Part 1 independent audit](part1_external_result.reported.json) |
| 1.1 Fixed scene, normalized upright dragon on floor, prescribed Cycles/AgX/RGB16 settings | Complete | [Frozen configuration](../calibration/scene_config.json), generator, [Part 1 audit](part1_readiness.md) |
| 1.2 Parameter ranges/distributions, camera coverage/framing, above-floor cameras/lights | Complete; explanation must appear in final report | Frozen config/sampler and measured distributions; distinguish uniform camera proposals from accepted samples after rejection |
| 1.3 Per-image complete JSON and reproducibility | Complete | Independent audit of all 12,500 pairs and distinct seeds; five JSON re-renders |
| 1.4 Smoke, calibration log and final pilot of at least 200 | Complete; report presentation pending | Five smoke images; orientation/floor fixes; 100-image pilot extended to 200 under the same settings; final median/P05/P95 0.588852/0.444187/0.656017, saturation failure fraction 0%; [calibration record](../calibration/result.json) |
| 1.5 Train/validation/test/OOD counts | Complete | 10,000 / 1,000 / 1,000 / 500; [independent result](part1_external_result.reported.json) |
| 1.5 OOD changes only one parameter and has separate seeds | Complete; rationale must appear in report | Camera elevation proposal 12-50 degrees to 60-70 degrees; other proposal rules unchanged |
| 1.5 Five random training JSON re-renders, PSNR above about 40 dB | Complete | IDs 979/547/6492/1917/9940; native uint16/65535 float64 PSNR 115.123268-115.624191 dB; originals preserved |
| 2.1 Exact 62-dimensional encoding and required unit checks | Complete | [Encoder](../encoding.py), tests and full metadata/cache validation; D=4.8, canonical quaternions, zero empty slots, fixed training constants, actual energy bounds 22.5-180 W |
| 2.2 One-time low-pass 128px cache, uint8 images and N x 62 inputs, no augmentation | Complete | [Cache result](cache_build_result.reported.json), 12,500 pairs, native RGB16 area averaging before final uint8 quantization |
| 2.3 Required query-token model | Complete | 7 condition tokens, 1,024 queries, 10 blocks, width 384, 6 heads, Q/K RMSNorm; 24,693,040 parameters |
| 2.3 Different model 2, at most 50M parameters | Complete; design rationale must appear in report | FiLM convolutional decoder with masked light-set pooling, 17,466,499 parameters; no attention or independent output patches |
| 2.3 Deterministic single-forward RGB output | Complete | Both model correctness checks and repeated evaluation checks; 3 x 128 x 128 output |
| 2.4 Training, EMA, validation checkpoint selection | Complete | Both 40,000-update jobs; batch 64, prescribed loss/AdamW/schedule/EMA; validation every 2,000; [training completion](training_completion_969358_969359.reported.json), configs and readiness record |
| E1: PSNR/SSIM/LPIPS-VGG and both trivial predictors | Complete for both models | [Metrics](evaluation_metrics_971300.reported.json); full test split plus mean-training-image and nearest-training-input baselines |
| E2: Metrics and counts for each light count | Complete | [Group table](evaluation_light_counts_971300.reported.csv); test groups 254/253/264/229 |
| E3: At least 8 random and 4 worst triptychs per model | Complete; embed all required selections in final report | [Generation](qualitative_generation_971455.reported.json), [local review](qualitative_review_971455.local.json); six reviewed pages across both models |
| E4: Prescribed two-light scene and 96 fixed-camera orbit samples | Complete | First two-light test ID 1; 0 to 356.25 degrees in 3.75-degree increments; fixed radius 4.1, elevation 31 degrees, focal length 45 mm; [ground truth](orbit_ground_truth_973453.reported.json) |
| E4: Both predictions, triptych videos, per-frame PSNR plot, temporal error | Complete; include plot and E_temp in report, deliver both videos | [Numerical result](orbit_predictions_975301.reported.json), [completed media review](orbit_media_975549.local.json); each MP4 96 frames / 12 fps / 8 seconds; 95 adjacent pairs without closing pair |
| E5: OOD metrics beside test metrics | Complete | Same frozen EMA models and training encoding constants; full 500-image OOD scores in E1/E2/E5 result |
| E6: Active light reversal, before/after/paired prediction PSNR | Complete for both models | [Permutation result](permutation_971699.reported.json); all 746 eligible test scenes; describe 120 dB as the metric cap, not exact bitwise equality |
| E7: Single-image/batched network latency versus Cycles | Complete | [Network timing](speed_network_971879.compact.reported.json), [Cycles comparison review](speed_cycles_972256.review.json); use direct 128px Cycles for matched-resolution comparisons; label 512px separately |
| Optional artifact removal / higher resolution | Not performed or claimed; not required for base submission | No extra experiments needed to satisfy mandatory deliverables |

## Remaining work for the required report

| Required report content | Material ready | Remaining action |
|---|---|---|
| 1.6 Generator/sampler and justification of ranges/distributions | Config, source and [Part 1 writing evidence](part1_readiness.md) | Write the explanation, including energy scaling, framing rejection and OOD rationale |
| 1.6 Dataset statistics and distributions | Split summaries and 124 stored parameter histograms | Present readable statistics/distributions as tables and/or figures; the final presentation is not assembled |
| 1.6 Round-by-round calibration | Smoke/floor/orientation records and 100/200-image pilot statistics | Explain the actual sequence; the 200-image pilot includes the first 100, with no exposure retuning between them |
| 1.6 Re-render reproducibility | Five individual native-precision PSNR measurements | Include IDs, all five PSNRs and measurement method |
| 2.6 Model architecture and model 2 design rationale | Both implementations and parameter counts | Explain FiLM conditioning, shared light pooling and spatial convolution, and compare observed tradeoffs without claiming a causal ablation |
| 2.6 Training settings and training process | Frozen configs, completion records, recovery/profile checks and selected EMA identities | Describe both runs and validation-based selection, including FiLM best step 22,000 versus query-token 40,000 |
| 2.6 Evaluation results E1-E7 for both models | All numerical/qualitative/media evidence complete | Assemble tables, all E3 examples, orbit PSNR curve/E_temp and a clear comparison/discussion |

The only PDFs found in the audited report/artifact locations are the two three-page E3 comparison sheets. They do not cover the other required report sections. No final report document or final delivery directory was found. A ZIP is not required by the provided handout; organizing the final files is still pending.

## Ready media

- [Query-token video](../outputs/orbit_review/e4_media_975549/query_token_orbit.mp4): 1,893,158 bytes.
- [FiLM video](../outputs/orbit_review/e4_media_975549/film_conv_orbit.mp4): 2,047,985 bytes.
- [Per-frame PSNR plot](../outputs/orbit_review/e4_media_975549/orbit_psnr.png), with a vector SVG beside it.
- Orbit mean PSNR / E_temp: query-token **39.260050 dB / 0.003945931**; FiLM **32.830981 dB / 0.005878165**.

The approved local bundle and all payload hashes match. Local decoding reproduced all 192 delivery-frame RGB hashes; score CSVs reproduce both saved summaries. Static plots/contact sheets/keyframes passed review. The user explicitly confirmed both clips play completely without obvious abnormalities. This is not a claim of universal flicker-free rendering.

## Audit limits and submission boundary

This audit used local source/configuration, copied artifacts and previously preserved user-reported cluster results; it did not reconnect to the cluster or rerun experiments. It verified **38 recorded experiment source hashes**, required result coverage/counts, weighted E1/E2/E5 summaries, E3 selection/file coverage, training completion/configuration, final pilot targets, re-render counts/PSNR and final video hashes. [Machine-check record](submission_audit_20261019.json).

The older cache job 962507 still has no final Slurm accounting captured in README. Its PASS result and completed array checks are present, and the caches were subsequently used by successful training/evaluation. Missing scheduler bookkeeping is not an identified missing assignment experiment or a reason to rebuild data.

Final submission should contain the complete report and both E4 MP4s. Include required visual examples and the orbit plot within the report. Do not include raw dataset PNG/JSON trees, cached arrays, pretrained weights, FFV1 masters or the whole working directory. Source/checkpoint upload is not requested by this handout. The grading table also lists an oral test; this is separate from the report/video file deliverables.

No report drafting, final packaging or upload was started by this audit. Await the next authorized step.
