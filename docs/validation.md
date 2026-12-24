# Validation and improvement plan

Traceclock supports supervised archival review. It does not certify a recording, identify a person, establish physical presence or replace the original evidence. The project has no agency accreditation, known general error rate or independent validation for courtroom use. Every result depends on the inputs, search domain and provenance of the references.

## Before relying on a result

1. Keep the original and work on a copy. Record who obtained it, how, when, under what rights and from which device. Record transcoding, edits, time zone, reference coverage and known clock drift.
2. Plan the candidate sites, date ranges, preprocessing and acceptance rule before searching. Run [preflight](preflight.md). For unknown or large inputs, use an isolated unprivileged environment with restricted network access and external CPU, memory, runtime and disk limits. [Decoder limits](media.md) cover only part of a run.
3. Hold out a second interval and a genuine negative. Report failed and contradictory searches. Duplicate audio, a shared timestamp, two harmonics, copied files and model variants of one photograph can all share the same error.
4. Inspect the strongest alternative and the underlying measurements. Ask a second reviewer to check important digits and alignment choices without seeing the preferred hypothesis. Separate measured offsets from inferred absolute time.
5. Record the [manifest hash](integrity.md) outside the output directory. Verify the sealed report and trusted original case after transfer. A matching hash says nothing about the source before ingestion or the truth of a proposed interpretation.

The runner combines only accepted time-bearing results. A single available ENF or sync offset, a single testable Doppler time, self-alignment and model suggestions cannot cast independent clock votes. Byte-identical time references and anchor chains share a group even if relabelled. Group labels still matter for different encodes and dependent observations. Anchored sync retains both immediate and upstream reference hashes. It adds known local and upstream timing allowances conservatively. Unknown upstream uncertainty stays unknown. These allowances are not statistical confidence intervals.

## Current evidence and priorities

P0 denotes a potential source of wrong attribution. P1 denotes coverage or calibration work. P2 denotes throughput and usability work. Each row identifies a condition to test before promoting an experimental output into stronger evidence.

| Area | Observed behavior or limit | Priority and next check |
| --- | --- | --- |
| [Audio and light ENF](calibration.md) | The [field trial](field-enf.md) found 47/88 full recordings within five seconds with six harmonics versus 22/88 by default. The default did better on two-minute windows. | P0. Test unseen 60 Hz sites, longer archives, rolling shutters and variable frame rates. Keep entire devices and dates out of development. |
| [Reference reconstruction](cases.md) | A shared re-broadcast or common post-processing can make two sources agree. | P0. Require independent source lineages and measure performance against a withheld utility log. |
| [Doppler](doppler.md) | Synthetic assignment and coverage checks exercise competing flights and track gaps. Field location accuracy remains unmeasured. | P0. Blind-test synchronized public flybys at known sites. Include wind, unknown temperature, turns, multiple aircraft and a missing true track. |
| [Sounds](sounds.md) | Priority found 23/32 aircraft clips and flagged one of 16 wind clips. Household appliances caused 20 false priority flags in 160 new negatives. | P0. Measure false flags per hour on long outdoor recordings. Include household motors and an independent archive. |
| [Synchronization](sync-performance.md) | Two excerpts from a UK broadcast agreed to one sample. Common source material cannot independently date it. | P1. Test splices, reverb, analog speed variation and duplicated programs. Measure signed timing error by device and codec. |
| [Cues and events](cues.md) | Template repeats and schedule duplicates can point to the wrong occurrence. | P0. Include wrong-day timetable and delayed broadcast controls. |
| [Sky](context.md) | Shadow and star fits depend on orientation, lens and measurement assumptions. | P1. Vary each assumed angle within measured bounds and report all surviving times. |
| [Weather, tides and clouds](weather.md) | Local measurements need not represent a distant station. Cloud fits depend on height. | P1. Validate against unseen stations and dates, then repeat with alternate cloud heights and incomplete coverage. |
| [Document and OCR](ocr.md) | Extra digit checks reduced wrong suggestions from 76 to 29 across 630 fresh degraded lines. One remaining error changed a digit. | P0. Double-transcribe held-out pages and score substitutions, deletions and missed regions separately. Handwriting is unsupported. |
| [Landmarks](landmark-model.md) | Both pairs in a small public photo check passed geometry. Both became inconclusive after the matching references were removed. | P1. Add repeated architecture, signs and near-duplicates from different places. P2. Measure cache savings on larger galleries. Two OpenCV queries gave identical rankings with a verified index. |
| [Motion](vision.md) | The synthetic trial recovers 6 m/s on a planar surface with known scale. | P1. Measure parallax, calibration and frame-time error against physical ground truth. |
| [Sensor and metadata](vision.md) | EXIF is editable. Noise correlation can reflect processing, compression or scene content. | P0. Test unrelated cameras of the same model and independent scenes. Keep results exploratory. |
| Operations | Local files, bounded FFmpeg decoding and step rollback. A failed or interrupted process can leave an incomplete run. | P0. Treat any report without a valid manifest as incomplete. Test under low storage, constrained memory and concurrent ingestion before deploying a service. |

## Reproduction

Install the development and model extras in a clean checkout. Use [the model setup](../README.md#add-local-models) to create the three verified directories. Run `bash benchmarks/models.sh models cpu` or `bash benchmarks/models.sh models cuda` to require real model inference. The GPU mode exercises CUDA for DINOv2, AST and ENF. OCR uses ONNX Runtime on CPU. Use [the hardware benchmark](performance.md) to time only the grid matcher. Measurements under [v0.2.0](https://github.com/0hq/traceclock/releases/tag/v0.2.0) apply to that version.

Use [the archive evaluation](calibration.md) and [the five-fold sound evaluation](sounds.md) separately. Report preprocessing, test set size, held-out source identity, thresholds, accepted errors, abstentions and run failures. Never pool per-window correlations into a probability that a historical hypothesis is true.
