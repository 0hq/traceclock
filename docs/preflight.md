# Checking a case before analysis

Run the preflight command from the environment you intend to use for the investigation.

```sh
traceclock validate case.json
```

A successful check exits with code 0. An invalid case exits with code 2. Fix the reported issues and repeat the check before running `traceclock run case.json -o report`. The ordinary runner still isolates step failures, so preflight is optional.

The check reads the local case, examines the filesystem and verifies requested model files against their pinned sizes and SHA-256 digests. It makes no downloads, decodes no media, loads no model weights into an inference engine and creates no report. Model directories shared by multiple steps are verified once per model type and path. Use trusted cases and stable inputs.

- Check step IDs, method names, required options and spelling. A likely correction such as `reference` for `refrence` appears next to the affected step.
- Resolve paths relative to the case. A sync reference is a file. A landmark, sensor, cue or cloud reference is a directory. A cloud directory needs `frames.csv`.
- Use `@step-id/filename` for a possible output of an earlier step. For example, an OCR step can read `@page/rectified.png` after a document step called `page`. An anchor must precede its sync step and refer to the same source as that step's reference.
- A landmark `embedding_cache` must be a local index for the current gallery and verified model. Preflight checks its descriptors and the source photo hashes. Generated step artifacts cannot serve as an index.
- Enable `harmonic_bank` only on audio without a fixed harmonic. `review_noisy` requires a calibration file and a grid reference.
- Check selected numeric ranges, UTC search settings and model configuration. The aircraft preset permits a hop of 1–5 seconds, while the general sound model allows 1–10 seconds.

Preflight checks package discoverability. It cannot establish driver compatibility, device capacity, media integrity, CSV content, clock independence or the quality of a resulting match. A referenced artifact or anchor may be unavailable after an inconclusive analysis. Review the output and [verify the completed report](integrity.md) separately.
