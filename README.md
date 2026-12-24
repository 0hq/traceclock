# Traceclock

[![Tests](https://github.com/0hq/traceclock/actions/workflows/test.yml/badge.svg)](https://github.com/0hq/traceclock/actions/workflows/test.yml)
[![MIT](https://img.shields.io/badge/license-MIT-08776c)](LICENSE)

**When and where was this recorded?** Traceclock is a Python toolkit for comparing historical audio, video and photographs with independent records. It can follow the changing pitch of electrical hum, compare an aircraft flyby to archived flight tracks, or measure how fast a car moved across a frame.

A case joins those measurements on one UTC timeline. You get an offline HTML report, JSON, source hashes and the underlying traces. The report flags conflicting clocks and keeps inconclusive searches visible.

## Try it in a minute

Use Python 3.11 or newer in a fresh virtual environment. Install the tagged version from GitHub.

```sh
python -m pip install "traceclock @ git+https://github.com/0hq/traceclock.git@v0.4.0"
traceclock demo -o harbor
```

Open **harbor/report/index.html**. Two methods should find the planted start at 20:03:20 UTC. An unrelated control should be inconclusive. Edit `harbor/case.json` and rerun with `traceclock run harbor/case.json -o second-run`. Choose an empty output directory each time.

![Report showing two independent clocks and a normalized signal comparison in the synthetic harbor trial](docs/demo.png)

## Start with one file

```sh
traceclock scan interview.mp4 -o first-look
traceclock scan street.jpg --gallery reference-photos -o street
traceclock scan excerpt.wav --reference-audio broadcast.wav --start 1973-10-01T16:00:00Z -o radio
```

Scan detects available streams and creates an editable case. By default it examines photos for embedded metadata and tests recordings for 50 and 60 Hz signatures in sound and light. A date requires a time reference. A photograph search needs a local gallery with overlapping visual details.

For a Great Britain clip believed to be from March 2020, download that month's one-second grid reference and test it locally.

```sh
traceclock fetch neso --month 2020-03 -o grid.csv
traceclock scan interview.mp4 --nominal 50 --grid grid.csv -o grid-check
```

Analysis works on local files. The explicit `fetch` and `models fetch` commands download public reference data and pinned model files, respectively. No cloud account or API key is required. FFmpeg is supplied by imageio-ffmpeg on supported platforms. Set `IMAGEIO_FFMPEG_EXE` to use an installed binary.

For longer, noisy recordings, try the experimental [six-harmonic tracker](docs/field-enf.md). It combines evidence from several hum frequencies before consulting the reference. On 88 full field recordings it found 47 starts within five seconds versus 22 with the default. The default worked better on two-minute excerpts. Record every configuration you try.

```sh
traceclock scan interview.mp4 --nominal 50 --grid grid.csv --harmonic-bank -o six-harmonics
```

## Search many recordings

Compile one or more disjoint grid files once, then compare exported ENF traces without decoding the original media again. Use an empty destination for each run.

```sh
traceclock compile-grid grid.csv --nominal 50 -o grid.npy
traceclock match-grid clip-a/enf.csv clip-b/enf.csv --nominal 50 --grid grid.npy -o matches.csv
```

The [negative-control workflow](docs/calibration.md) can also return review-only leads for noisy traces. These stay out of the timeline.

The CPU implementation is the default. With CUDA-enabled PyTorch installed, add `--device cuda` to `match-grid` or `scan`. Only ENF peak search runs on the GPU. See [device setup, benchmarks and controls](docs/performance.md), [grid storage](docs/enf-io.md) and [matching edited broadcasts](docs/sync-performance.md).

## Add local models

Use the extras you need. From a checkout, install the packages and explicitly fetch the model files. The runner checks every model file against its pinned size and SHA-256 and never fetches weights during analysis.

```sh
python -m pip install -e ".[landmark,ocr,sounds]"
traceclock models fetch landmark -o models/landmark
traceclock models fetch ocr -o models/ocr
traceclock models fetch sounds -o models/sounds
traceclock index-gallery photos --model-dir models/landmark -o photos.tcidx
traceclock scan plaza.jpg --gallery photos --landmark-model models/landmark \
  --embedding-cache photos.tcidx -o plaza
traceclock scan page.png --ocr-model models/ocr -o reading
traceclock scan interview.mp4 --sounds-model models/sounds --aircraft -o listen
```

[Photo retrieval](docs/landmark-model.md) orders a local gallery with DINOv2, then checks geometric correspondences. [PP-OCRv5](docs/ocr.md) shows the source crops and withholds unstable readings. The [audio classifier](docs/sounds.md) suggests windows to inspect. Model scores alone never establish a UTC time or location. For a generated example, run `python examples/vision_demo.py photos-demo --models models` followed by `traceclock run photos-demo/case.json -o vision`.

## Verify a case

```sh
traceclock validate case.json
traceclock run case.json -o report --strict
traceclock verify report --case case.json
```

[Preflight](docs/preflight.md) checks paths, step references and options. Strict mode runs preflight first and returns exit code 3 on inconclusive steps or conflicting clocks. Step errors return 1, invalid requests return 2. The report includes a manifest. Save its digest separately, then [verify the original inputs and output files](docs/integrity.md) against it. A successful verification establishes consistency with the saved digest. It cannot authenticate the original recording.

Read the [validation and improvement plan](docs/validation.md) for measured failure modes, [negative controls](docs/calibration.md) for archive-specific grid tests, and [media limits](docs/media.md) for resource settings.

## Choose the evidence

| Method | Inputs and result |
| --- | --- |
| [enf](docs/enf.md) | Extract electrical network frequency from audio or light flicker. Compare with a grid CSV or compiled archive. Supports calibrated rolling shutter. |
| [archive](docs/cases.md#build-a-provisional-grid-reference) | Build a provisional grid reference from agreeing intervals of independently timed recordings. |
| [doppler](docs/doppler.md) | Rank candidate times and public recording sites from one or more flybys and historical aircraft tracks, including sound propagation delay. |
| [sync](docs/cases.md#align-recordings-and-traces) | Find a clip in a longer broadcast, crowd recording or continuous numeric trace such as a seismic channel. Test constant clock drift. |
| [sounds](docs/sounds.md) | Shortlist audio events for review, with an aircraft preset and a wind comparison. |
| [cues](docs/cues.md) | Locate repeated waveform templates such as station announcements or clock signals. |
| [events](docs/cases.md#scheduled-events) | Align observed labels and offsets to a timestamped timetable. |
| [sky](docs/context.md#sky) | Rank times using shadow length and direction, planets, the Moon, Sun or identified stars. |
| [environment](docs/weather.md) | Search weather observations, tide predictions or other timestamped numeric records. Download IEM and NOAA data. |
| [cloud](docs/context.md#cloud) | Compare a labelled sky image with georeferenced cloud masks under assumed heights and camera geometry. |
| [ocr](docs/ocr.md) | Inspect English printed text with crop agreement, digit checks and traceable source regions. |
| [document](docs/vision.md) | Rectify a page or planar reflection, register exposures, stack them, and compare printed layouts. |
| [motion](docs/vision.md) | Track an image point through video with optional stabilization and ground-plane speed calibration. |
| [landmark](docs/vision.md) | Match shared visual features to local reference photographs and inspect the correspondences. |
| [sensor](docs/vision.md) | Compare image-noise residuals against reference images and shifted controls. Exploratory digital-camera evidence. |
| [metadata](docs/context.md#metadata) | Read available EXIF times, explicit offsets, camera fields and GPS as unverified leads. |

## Investigations to reproduce

- **Napa weather.** From a checkout, run `traceclock fetch weather --station APC --start 1996-01-01 --end 1996-01-31 -o examples/weather.csv`, then `traceclock run examples/napa.json -o napa`. Compare four Friday afternoons using explicit, hypothetical cloud conditions. This cannot date a wallpaper on its own.
- **An erased tape.** [Archive recipe](examples/archive.json) shows how to compare independently dated 60 Hz recordings, keep agreeing blocks and search a third excerpt. The dates and paths are placeholders. Identifying an erasure time would require surviving contemporaneous hum and a reliable time reference.
- **A page, a scene and a moving vehicle.** Run `python examples/vision_demo.py photos` then `traceclock run photos/case.json -o vision`. The generated controls include three obscured views of one page and a marker moving at 6 m/s.
- **Check a real grid archive.** [Reproduce the numerical positive and withheld-date controls](docs/enf.md#reproduce-an-integration-check) against a month of British grid data.

## Combine methods

Use the [case guide](docs/cases.md) for shared clocks, automatic time transfer between recordings, and chaining outputs into later steps. You can also call the same runner from Python.

```python
from traceclock import run_case

report = run_case("harbor/case.json", "review")
print(report["timeline"])
```

## What a result means

Version 0.3 is intended for supervised research and review. Thresholds are heuristics. There is no measured general accuracy on historical footage. A plausible wrong match can survive incomplete archives, repeated content, uncertain camera timing, dubbed audio or analog transfer artifacts. A match may date a copy. Test a held-out segment and unrelated controls. Preserve the original material and verify conclusions with independent sources.

Use trusted local cases, files you have permission to analyze and public or consented locations. Reports can contain filenames, GPS coordinates and derived images. Review them before sharing. Resource use scales with decoded duration and the reference search. Start with short continuous clips.

## Development

```sh
git clone https://github.com/0hq/traceclock.git
cd traceclock
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check .
python -m build
```

See [contributing](CONTRIBUTING.md) for validation expectations. [MIT](LICENSE) covers this project's code. Reference archives and third-party software retain their own terms.
