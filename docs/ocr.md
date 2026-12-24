# Reading English documents

The `ocr` method proposes text for a human reviewer. It accepts a still image or an earlier [document](vision.md#page-or-planar-reflection) export. It never contributes a timestamp, location or identification. Compare every digit and name against the original.

## Setup

From the checkout, download the pinned weights once. The downloader contacts Hugging Face. Case analysis uses only the local files.

```sh
python -m pip install -e ".[ocr]"
traceclock models fetch ocr -o ocr-models
```

The two Apache-2.0 PaddlePaddle models are the [PP-OCRv5 mobile detector](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx/tree/e6f4fa85f00e168c862bc462aebca69eef9b3d3d) and the [English mobile recognizer](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx/tree/3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b). The [model registry](../src/traceclock/models.py) fixes the upstream revisions, file sizes and SHA-256 checksums for `det.onnx`, `rec.onnx` and the `rec.yml` alphabet. Keep exactly those three files in the model directory. This method uses ONNX Runtime on CPU.

## Case

Save this as `case.json` beside `ocr-models` and `scan.png`. Run `traceclock run case.json -o review`.

```json
{
  "analyses": [
    {"id": "page", "method": "document", "input": "scan.png"},
    {
      "id": "reading",
      "method": "ocr",
      "input": "@page/rectified.png",
      "options": {"model_dir": "ocr-models", "min_score": 0.95, "long_side": 960}
    }
  ]
}
```

For a flat scan, the OCR step can use `"input": "scan.png"` directly. When comparing multiple exposures, inspect both the original and `@page/median.png` separately. A reflected page may benefit from `mirror` in the document step followed by `@page/mirrored.png`. Repeated readings of the same image share the same errors.

## Review

- Open `reading/boxes.png` and compare the numbered regions. Green marks suggested readings. Orange marks withheld readings. Check for text outside all boxes.
- `crop-001.png` and subsequent crops show axis-aligned rectangles from the input after EXIF orientation and alpha compositing on white. The crops preserve the displayed pixels before internal line resampling. Their coordinates refer to the OCR input, which can itself be rectified.
- `ocr.json` records each quadrilateral, crop rectangle, detection score, mean recognition score and weakest emitted character. `lowest_digit_score` refers to the original reading and is null if no digit was emitted. The entries in `crop_checks` give the same score summaries for each repeat. A withheld line has a null `suggestion`, a `withheld_reason` and no per-character scores. The alternate readings are never exported. No line-order or column-layout inference is made.
- `long_side` sets the detector resolution in 32-pixel increments from 512 to 2048. Larger sizes can help with small print. The original page is limited to 20 megapixels with at most 128 detected lines. For dense pages, crop a section and record its position. The method is intended for upright horizontal English print. Handwriting, damaged film, missing text and unfamiliar scripts can all produce convincing errors.

### When a line is withheld

The detector uses a probability cutoff of 0.30 and a minimum mean region score of 0.60. The recognizer uses greedy CTC decoding on 48-pixel-high lines.

1. The mean emitted-character score must reach `min_score` (default 0.95). Each emitted character must score at least 0.35. Two repeats with the crop height contracted and expanded by 6% must reproduce the exact string and pass the same thresholds.
2. Every emitted digit must score at least 0.90 on all three passes. Lowering `min_score` leaves this minimum unchanged. A high mean can conceal an uncertain digit.
3. If a line with digits passes, the recognizer runs once more with increased local contrast. It subtracts a Gaussian blur (sigma 3 pixels) from twice the 48-pixel-high line image, clipping to 8-bit range. Any text change or score below the same thresholds withholds the entire line. This pass can only veto a suggestion. The saved crop stays unchanged.

These scores are uncalibrated. All passes share the same image and model. Confident substitutions, missing digits, punctuation and spaces can survive every check. A line whose digits are all missed can bypass the numeric checks.

## Stress tests

With the weights in place and the dev extra installed, run the [OCR controls](../tests/test_ocr.py).

```sh
TRACECLOCK_OCR_MODELS="$PWD/ocr-models" python -m pytest -s -q tests/test_ocr.py
OMP_NUM_THREADS=2 python benchmarks/ocr.py ocr-models
```

The printed and skewed controls require ten exact lines. The blank and severely blurred controls require abstention. The [benchmark](../benchmarks/ocr.py) downsamples printed pages and adds blur and noise. Each seed renders 42 pages of five lines. Each known line counts once. A missing region or no suggestion counts as withheld. A changed space, an incorrect digit or multiple suggestions for one line counts as wrong. A digit change means the sequence of digits differs, including additions and omissions.

The detector can return slightly different coordinates on different CPU architectures for identical pixels. In the skewed control this moved one expanded crop from 283.72 to 285.31 pixels wide. Always rounding up had withheld the Linux reading. The recognizer now uses the nearest integer width to minimize aspect error. Both observed quadrilaterals are regression cases with the same 0.90 minimum digit score.

The [benchmark](../benchmarks/ocr.py) uses three groups. Development seed 5603 yielded 118 exact, zero wrong and 92 withheld with the current checks. Seeds 7109, 9689 and 14591 were used for regression after the width change. These yielded 289 exact, 30 wrong and 311 withheld. One confident substitution and 29 missing spaces survived.

The table below uses **630 additional lines** generated after fixing the crop width rule. The new seeds share layouts, fonts and noise distributions with earlier tests. They test repeatability on new examples under these conditions.

| Policy | Exact | Wrong | Of those wrong, digits changed | Withheld |
| --- | ---: | ---: | ---: | ---: |
| One crop | 404 | 129 | 8 | 97 |
| Three agreeing crops | 350 | 74 | 4 | 206 |
| Also require 0.90 per digit | 310 | 53 | 1 | 267 |
| Also check contrast (current) | 294 | 33 | 0 | 303 |

Compared with three agreeing crops, the current policy withheld 41 wrong readings and 56 correct ones. All 33 remaining errors involved spacing alone.

| Current policy by seed | Exact | Wrong | Withheld |
| --- | ---: | ---: | ---: |
| 37231 · Three-digit groups, Pillow default font | 120 | 0 | 90 |
| 79181 · Dates, times and identifiers, Pillow default font | 144 | 0 | 66 |
| 61961 · Dates, times and identifiers, OpenCV Hershey Duplex | 30 | 33 | 147 |

See [full counts and runtime versions](../benchmarks/results/v0.4/ocr.json).

These synthetic pages cannot establish historical accuracy. The first field validation priority is to have two reviewers independently transcribe unseen pages from each target collection before seeing OCR output. Resolve disagreements against the scans, preserve unreadable fields as unknown, then measure missed regions, withheld lines, substitutions and omissions separately by print quality and typeface.
