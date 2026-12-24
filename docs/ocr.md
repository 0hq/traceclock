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
- `ocr.json` records each quadrilateral, crop rectangle, detection score, mean recognition score, weakest emitted character, crop checks and any suggestion. `null` means no suggestion. No line-order or column-layout inference is made.
- The detector uses a probability cutoff of 0.30 and a minimum mean region score of 0.60. The recognizer uses greedy CTC decoding on 48-pixel-high lines. The mean emitted-character score must reach `min_score` (default 0.95) and each emitted character must reach 0.35. Repeating recognition with the crop height contracted and expanded by 6% must produce exactly the same string and clear both thresholds. These scores are uncalibrated and can miss skipped characters.
- `long_side` sets the detector resolution in 32-pixel increments from 512 to 2048. Larger sizes can help with small print. The original page is limited to 20 megapixels with at most 128 detected lines. For dense pages, crop a section and record its position. The method is intended for upright horizontal English print. Handwriting, damaged film, missing text and unfamiliar scripts can all produce convincing errors.

## Stress test

With the weights in place and the dev extra installed, run the [OCR controls](../tests/test_ocr.py).

```sh
TRACECLOCK_OCR_MODELS="$PWD/ocr-models" python -m pytest -s -q tests/test_ocr.py
```

The printed and skewed controls require ten exact lines. The blank and severely blurred controls require abstention. A separate test uses a fixed seed (5603) to render 42 pages with 210 lines of random three-digit groups, then downsamples them and adds blur and noise. A wrong digit or a missing space counts as an error. Both policies use the same score thresholds.

| Policy | Exact | Wrong | Withheld |
| --- | ---: | ---: | ---: |
| One crop | 165 | 22 | 23 |
| Three agreeing crops | 143 | 3 | 64 |

Measured on macOS arm64 with Python 3.12, ONNX Runtime 1.32.0, OpenCV 5.1.0, Pillow 13.0.0 and NumPy 2.5.5. The stricter rule prevented 19 wrong readings and withheld 22 additional correct ones. Even with all three crops agreeing, two wrong readings changed a digit. These synthetic pages cannot establish historical accuracy. Before lowering thresholds, evaluate separate, manually transcribed pages from the target archive. Track omissions and withheld lines alongside substitution errors.
