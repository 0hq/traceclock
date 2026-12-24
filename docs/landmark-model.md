# DINOv2 landmark retrieval

Use this optional search to find plausible references in a **local, curated gallery**. DINOv2 orders the images by visual similarity. A separate [geometry check](vision.md#landmark-retrieval) compares distinctive features and the spatial consistency of their positions. Only geometric support contributes to a decision. Neither stage yields a calibrated location probability.

## Prepare the model once

From a checkout in an active Python environment, install the extra and explicitly fetch the pinned checkpoint into a dedicated new folder. For CUDA, use a compatible PyTorch build.

```sh
python -m pip install -e ".[landmark]"
traceclock models fetch landmark -o dinov2-small
```

Traceclock checks the file list, sizes and SHA-256 hashes against its [registry](../src/traceclock/models.py) before loading. The model is [Meta's DINOv2 ViT-S/14](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056), distributed under Apache 2.0. Keep the downloaded files separate from the gallery. A case needs only the three verified files, with no Hub login or network access. It loads the fixed architecture and safetensors weights directly. A missing or altered file stops that step.

## Search a gallery

Save the following as `case.json`. Place the query, gallery and model directory alongside it.

```json
{
  "analyses": [
    {
      "method": "landmark",
      "input": "query.jpg",
      "options": {
        "reference": "gallery",
        "model_dir": "dinov2-small",
        "device": "cpu",
        "batch_size": 8
      }
    }
  ]
}
```

Run `traceclock run case.json -o review`. Omitting `model_dir` keeps the original SIFT-only workflow. Use `"device": "cuda"` or a visible index such as `"cuda:0"` for model inference. The geometry stage runs on CPU. Batch sizes from 1 to 32 are supported. Larger batches retain more processed tensors in memory.

The model receives RGB images resized and center-cropped to 224 × 224 using the checkpoint's preprocessing settings. Traceclock computes the cosine between the [normalized class-token features](https://huggingface.co/docs/transformers/v4.57.1/model_doc/dinov2) of the query and each reference. A near tie can change order across devices. An important object near a frame edge can disappear from this crop.

- `retrieval.json` lists every eligible reference, its rank, cosine, and whether it passed, failed or skipped the geometric check. A geometric candidate may still fail the score or margin test.
- `correspondences.png` shows up to 50 inlier pairs for the best geometric candidate. Review the matches for repeated signs, reflections, posters and copied images.
- The default checks the entire gallery. To triage large collections, set `"top_k": 50` or another integer of at least two. This limits only geometry work. If it leaves any reference unchecked, the decision stays **inconclusive**, even with a strong candidate. Remove the limit to test all competing references.
- Optional `locations.csv` labels the reference image. Validate that attribution separately. Two images can share a wall or an object without sharing camera coordinates.

## Reproduce the controls

From the source checkout, install the test dependencies with `python -m pip install -e ".[dev]"` and point the test at the downloaded model. The [test](../tests/test_landmark_model.py) uses a rotated, cropped JPEG query, then duplicates the target to test ambiguity and removes both copies to test absence. It also checks a deliberately misleading embedding rank, rejected model files and incomplete gallery coverage. Select `cuda` instead of `cpu` to exercise a GPU.

```sh
TRACECLOCK_DINOV2_DIR="$PWD/dinov2-small" TRACECLOCK_DINOV2_DEVICE=cpu \
  python -m pytest -q -s tests/test_landmark_model.py
```

For a second check we used two real pairs from [OpenCV 4.12.0 sample data](https://github.com/opencv/opencv/tree/4.12.0/samples/data). The gallery held `graf3.png`, `box_in_scene.png`, `building.jpg`, `fruits.jpg` and `sudoku.png`. Set `input` to each query below. Repeat each run in a fresh output folder after removing only its correct reference, then restore that reference before testing the other pair.

| Query | Reference | DINOv2 rank | Cosine | Geometric inliers | Full gallery | Reference omitted |
| --- | --- | ---: | ---: | ---: | --- | --- |
| graf1.png | graf3.png | 1 | 0.8568 | 292 | Match | Inconclusive |
| box.png | box_in_scene.png | 1 | 0.4397 | 71 | Match | Inconclusive |

These CPU results used PyTorch 2.16.0, Transformers 4.57.6 and OpenCV 5.1.0. The second pair shows why a single cosine threshold can reject a genuine overlap. These checks demonstrate retrieval and abstention on a small gallery. They do not measure geographic accuracy or an improvement in acceptance rate over exhaustive SIFT.

## Where to improve

- Benchmark recall at the chosen `top_k` on held-out sites with distractors from similar architecture. Split by site and original capture before creating crops to avoid leakage. Measure false acceptances separately with every true reference withheld.
- For repeated queries, cache descriptors keyed by source digest, model revision and preprocessing settings. The current implementation recomputes them on each run.
- Compare center crops with tiled or multi-scale descriptors for small off-center details. Validate geometry on nonplanar scenes before trusting a single projective fit.
