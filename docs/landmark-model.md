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
- `details.geometric_margin` gives the gap between the two highest geometric scores when at least two candidates survive. A gap below 0.08 keeps the decision inconclusive. Traceclock excludes the query file and its hard links before ranking. If a separate file with identical decoded pixels leads the geometric check, it stays visible as `query_duplicate` and the decision remains inconclusive. Resized or lossy copies can evade this check.
- The default checks the entire gallery. To triage large collections, set `"top_k": 50` or another integer of at least two. This limits only geometry work. If it leaves any reference unchecked, the decision stays **inconclusive**, even with a strong candidate. Remove the limit to test all competing references.
- Optional `locations.csv` labels the reference image. Validate that attribution separately. Two images can share a wall or an object without sharing camera coordinates.

## Reuse gallery embeddings

For several queries against the same photos, build an index once. Choose a **new file** outside both input directories. Use the second command for each query with a fresh output folder.

```sh
traceclock index-gallery gallery --model-dir dinov2-small --device cpu --batch-size 8 -o gallery.tcidx
traceclock scan query.jpg --gallery gallery --landmark-model dinov2-small \
  --embedding-cache gallery.tcidx -o indexed-review
```

In a JSON case, add `"embedding_cache": "gallery.tcidx"` to the landmark options above, alongside `reference` and `model_dir`. Resolve the path relative to the case. Omit the option to compute all descriptors at run time. Only `index-gallery` creates an index. Searches treat it as a read-only input and still load the verified local model for the query.

The index stores one 384-element float32 vector per photo (1,536 bytes) in filename order, a versioned header and a SHA-256 checksum. It binds the sorted photo names and file contents to the pinned revision, weights, configuration and preprocessing settings. Moving the gallery intact preserves the key. Adding, renaming, replacing or deleting a photo requires a fresh index. You can correct `locations.csv` without indexing again. Each run reads those labels separately.

`traceclock validate case.json` checks the index, including row lengths, finite unit vectors and the live gallery hashes, without decoding photos or loading the model. A stale or damaged index stops the landmark step. No automatic rebuild occurs. Keep your own copy of the `cache_sha256` printed by the indexing command and compare it to `details.embedding_cache.cache_sha256` in the report. Internal checks detect damage. An author who can replace the data can also replace its checksum, so build the index from trusted inputs.

Indexing saves repeated model inference on gallery photos. Runs still read all photo bytes and perform the requested geometry checks. The report records the indexing backend and batch size separately from the query backend. Use the same software and device for both stages when reproducing close rankings.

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

These CPU results used PyTorch 2.16.0, Transformers 4.57.6 and OpenCV 5.1.0. For both full-gallery queries, reusing one index produced byte-identical `retrieval.json` files compared with computing every descriptor afresh. The second pair shows why a single cosine threshold can reject a genuine overlap. These checks demonstrate retrieval and abstention on a small gallery. They do not measure geographic accuracy or an improvement in acceptance rate over exhaustive SIFT.

## Where to improve

- Benchmark recall at the chosen `top_k` on held-out sites with distractors from similar architecture. Split by site and original capture before creating crops to avoid leakage. Measure false acceptances separately with every true reference withheld.
- Compare center crops with tiled or multi-scale descriptors for small off-center details. Validate geometry on nonplanar scenes before trusting a single projective fit.
