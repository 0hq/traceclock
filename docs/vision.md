# Visual evidence

The four methods below work on local media. Pixel positions start at the
top left. Give [x, y] in the displayed image after orientation metadata
has been applied. For video, indices start at zero. Keep input files and
generated reports in separate directories. The examples use paths relative
to the case file.

## Reproduce all four measurements

From a checkout with Traceclock installed, choose two fresh directories.

```sh
python examples/vision_demo.py vision-case
traceclock run vision-case/case.json -o vision-report
```

The generator creates synthetic inputs with a fixed random seed. Inspect the
output before trying a historical case.

- The three page photographs obscure different regions. Compare the first
  rectified exposure to the median and the unobstructed template.
- A rotated crop of a mosaic should match `mosaic.png` over the unrelated page.
- A marker travels three pixels per frame at 20 fps with 10 pixels per metre.
  The expected speed is 6 m/s.
- The noise example simulates a shared pixel response. The unshifted
  correlation should comfortably exceed the shifted controls.

These check implementation and units. No accuracy rate on historical media
can be inferred from the demo.

## Page or planar reflection

```json
{
  "analyses": [
    {
      "method": "document",
      "input": "page-0.png",
      "options": {
        "corners": [[141,35],[485,72],[514,496],[76,464]],
        "size": [320,440],
        "images": ["page-1.png", "page-2.png"],
        "reference": "template.png"
      }
    }
  ]
}
```

Supply the four corners in top-left, top-right, bottom-right, bottom-left
order. Omit `corners` for the full image. Set `size` to the desired
[width, height], ideally at the page's known aspect ratio. If omitted, the
largest opposing edges set the pixel dimensions. Each dimension must be
16–4096 pixels. Across all aligned exposures the limit is 40 megapixels.

Choose up to 32 exposures total. Use `images` to add stills, or give a video
as `input` and use `"frames": [8, 12, 17]`. For video the first selected frame
is the anchor. Add `"mirror": true` for a horizontal flip after registration.

Additional exposures use SIFT correspondences with RANSAC to estimate the
mapping to the first image. If the background moves separately from the
page, supply `other_corners` with one quadrilateral per additional exposure
instead. The generated case demonstrates this option. Registration refines
translation by maximizing image correlation and rejects exposures with less
than 90% overlap or local contrast correlation below 0.55. Outside the valid
overlap the first image fills missing pixels. Inspect the alignment statistics
and images, as a stationary background or repeated lines can mislead the fit.

- `rectified.png` shows the anchor warped into page coordinates.
- `median.png` combines accepted exposures if at least two are available.
  With two exposures the median averages them. Three or more independent
  views work better for transient occlusions.
- `mirrored.png` appears when requested. The contrast and template checks
  use that orientation.
- `contrast.png` emphasizes dark features against a locally smoothed image.
  Check any apparent strokes against separate originals.
- Optional `reference` should be a flat photograph or rendering of a candidate
  template. The report measures Pearson correlation of the smoothed 48×96
  ink maps and of their row profiles separately. Compare different templates
  and include plausible unrelated pages with similar margins.

Layout scores measure spacing and shape. They cannot authenticate a document
or supply words lost to clipping, blur or resolution. Repeated scans of the
same negative share its defects. A bent page, curved mirror or changing
scene violates the planar registration model.

## Motion and calibrated speed

```json
{
  "analyses": [
    {
      "method": "motion",
      "input": "marker.avi",
      "options": {
        "point": [35,90],
        "first_frame": 0,
        "max_frames": 80,
        "fps": 20,
        "calibration_px": [[10,20],[310,20],[310,160],[10,160]],
        "calibration_m": [[0,0],[30,0],[30,14],[0,14]]
      }
    }
  ]
}
```

Place `point` on a distinctive, textured patch in the starting frame.
Lucas–Kanade optical flow tracks this patch until the requested limit
(default 300 frames), end of file, tracking failure or a round-trip
discrepancy greater than one pixel. The path overlay uses green for the
start and red for the end. A point may drift onto another object, so check
the track against the original at regular intervals.

Omit both calibration arrays to measure pixels only. Otherwise give four
corresponding, non-collinear points on the same physical plane in perimeter
order. Positions in metres use the homography that maps the pixel quadrilateral
to its physical counterpart. Use surveyed distances, track a feature near
the calibrated surface, and repeat the measurement with slightly adjusted
control points to gauge sensitivity.

By default the camera must be fixed. For a panning camera, add the option
`"stabilize_px": [[30,30],[190,30],[190,130],[30,130]]` with your own 4–64
stationary points on the calibrated plane in the first selected frame. Spread
them across the frame, surrounding the track. Four points must follow the
perimeter in sequence. Prefer six or more for redundancy. The method tracks
these landmarks alongside the target and maps each frame to the first with
a projective fit. It stops if any track fails its round trip or fewer than
80% of the landmarks agree with the fit within two pixels.
`track.csv` retains raw and stabilized pixel coordinates. The overlay and
speeds use stabilized coordinates. Uncorrected lens distortion, moving
landmarks, camera parallax, drift and hidden cuts can invalidate these
measurements. Check against independently stationary objects and rerun
with alternative landmarks.

The optional `start` is the UTC time of **frame zero** with an explicit zone.
The report derives times using a constant frame rate. Verify the original
cadence, especially for film transfers, duplicated frames or variable-rate
phone footage. Override nominal frame rate with `fps` only if justified.
`track.csv` contains frame number, seconds, optional UTC, pixel coordinates
and, when calibrated, surface positions and successive speeds. Total path
length can be biased upwards by jitter.

## Landmark retrieval

```json
{
  "analyses": [
    {"method": "landmark", "input": "detail.png", "options": {"reference": "gallery"}}
  ]
}
```

Supply a small, curated folder of known reference photos. Optionally add
`locations.csv` in that folder using decimal degrees.

```csv
filename,lat,lon
example.png,48.8584,2.2945
```

Traceclock uses SIFT descriptor ratios below 0.72, unique reference
keypoints and a robust projective fit. At least 12 geometric inliers covering
1.5% or more of each image are required for a candidate. The score is
`support / (support + 18)`, where support counts inliers, penalizing
concentration by scaling linearly below 15% geometric mean area coverage.
Scores below 0.5 or a gap below 0.08 to the next result give an inconclusive
outcome. These thresholds are heuristics. The best candidate's
`correspondences.png` shows up to 50 matches for manual review.

Coordinates describe the supplied reference. The camera may be distant from
the landmark, and replicas, posters or recurring signs can generate false
matches. No global image database is queried.

## Sensor noise comparison

```json
{
  "analyses": [
    {"method": "sensor", "input": "query.png", "options": {"reference": "flats"}}
  ]
}
```

Use at least three distinct, evenly illuminated reference images with
matching dimensions and orientation. Prefer independent, unsaturated flat
fields, native resolution and minimal compression. Exact duplicates of
decoded images are excluded. The algorithm crops centrally to at most
1024×1024, estimates a high-frequency residual, removes row and column means,
and weights a brightness-dependent reference estimate towards low-gradient
pixels. It requires at least 2,000 usable pixels.

`offsets.csv` compares zero-offset correlation to circular shifts in steps
of eight pixels. Larger zero-offset values merit further checks against
other cameras and independently acquired images. Shared compression,
scene texture, scanning hardware, cropping, resizing and stabilization
can all affect the result. This exploratory comparison never declares a
camera identity.
