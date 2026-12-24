# Contextual evidence

The methods on this page return measurements and ranked leads. Treat their input assumptions as part of the evidence. Their scores never become independent clocks in the report.

## Sky

Use a measurement file. For a vertical object on level ground, measure the horizontal ground distance and the true bearing from the base to the tip of its shadow. Account for perspective first.

```json
{
  "observations": [
    {"height_m": 1, "shadow_m": 1, "shadow_bearing_deg": 0, "sigma_deg": 3}
  ]
}
```

Save it as `shadow.json` and reference it from a case.

```json
{
  "analyses": [
    {
      "method": "sky", "input": "shadow.json",
      "options": {
        "lat": 45, "lon": 0, "alt_m": 0,
        "start": "2020-03-20T10:00:00Z", "end": "2020-03-20T14:00:00Z", "step_s": 60
      }
    }
  ]
}
```

For direct angular observations supply `alt_deg` and/or `az_deg` and a `body` such as `sun` (default), `moon`, `venus` or `jupiter`. Azimuth increases clockwise from true north. For a known star use `body: "star"` and ICRS right ascension and declination in degrees as `ra_deg` and `dec_deg`. Identify celestial features and calibrate the view separately. You may add `seconds` to each observation to specify its offset from the candidate start.

[Astropy](https://docs.astropy.org/en/stable/coordinates/observing-example.html) computes geometric altitude and azimuth at each sample without online Earth orientation updates. All targets must be above the horizon. The method does not model proper motion, refraction, terrain, star visibility in daylight or light pollution. Check warnings about historical epochs. A single solar angle often repeats. Compare an independent day or viewing angle.

## Environment

See [weather and tide examples](weather.md) for archive downloads. Any numeric CSV with a strictly increasing, offset-aware `timestamp` column works. A condition such as `{"field":"tide_m","min":0.6,"max":0.9,"sigma":0.1,"seconds":120}` compares the expected height two minutes into the recording. Alternatively use `value` and a positive `sigma`. Supply the conditions in `options.observations`. Unknown values should be blank. No extrapolation occurs. Set `max_gap_s` to permit linear interpolation within a limited gap. Avoid interpolating discrete categories or wrapped angles.

For both sky and environment use a time grid (`start`, `end`, `step_s`) or specify `times` as a list of ISO timestamps. The environment method defaults to reference sample times. Limit grids to 30,000 sky samples and 100,000 explicit environmental samples. Each residual is the distance outside the requested range divided by sigma. The fit is exp(−0.5 × mean squared residual). Inspect `curve.csv` for all covered samples and test sensitivity to the chosen tolerances. The report shows up to `top` peaks (default 10) scoring at least 0.01. An explicit list ranks dates individually.

## Cloud

This experiment needs already prepared, greyscale sky and satellite masks. Encode cloud as white (192–255), clear sky as black (0–63) and anything else, including terrain, as mid-grey. Keep the original image bounds and principal point. Prepare north-up rectangular reference masks on a uniform longitude/latitude grid. The reference directory needs a `frames.csv` listing its direct children. Use outer image edges for bounds in decimal degrees.

```csv
filename,timestamp,west,south,east,north
frame.png,1996-01-19T22:00:00Z,-122.8,38.0,-122.0,38.6
```

```json
{
  "analyses": [
    {
      "method": "cloud", "input": "sky-mask.png",
      "options": {
        "reference": "satellite", "lat": 38.25, "lon": -122.4,
        "hfov_deg": 58, "pitch_deg": 25, "heading_deg": 310,
        "heights_m": [1000, 1500, 2000]
      }
    }
  ]
}
```

The sample parameters are illustrative. Use measured horizontal field of view, upward pitch, heading clockwise from north, zero roll and heights above the camera. Traceclock intersects camera rays with each flat layer and computes a binary correlation with reference cells. It requires at least 100 sky samples, 80% overlap and 12 distinct cells with enough variation. Only the best positive fit per frame is kept. Beware coarse imagery, satellite parallax, cloud evolution, terrain and differences between cloud bases and tops. There is no automatic satellite download or segmentation.

## Metadata

`{"method":"metadata","input":"photo.jpg"}` reads available camera, software, source dimensions, date and GPS fields. Original times lacking timezone information remain unanchored unless you supply an explicit offset such as `"options":{"offset":"-08:00"}`. A metadata score of 1 denotes a recorded value only. Originality and clock accuracy need independent checks.
