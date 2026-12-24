# Download weather and tide references

Station downloads are explicit network operations. They send a station code, a date range and formatting options to the public archive. No recording, photograph or case file is uploaded. Once saved, each CSV can be reused offline. Keep its source URL with the case.

```sh
traceclock fetch weather --station APC --start 1996-01-01 --end 1996-01-31 -o weather.csv
traceclock fetch tide --station 9414290 --start 1996-01-01 --end 1996-01-31 -o tide.csv
```

Dates are inclusive UTC days. Request at most one year per download. Responses over 32 MiB require a shorter range. The two examples use different stations and illustrate separate searches.

## Weather

The [Iowa Environmental Mesonet archive](https://mesonet.agron.iastate.edu/request/download.phtml) supplies airport observations. Use its three- or four-character station identifiers. The output has unique, ascending UTC timestamps. At duplicate times the most complete individual report wins, with the last report breaking ties. Blank fields indicate unavailable or unusable values.

| Field | Interpretation |
| --- | --- |
| `cloud_oktas` | Maximum reported cover, encoded as representative eighths of sky. SKC or CLR = 0, FEW = 1.5, SCT = 3.5, BKN = 6, OVC = 8 |
| `base_ft` | Lowest known cloud base above station level in feet |
| `visibility_mi` | Reported visibility in statute miles |
| `temp_f` | Air temperature in degrees Fahrenheit |
| `wind_kt`, `wind_deg` | Wind speed in knots and direction from true north in degrees |
| `precip_in` | Reported one-hour precipitation in inches. A trace is left blank |

Some older airport reports have empty parsed cloud fields. Traceclock also reads standard cloud groups from the raw METAR before the remarks section. It ignores ambiguous visibility fractions like `21/2SM`. Cloud quantities are category approximations. Missing cloud information remains blank. The lowest reported base can belong to a different layer than the maximum cover.

For example, this case selects a few January afternoons at Napa County Airport and compares them with hypothetical weather requirements. It illustrates how to rank dates without assuming the conditions were identical at a nearby hill.

```json
{
  "analyses": [
    {
      "method": "environment",
      "input": "weather.csv",
      "options": {
        "times": [
          "1996-01-05T22:00:00Z",
          "1996-01-12T22:00:00Z",
          "1996-01-19T22:00:00Z",
          "1996-01-26T22:00:00Z"
        ],
        "observations": [
          {"field": "cloud_oktas", "min": 2, "max": 6, "sigma": 1.5},
          {"field": "base_ft", "min": 2000, "max": 5000, "sigma": 2000}
        ]
      }
    }
  ]
}
```

Run `traceclock run case.json -o report`. A timestamp missing one of the required fields has no usable score. Archive errors, daylight-only reporting and gaps in station coverage can exclude viable dates.

## Tides

The [NOAA CO-OPS API](https://api.tidesandcurrents.noaa.gov/api/prod/) supplies six-minute **harmonic tide predictions**. Select a seven-digit harmonic station supporting the Mean Lower Low Water datum. Subordinate stations that provide only high and low tides are unsuitable.

The field `tide_m` gives predicted metres relative to Mean Lower Low Water. A sample observation might be `{"field":"tide_m","value":0.8,"sigma":0.2}`. Set `max_gap_s` to 360 for linear interpolation between consecutive predictions. Leave it at zero to compare exact records only.

Predictions omit storm surge, local wave runup, weather effects and changes in beach topography. Establish a compatible vertical datum and station before comparing a photographed waterline. Several daily tides may fit.
