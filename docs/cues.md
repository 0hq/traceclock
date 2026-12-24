# Spot a repeated audio cue and compare its schedule

Use the same prerecorded cue across recordings, such as a clock signal or station announcement. Put short reference clips you have permission to analyze in a local directory. For example, use `templates/bell.wav` and `templates/chime.flac`. The filename stems `bell` and `chime` become case-sensitive labels. Keep one file per label and trim leading silence so the first sample corresponds to the scheduled event.

Save a case like this as `case.json`:

```json
{
  "analyses": [
    {
      "method": "cues",
      "id": "spot",
      "input": "archive.mp4",
      "options": {
        "reference": "templates",
        "rate_hz": 8000,
        "min_score": 0.75,
        "min_margin": 0.07,
        "separation_s": 0.3
      }
    },
    {
      "method": "events",
      "subject": "archive.mp4",
      "input": "@spot/cues.csv",
      "options": {
        "reference": "schedule.csv",
        "tolerance_s": 1
      }
    }
  ]
}
```

Supply an independent event log or published schedule as `schedule.csv`. Illustrative rows follow.

```csv
timestamp,label
2006-07-02T15:00:00Z,bell
2006-07-02T15:08:05Z,chime
2006-07-02T15:30:00Z,bell
```

Run `traceclock run case.json -o report`. Review `report/spot/cues.csv` for each accepted onset in seconds from the start of the decoded audio, its label and its similarity score. The second step looks for a distinctive sequence of at least three detections. Correct the schedule for known transmission delays before interpreting the result.

## Choosing templates

- Use clips at least 0.1 seconds and 32 samples long. Longer, distinctive signals are less likely to match by accident. The analyzer reads common audio formats and audio from MP4 and WebM.
- The score is absolute normalized waveform correlation at each complete window. It tolerates changes in gain and polarity. Different real-world performances, room echoes, engine sounds, speed changes and lossy edits may make matching unreliable. This is a template detector for repeatable recordings, not a general sound classifier.
- `separation_s` controls the shortest distinguishable interval. Within that interval the strongest hit suppresses nearby peaks. If a competing label scores within `min_margin`, that detection is withheld. Test thresholds on known unrelated audio before trusting matches.
- A repeated recording or replay can give a high score at a different time. Inspect alternative alignments and compare with independent evidence.
