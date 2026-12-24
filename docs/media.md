# Local media and resource limits

Use a complete recording in one regular file. Common supported formats include WAV, FLAC, AAC, MP3, Ogg, MP4, MOV, Matroska, WebM, AVI, MXF and MPEG transport streams. Actual codec support depends on the installed FFmpeg and OpenCV builds. For multi-file recordings, preserve the source, document the segment order, and supply a self-contained copy. Retain timestamps and note any remuxing or re-encoding.

The stream probe and audio decoder use the executable provided by `imageio-ffmpeg`. Set `IMAGEIO_FFMPEG_EXE` to select an installed FFmpeg. Both commands restrict the input protocol to `file` and allow only a [fixed set of container readers](../src/traceclock/media.py). HLS, DASH, concat manifests and image sequences are excluded. Cover art alone does not qualify as a video stream.

## Limits

| Environment variable | Default | Valid whole numbers | Purpose |
| --- | ---: | ---: | --- |
| `TRACECLOCK_MAX_AUDIO_MIB` | 256 | 1–16384 | Maximum decoded bytes per audio stream in MiB |
| `TRACECLOCK_DECODE_TIMEOUT_S` | 300 | 1–86400 | Wall-clock budget per audio decoder process in seconds |
| `TRACECLOCK_PROBE_TIMEOUT_S` | 30 | 1–3600 | Wall-clock budget per FFmpeg probe in seconds |

FFmpeg reads at most 64 streams per container and the wrapper accepts at most 1 MiB of diagnostic output per invocation. Exceeding a pipe or time limit stops the subprocess and fails the operation. Decoder errors, incomplete floats, empty output and nonfinite samples also fail the step. A rejected recording cannot silently contribute a truncated trace.

Audio analyses select the first audio stream and request mono 32-bit floating-point samples. Divide the byte budget by four times the analysis sample rate to estimate the maximum duration in seconds. At 8 kHz the default accommodates about 2 hours 20 minutes, or about 9 hours 19 minutes at the 2 kHz ENF rate. Multiple recordings, FFTs and other intermediate arrays need additional memory. To allow a longer audio reference on a host with ample memory, set limits for one invocation.

```sh
TRACECLOCK_MAX_AUDIO_MIB=512 TRACECLOCK_DECODE_TIMEOUT_S=600 traceclock run case.json -o long-run
```

## Scope and remaining work

These limits apply to FFmpeg subprocesses. In-process video decoding in OpenCV, still-image loading, downstream numerical work and the full case have separate memory and runtime costs. The standalone video check validates the container before handing it to OpenCV. A precise per-case resource budget would also require isolating and measuring these operations. For untrusted material, run the tool in an isolated environment with only the case inputs mounted read-only, a dedicated writable output directory, enforced resource limits and no network. Keep the media and decoder environment stable throughout a run.
