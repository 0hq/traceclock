# Verifying a report

Keep the SHA-256 digest of `manifest.json` in a separate, trusted record when you complete a run. Capture it before distributing the report. Copy the whole output directory, including empty step directories.

```sh
traceclock run case.json -o report
traceclock verify report
traceclock verify report --case case.json --expected "$RECORDED_SHA256"
```

For `scan`, use its nested report directory and the generated case. For example, run `traceclock verify first-look/report --case first-look/case.json`. You can also use Python.

```python
from traceclock.integrity import verify

digest = verify("report")
print(digest)
```

## What gets checked

- With no options, verification reads only the report tree. The manifest lists every file except itself, its SHA-256 digest and the directory structure. A different file, an extra file, a renamed directory or an empty directory removed during transport causes verification to fail. Keep annotations, downloaded originals and operating system metadata outside the report.
- The verifier compares `report.json` with the actual artifacts and the embedded analysis plan. It checks each step's identity and input, the artifact filenames and digests, references to prior artifacts, and coverage of declared inputs. It never opens arbitrary paths found in a manifest.
- With `--expected`, the supplied 64-digit hexadecimal value must match the digest of the exact manifest bytes. A modified report and a rewritten manifest could be internally consistent. An independent record of the original digest allows you to detect such a change. A digest alone cannot identify the creator or authenticate the original recording.
- With `--case`, supply only a case file you trust. This allows verification to read external sources named in that case, including absolute paths and paths relative to the case file. Both the original case bytes and parsed configuration must agree with the report before external inputs are read. A different source, a missing source or a changed set of direct files in a gallery or model directory causes a mismatch. Nested directories inside an input directory are outside this check.
- Error steps can lack source hashes if their inputs were unavailable during the run. A successful check establishes consistency of the recorded evidence, including any reported failures. Review step status, warnings, uncertainty and the quality of reference material separately.

Use stable directories while running or verifying a case. The report tree accepts only regular files and directories. It rejects symbolic links, hard-linked files, special files and nonportable output names. When checking sources, use ordinary files for the case, individual records and direct members of source directories. If verification fails, preserve the original copy and compare it with your independent record before recreating the report. The Python verifier raises `ValueError` or `OSError` on failure.
