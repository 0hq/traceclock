"""Offline HTML report. Escape every value from media or case data."""

import csv
import json
import re
from html import escape
from pathlib import Path
from urllib.parse import quote

import numpy as np


def e(value):
    return escape(str(value))


def details(label, value):
    return f"<details><summary>{e(label)}</summary><pre>{e(json.dumps(value, indent=2, ensure_ascii=False))}</pre></details>"


def table(records):
    if not records:
        return ""
    keys = list(dict.fromkeys(k for r in records for k in r))

    def cell(k, c):
        if k == "score" and isinstance(c, (float, int)) and 0 <= c <= 1:
            return f'<td>{c:.3f}<meter min="0" max="1" value="{c:.6f}"></meter></td>'
        return "<td>" + e(round(c, 6) if isinstance(c, float) else c) + "</td>"

    header = "".join(f"<th>{e(k.replace('_', ' '))}</th>" for k in keys)
    rows = "".join("<tr>" + "".join(cell(k, r.get(k, "")) for k in keys) + "</tr>" for r in records)
    return f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{rows}</tbody></table></div>'


def chart(directory, files):
    for name, keys in [
        ("alignment.csv", ["query_z", "reference_z"]),
        ("enf-match.csv", ["observed_hz", "reference_hz"]),
        ("doppler_fit.csv", ["observed_hz", "predicted_hz"]),
        ("enf.csv", ["frequency"]),
        ("track.csv", ["speed_m_s"]),
    ]:
        if name not in files:
            continue
        with (directory / name).open(encoding="utf-8", newline="") as f:
            records = list(csv.DictReader(f))
        if not records or any(k not in records[0] for k in keys):
            continue
        arr = np.array([[float(r[k] or "nan") for k in keys] for r in records])
        if not np.isfinite(arr).any():
            continue
        lo, hi = np.nanmin(arr), np.nanmax(arr)
        lines = []
        legend = []
        for i, (key, color) in enumerate(zip(keys, ["#008676", "#b15719"])):
            legend.append(f'<span style="color:{color}">{key.replace("_", " ")}</span>')
            points = []
            last = None
            for j in np.unique(np.linspace(0, len(arr) - 1, num=min(len(arr), 1000), dtype=int)):
                if not np.isfinite(arr[j, i]):
                    last = None
                    continue
                command = (
                    "L"
                    if last is not None and records[j].get("event") == last.get("event")
                    else "M"
                )
                x = 1000 * j / max(1, len(arr) - 1)
                y = 105 - 100 * (arr[j, i] - lo) / max(hi - lo, 1e-10)
                points.append(f"{command}{x:.2f} {y:.2f}")
                last = records[j]
            lines.append(
                f'<path d="{"".join(points)}" stroke="{color}" stroke-width="1.6" vector-effect="non-scaling-stroke" fill="none"/>'
            )
        return (
            '<div style="margin:18px 0;background:#f6f8f6;padding:12px"><small>'
            + " · ".join(legend)
            + f" &nbsp; {lo:.4f} – {hi:.4f} &nbsp; / {len(arr)} ordered samples</small>"
            + '<svg viewBox="0 0 1000 110" width="100%" height="110" preserveAspectRatio="none" role="img" aria-label="Measurements in sample order">'
            + "".join(lines)
            + "</svg></div>"
        )
    return ""


def render(report, root):
    items = report["results"]
    case = report["case"]
    parts = [
        '<section class="case"><span class="label">Case report &nbsp; / &nbsp; UTC</span>',
        f'<h1>{e(report["title"])}</h1><p class="notes">{e(case.get("notes", ""))}</p></section>',
    ]
    if not report["timeline"]:
        parts.append(
            '<p class="notice">No independent UTC start was established. Review individual findings below.</p>'
        )
    for timeline in report["timeline"]:
        state = timeline["state"]
        unit = "group" if timeline["groups"] == 1 else "groups"
        parts.append(
            f'<section class="clocks {e(state)}"><span class="label">{e(state)} · {timeline["groups"]} clock {unit}</span><h2>{e(timeline["subject"])}</h2>'
        )
        for clock in timeline["clocks"]:
            parts.append(
                f'<div class="row"><a href="#{e(clock["id"])}">{e(clock["id"])}</a><code>{e(clock["time"])}</code></div>'
            )
        parts.append(
            f"<small>Spread {timeline['spread_s']} s · tolerance {report['tolerance_s']} s · adjusted for offsets</small></section>"
        )
    parts.append('<div class="filter"><h2>Evidence</h2>')
    for status in ["all", "match", "measured", "inconclusive", "error"]:
        count = sum(status in ("all", r["status"]) for r in items)
        if count:
            parts.append(
                f'<button value="{status}" aria-pressed="{str(status == "all").lower()}">{status} {count}</button>'
            )
    parts.append("</div>")
    for n, r in enumerate(items, 1):
        ident = r["id"]
        status = r["status"]
        parts.append(
            f'<article id="{ident}" data-status="{status}"><div class="top"><span class="label">{n:02} / {e(r["method"])}</span><h3>{ident}</h3><span class="tag {status}">{status}</span><small>{e(r["input"])}</small></div>'
        )
        parts.append(f'<p class="summary">{e(r["summary"])}</p>')
        parts.append(chart(root / ident, r["artifacts"]))
        gate = r["details"].get("control_gate")
        if gate:
            parts.append(
                f'<p class="notice">Negative controls &nbsp; · &nbsp; {gate["at_least_as_strong"]} of {gate["control_count"]} were as strong or stronger. Adjusted tail fraction {gate["tail_fraction"]:.4f}, limit {gate["maximum"]:.4f}.</p>'
            )
        review = r["details"].get("noisy_review", {})
        if review.get("lead_time"):
            parts.append(
                f'<p class="warn">Review only · {e(review["lead_time"])}. Raw and filtered peaks agree. The original check failed, so this time is excluded from the timeline.</p>'
            )
        if r["method"] == "ocr" and "ocr.json" in r["artifacts"]:
            rows = json.loads((root / ident / "ocr.json").read_text(encoding="utf-8"))
            parts.append('<div class="proof">')
            if rows:
                parts.append(
                    '<div class="proof-title"><span>ID</span><span>Source crop</span><span>Suggested text</span><span>Score</span></div>'
                )
            for row in rows:
                crop = ident + "/" + quote(row["crop"])
                if row["suggestion"]:
                    suggestion = e(row["suggestion"])
                else:
                    reason = "low score"
                    if row["crop_checks"]:
                        reason = (
                            "crop disagreement"
                            if any(not c["agrees"] for c in row["crop_checks"])
                            else "unstable score"
                        )
                    reason = e(row.get("withheld_reason") or reason)
                    suggestion = f"<em>Withheld · {reason}</em>"
                parts.append(
                    f'<div><span>#{int(row["region"]):02}</span><a href="{crop}"><img loading="lazy" alt="Review region {row["region"]}" src="{crop}"></a><b>{suggestion}</b><span>{row["recognition_score"]:.3f}</span></div>'
                )
            parts.append("</div>")
        elif r["candidates"]:
            if status == "inconclusive":
                parts.append('<p class="warn">Rejected diagnostic peaks appear below.</p>')
            parts.append(table(r["candidates"]))
        if r["artifacts"]:
            parts.append('<div class="assets">')
            for filename in r["artifacts"]:
                if r["method"] == "ocr" and filename.startswith("crop-"):
                    continue
                url = ident + "/" + quote(filename)
                preview = (
                    f'<img src="{url}" loading="lazy" alt="{e(filename)}">'
                    if filename.endswith((".png", ".jpg"))
                    else ""
                )
                parts.append(f'<a href="{url}">{preview}{e(filename)} ↗</a>')
            parts.append("</div>")
        for note in r["warnings"]:
            parts.append(f'<p class="warn">{e(note)}</p>')
        parts.append(
            details(
                "Measurements and parameters",
                {"measurements": r["details"], "step": case["analyses"][n - 1]},
            )
        )
        parts.append("</article>")
    parts.append(
        details(
            "File hashes and environment",
            {k: v for k, v in report.items() if k not in ["case", "results", "timeline", "title"]}
            | {"artifacts": {r["id"]: r.get("artifact_sha256", {}) for r in items}},
        )
    )
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    values = {"title": e(report["title"]), "body": "".join(parts), "version": e(report["version"])}
    return re.sub(r"\{(title|version|body)\}", lambda m: values[m[1]], template)
