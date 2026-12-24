"""Inspect embedded photo metadata without trusting it as ground truth."""

from PIL import Image

from .core import iso, parse_time, result, site


def run(path, options, out):
    with Image.open(path) as photo:
        data = photo.getexif()
        exif = data.get_ifd(34665)
        gps = data.get_ifd(34853)
        details = dict(width=photo.width, height=photo.height, format=photo.format)
    for key, tag in [
        ("make", 271),
        ("model", 272),
        ("software", 305),
        ("modified", 306),
        ("taken", 36867),
        ("offset", 36881),
        ("digitized", 36868),
    ]:
        val = exif.get(tag, data.get(tag))
        if val is not None:
            details[key] = str(val).strip()
    candidate = {"score": 1.0}
    warn = ["Metadata is editable and may describe a copy. Treat these values as leads."]
    if "taken" in details:
        time = details["taken"].replace(":", "-", 2)
        offset = options.get("offset", details.get("offset", ""))
        try:
            candidate["time"] = iso(parse_time(time + offset))
        except ValueError:
            warn.append("No usable UTC offset for original camera time")
    if 2 in gps and 4 in gps:

        def coord(key, dirs):
            d, m, s = map(float, gps[key])
            direction = gps[key - 1]
            if isinstance(direction, bytes):
                direction = direction.decode()
            return (d + m / 60 + s / 3600) * (
                1 if direction == dirs[0] else -1 if direction == dirs[1] else float("nan")
            )

        candidate["lat"], candidate["lon"] = site(coord(2, "NS"), coord(4, "EW"))
    return result(
        "measured",
        "Embedded photo fields" if data else "No EXIF fields found",
        [candidate] if len(candidate) > 1 else [],
        warnings=warn,
        **details,
    )
