from urllib.parse import parse_qs, urlsplit

import pytest

from traceclock import ocean
from traceclock.core import rows


def test_metar_raw_and_parsed(tmp_path, monkeypatch):
    body = """station,valid,skyc1,skyl1,vsby,tmpf,metar
APC,1996-01-20 00:00,CLR,M,5,M,KAPC CLR
APC,1996-01-19 23:00,M,M,30,M,KAPC 192300Z BKN040 RMK OVC022
APC,1996-01-19 22:00, , ,30,M,KAPC 192200Z BKN035 BKN060
APC,1996-01-19 21:00,SCT,5000,30,46,
APC,1996-01-19 21:00,,,20,M,
STS,1996-01-19 20:00,,,30,M,CLR
"""
    monkeypatch.setattr(ocean, "_download", lambda url: body)
    out = tmp_path / "weather.csv"
    url = ocean.fetch_weather("apc", "1996-01-19", "1996-01-19", out)
    query = parse_qs(urlsplit(url).query)
    assert query["day2"] == ["20"]
    assert query["tz"] == ["Etc/UTC"]
    data = rows(out)
    assert len(data) == 3
    assert data[0]["timestamp"] == "1996-01-19T21:00:00Z"
    assert data[0]["temp_f"] == "46.0"
    assert data[1]["temp_f"] == ""
    assert [float(r["base_ft"]) for r in data] == [5000, 3500, 4000]
    assert [float(r["cloud_oktas"]) for r in data] == [3.5, 6, 6]


def test_unknown_clouds_and_ambiguous_visibility(tmp_path, monkeypatch):
    body = """station,valid,vsby,metar
APC,1996-01-12 22:00,10.5,KAPC 122200Z 21/2SM FGDZ OVC///
APC,1996-01-12 23:00,10,KAPC 122300Z 10SM
"""
    monkeypatch.setattr(ocean, "_download", lambda url: body)
    out = tmp_path / "weather.csv"
    ocean.fetch_weather("APC", "1996-01-12", "1996-01-12", out)
    data = rows(out)
    assert data[0]["cloud_oktas"] == "8"
    assert data[0]["base_ft"] == data[0]["visibility_mi"] == ""
    assert data[1]["cloud_oktas"] == ""


def test_tides(tmp_path, monkeypatch):
    body = """{"predictions":[{"t":"2019-03-01 00:06","v":"1.01"},{"t":"2019-03-01 00:00","v":"-0.05"}]}"""
    monkeypatch.setattr(ocean, "_download", lambda url: body)
    out = tmp_path / "tide.csv"
    url = ocean.fetch_tide("9414290", "2019-03-01", "2019-03-01", out)
    assert "product=predictions" in url and "datum=MLLW" in url
    assert rows(out) == [
        {"timestamp": "2019-03-01T00:00:00Z", "tide_m": "-0.05"},
        {"timestamp": "2019-03-01T00:06:00Z", "tide_m": "1.01"},
    ]


@pytest.mark.parametrize("body", ['{"predictions":[]}', '{"error":{"message":"bad station"}}'])
def test_error_responses_do_not_clobber(tmp_path, monkeypatch, body):
    monkeypatch.setattr(ocean, "_download", lambda url: body)
    out = tmp_path / "tide.csv"
    out.write_text("previous")
    with pytest.raises(ValueError):
        ocean.fetch_tide("9414290", "2019-01-01", "2019-01-01", out)
    assert out.read_text() == "previous"


def test_invalid_args(tmp_path):
    with pytest.raises(ValueError):
        ocean.fetch_weather("APC", "2019-02-01", "2019-01-01", tmp_path / "a.csv")
    with pytest.raises(ValueError):
        ocean.fetch_tide("invalid", "2019-01-01", "2019-02-01", tmp_path / "b.csv")
