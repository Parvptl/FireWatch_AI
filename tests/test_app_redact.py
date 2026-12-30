"""Stream URLs in stored/displayed error messages never contain credentials or query strings."""

import pytest

from firewatch.app.sources import redact_url


@pytest.mark.parametrize(
    "url, expected",
    [
        ("rtsp://admin:s3cret@10.0.0.5:554/Streaming/101", "rtsp://***@10.0.0.5:554/Streaming/101"),
        ("rtsp://user@cam.local/live", "rtsp://***@cam.local/live"),
        ("http://cam.local:8080/video.mjpg?user=a&pwd=b", "http://cam.local:8080/video.mjpg?***"),
        ("rtsps://cam.local/stream", "rtsps://cam.local/stream"),
        ("rtsp://u:p@[fe80::1]:554/x", "rtsp://***@[fe80::1]:554/x"),
    ],
)
def test_redact_url(url, expected):
    assert redact_url(url) == expected


def test_redact_url_invalid_port():
    assert redact_url("rtsp://u:p@host:notaport/x") == "<invalid URL>"
