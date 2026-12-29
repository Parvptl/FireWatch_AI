"""Uncompressed (DIB) AVI reader: header parsing and frame decoding without OpenCV."""

import struct

import pytest

from firewatch.data.avi_raw import AviError, iter_frames, probe


def chunk(cid: bytes, data: bytes) -> bytes:
    return cid + struct.pack("<I", len(data)) + data + (b"\0" if len(data) % 2 else b"")


def lst(kind: bytes, body: bytes) -> bytes:
    return chunk(b"LIST", kind + body)


def make_raw_avi(path, frames, w=5, h=3, fps=10, with_audio=True):
    """Bottom-up 24-bit BI_RGB AVI; frame i has every pixel = (i, i+1, i+2) except row 0."""
    stride = (w * 3 + 3) & ~3
    avih = struct.pack("<IIIIIIIIII", int(1e6 / fps), 0, 0, 0, frames, 0, 1, 0, w, h) + b"\0" * 16
    vid = lst(
        b"strl",
        chunk(b"strh", b"vids" + b"DIB " + b"\0" * 48)
        + chunk(b"strf", struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, 0, 0, 0, 0, 0)),
    )
    aud = lst(
        b"strl",
        chunk(b"strh", b"auds" + b"\0" * 52)
        + chunk(b"strf", struct.pack("<HHIIHH", 1, 2, 48000, 192000, 4, 16)),
    )
    hdrl = lst(b"hdrl", chunk(b"avih", avih) + (aud if with_audio else b"") + vid)
    movi = b""
    for i in range(frames):
        rows = []
        for r in range(h):  # stored bottom-up: last stored row is the top image row
            top_row = h - 1 - r
            px = bytes([i, i + 1, i + 2]) if top_row else bytes([200, 100, 50])
            rows.append((px * w).ljust(stride, b"\0"))
        movi += chunk(b"00db", b"".join(rows))
    body = b"AVI " + hdrl + lst(b"movi", movi)
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


def test_probe_and_decode(tmp_path):
    np = pytest.importorskip("numpy")
    f = tmp_path / "raw.avi"
    make_raw_avi(f, 4)
    info = probe(f)
    assert info["raw"] and (info["width"], info["height"], info["bpp"]) == (5, 3, 24)
    assert info["frames"] == 4 and info["fps"] == 10.0
    frames = list(iter_frames(f, info))
    assert len(frames) == 4 and frames[0].shape == (3, 5, 3)
    assert np.array_equal(frames[2][1, 0], [2, 3, 4])
    assert np.array_equal(frames[2][0, 0], [200, 100, 50])  # top row (bottom-up storage)


def test_video_stream_is_found_after_audio_stream(tmp_path):
    f = tmp_path / "raw.avi"
    make_raw_avi(f, 1, with_audio=True)
    assert probe(f)["width"] == 5


def test_non_avi_and_compressed_are_rejected(tmp_path):
    bad = tmp_path / "x.avi"
    bad.write_bytes(b"not an avi at all")
    with pytest.raises(AviError):
        probe(bad)
    f = tmp_path / "c.avi"
    make_raw_avi(f, 1)
    data = bytearray(f.read_bytes())
    i = data.find(b"strf", data.find(b"vids"))
    data[i + 8 + 16 : i + 8 + 20] = b"MJPG"  # biCompression
    f.write_bytes(bytes(data))
    assert probe(f)["raw"] is False
    with pytest.raises(AviError):
        list(iter_frames(f))
