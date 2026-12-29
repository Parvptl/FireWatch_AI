"""Minimal reader for uncompressed (DIB / BI_RGB) AVI 1.0 files.

Some older benchmark videos (6 of the 49 FIRESENSE videos) store raw 24-bit BGR frames with
the FourCC ``DIB ``; the OpenCV 5.0 / FFmpeg build on the cluster segfaults while decoding
them. This module parses the RIFF structure directly: the ``avih``/``strf`` headers for
frame rate and size, and the ``00db``/``00dc`` chunks of the ``movi`` list for frames
(bottom-up rows padded to 4 bytes when the height is positive). OpenDML (AVIX) extensions
and compressed streams are not supported; ``probe`` reports what it found so callers can
fall back to OpenCV for everything else.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from pathlib import Path


class AviError(ValueError):
    pass


def _chunks(fh, end: int) -> Iterator[tuple[bytes, int, int]]:
    """(fourcc, data offset, size) of the chunks between the current position and end."""
    while fh.tell() + 8 <= end:
        head = fh.read(8)
        if len(head) < 8:
            return
        cid, size = head[:4], struct.unpack("<I", head[4:])[0]
        start = fh.tell()
        yield cid, start, size
        fh.seek(start + size + (size & 1))


def probe(path: str | Path) -> dict:
    """Header fields; ``raw`` is True for an uncompressed 24/32-bit single-RIFF AVI."""
    path = Path(path)
    info = {
        "raw": False,
        "fps": None,
        "frames": None,
        "width": None,
        "height": None,
        "bpp": None,
        "compression": None,
        "movi": None,
    }
    with path.open("rb") as fh:
        head = fh.read(12)
        if head[:4] != b"RIFF" or head[8:12] != b"AVI ":
            raise AviError(f"{path}: not an AVI file")
        riff_end = 8 + struct.unpack("<I", head[4:8])[0]
        stack = [(12, riff_end)]
        stream_type = b""
        while stack:
            pos, end = stack.pop()
            fh.seek(pos)
            for cid, start, size in _chunks(fh, end):
                if cid == b"LIST":
                    fh.seek(start)
                    kind = fh.read(4)
                    if kind == b"movi":
                        info["movi"] = (start + 4, start + size)
                    elif kind in (b"hdrl", b"strl"):
                        stack.append((start + 4, start + size))
                    fh.seek(start + size + (size & 1))
                elif cid == b"avih":
                    fh.seek(start)
                    (us,) = struct.unpack("<I", fh.read(4))
                    fh.seek(start + 16)
                    (info["frames"],) = struct.unpack("<I", fh.read(4))
                    info["fps"] = round(1e6 / us, 3) if us else None
                    fh.seek(start + size + (size & 1))
                elif cid == b"strh":
                    fh.seek(start)
                    stream_type = fh.read(4)
                    fh.seek(start + size + (size & 1))
                elif cid == b"strf" and stream_type == b"vids" and info["width"] is None:
                    fh.seek(start)
                    _, w, h, _, bpp, comp = struct.unpack("<IiiHHI", fh.read(20))
                    info.update(width=w, height=h, bpp=bpp, compression=comp)
                    fh.seek(start + size + (size & 1))
        # an AVIX RIFF after the first one means OpenDML (not supported)
        fh.seek(riff_end + (riff_end & 1))
        opendml = fh.read(12)[8:12] == b"AVIX"
    info["raw"] = (
        info["compression"] == 0
        and info["bpp"] in (24, 32)
        and info["movi"] is not None
        and not opendml
    )
    return info


def iter_frames(path: str | Path, info: dict | None = None):
    """Yield frames as BGR uint8 numpy arrays (H, W, 3)."""
    info = info or probe(path)
    if not info["raw"]:
        raise AviError(f"{path}: not an uncompressed single-RIFF AVI")
    import numpy as np

    w, h, bpp = info["width"], abs(info["height"]), info["bpp"]
    stride = (w * bpp // 8 + 3) & ~3
    need = stride * h
    with Path(path).open("rb") as fh:
        start, end = info["movi"]
        stack = [(start, end)]
        while stack:
            pos, stop = stack.pop()
            fh.seek(pos)
            for cid, s, size in _chunks(fh, stop):
                if cid == b"LIST":  # 'rec ' groups
                    fh.seek(s)
                    if fh.read(4) == b"rec ":
                        stack.append((s + 4, s + size))
                    fh.seek(s + size + (size & 1))
                    continue
                if cid[2:] in (b"db", b"dc") and size >= need:
                    fh.seek(s)
                    buf = np.frombuffer(fh.read(need), np.uint8).reshape(h, stride)
                    img = buf[:, : w * bpp // 8].reshape(h, w, bpp // 8)[:, :, :3]
                    yield np.ascontiguousarray(img[::-1] if info["height"] > 0 else img)
                    fh.seek(s + size + (size & 1))
