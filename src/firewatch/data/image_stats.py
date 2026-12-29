"""Image statistics of detection boxes and frames (OpenCV, imported lazily; no model).

``box_cues`` describes one detection box (mining cues, E3 screen rules); ``light_blobs`` finds
saturated light sources in a frame (E3 wet-road reflection rule).
"""

from __future__ import annotations

CUES = {
    "bright_light": ">= 5 % of top-box pixels saturated (V >= 235)",
    "red_orange": ">= 25 % of top-box pixels red/orange (H<=25 or H>=165, S>=90, V>=90)",
    "lower_frame": "top-box centre in the lowest 40 % of the image",
    "tall_streak": "top box height >= 2x width (typical of road reflections)",
    "small_box": "top box < 0.1 % of the image",
    "low_texture": "top-box luma std < 18 and saturation < 60 (fog, sky, haze)",
}
SATURATED_V = 235
BLOB_MIN_AREA = 4  # px
BLOB_MAX = 50  # largest blobs kept per frame


def box_cues(img, box) -> dict:
    import cv2
    import numpy as np

    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, max(x2, x1 + 1)), min(h, max(y2, y1 + 1))
    crop = img[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((hue <= 25) | (hue >= 165)) & (sat >= 90) & (val >= 90)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    s = {
        "saturated_frac": float((val >= SATURATED_V).mean()),
        "red_orange_frac": float(red.mean()),
        "cy_norm": (y1 + y2) / 2 / h,
        "area_frac": (x2 - x1) * (y2 - y1) / (w * h),
        "aspect_hw": (y2 - y1) / max(1, x2 - x1),
        "luma_std": float(gray.std()),
        "luma_mean": float(gray.mean()),
        "sat_mean": float(np.mean(sat)),
    }
    cues = [
        k
        for k, ok in (
            ("bright_light", s["saturated_frac"] >= 0.05),
            ("red_orange", s["red_orange_frac"] >= 0.25),
            ("lower_frame", s["cy_norm"] > 0.6),
            ("tall_streak", s["aspect_hw"] >= 2),
            ("small_box", s["area_frac"] < 0.001),
            ("low_texture", s["luma_std"] < 18 and s["sat_mean"] < 60),
        )
        if ok
    ]
    return {**{k: round(v, 4) for k, v in s.items()}, "cues": " ".join(cues)}


def light_blobs(img) -> list[list[int]]:
    """xyxy boxes of saturated (V >= 235) connected regions >= 4 px, largest first (<= 50)."""
    import cv2
    import numpy as np

    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2]
    n, _lab, stats, _c = cv2.connectedComponentsWithStats((v >= SATURATED_V).astype(np.uint8), 8)
    blobs = sorted(
        (stats[i] for i in range(1, n) if stats[i][4] >= BLOB_MIN_AREA), key=lambda s: -s[4]
    )[:BLOB_MAX]
    return [[int(x), int(y), int(x + w), int(y + h)] for x, y, w, h, _a in blobs]
