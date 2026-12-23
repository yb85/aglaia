# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Synthetic ID-1 card frames with ground truth, for the card-DPI tests.

A card (rounded corners r = 3.18 mm, chip, logo, embossed digits) is put on a
plane and projected through a real pinhole camera (f = 0.75·W, 1280×720), on a
book page with text, a blank page, a desk, or next to a paperback page of
aspect 1.62. Shadow, vignetting, blur, noise and JPEG are added.

Ground-truth DPI is f·25.4/Z at the card centre: the px/inch of a
fronto-parallel plane at the card's depth, i.e. what the scanner needs. The
ground-truth quad is the projected SHARP-corner rectangle. Everything is
seeded, so a frame is identical on every run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

L_MM, S_MM, R_MM = 85.60, 53.98, 3.18
W, H = 1280, 720
F = 0.75 * W
PXMM = 8  # card texture resolution (px per mm)


@dataclass
class Frame:
    bgr: np.ndarray
    quad: np.ndarray | None   # (4, 2) sharp-corner GT quad, or None
    dpi: float | None         # GT dpi at the card centre
    K: np.ndarray             # camera matrix the frame was rendered with
    page: np.ndarray | None = None   # (4, 2) lone paperback page outline
    text: np.ndarray | None = None   # (4, 2) card-shaped block of text lines


def camera_matrix(w: int = W, h: int = H) -> np.ndarray:
    return np.array([[0.75 * w, 0, w / 2], [0, 0.75 * w, h / 2], [0, 0, 1]], np.float64)


def _card_texture(rng: np.random.Generator, kind: str) -> np.ndarray:
    w, h = int(L_MM * PXMM), int(S_MM * PXMM)
    base = {"dark": rng.integers(20, 70, 3),
            "light": rng.integers(170, 215, 3),
            "white": np.array([238, 240, 242])}.get(kind)
    if base is None:  # "colour": a saturated hue
        base = np.array([200, 90, 30])[rng.permutation(3)]
    img = np.empty((h, w, 3), np.float32)
    img[:] = base
    if kind != "white":
        img += np.linspace(-15, 15, w, dtype=np.float32)[None, :, None]
    s = PXMM / 10.0
    cx, cy = int(10 * PXMM), int(18 * PXMM)
    cv2.rectangle(img, (cx, cy), (cx + int(120 * s), cy + int(95 * s)), (90, 170, 210), -1)
    cv2.circle(img, (w - int(140 * s), h - int(80 * s)), int(45 * s), (30, 30, 200), -1)
    cv2.circle(img, (w - int(80 * s), h - int(80 * s)), int(45 * s), (0, 160, 240), -1)
    ink = (230, 230, 230) if kind in ("dark", "colour") else (60, 60, 60)
    img = np.clip(img, 0, 255).astype(np.uint8)   # OpenCV 5 writes text on 8-bit only
    cv2.putText(img, "4970 1234 5678 9012", (int(70 * s), int(330 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6 * s, ink, max(1, int(4 * s)), cv2.LINE_AA)
    return img.astype(np.float32)


def _card_mask() -> np.ndarray:
    w, h = int(L_MM * PXMM), int(S_MM * PXMM)
    m = np.zeros((h, w), np.uint8)
    r = int(R_MM * PXMM)
    cv2.rectangle(m, (r, 0), (w - 1 - r, h - 1), 255, -1)
    cv2.rectangle(m, (0, r), (w - 1, h - 1 - r), 255, -1)
    for x, y in ((r, r), (w - 1 - r, r), (w - 1 - r, h - 1 - r), (r, h - 1 - r)):
        cv2.circle(m, (x, y), r, 255, -1, cv2.LINE_AA)
    return m


def _paperback(img: np.ndarray, dpi: float, cx: float, cy: float, rot: float,
               curl: bool = False) -> np.ndarray:
    """Draw a 110 × 178 mm page (aspect 1.62); return its sharp-corner box.
    `curl`: corners rounded like an ID-1 card's, scaled to the page (r =
    3.18 / 53.98 of the short side) — the worst case of a page curl."""
    ppm = dpi / 25.4
    w, h = 110 * ppm, 178 * ppm
    box = cv2.boxPoints(((cx, cy), (w, h), rot))
    if not curl:
        cv2.fillConvexPoly(img, box.astype(np.int32), (225, 235, 240), cv2.LINE_AA)
        return box
    r = R_MM / S_MM * w
    pts = []
    for (sx, sy), a0 in (((1, 1), 0), ((-1, 1), 90), ((-1, -1), 180), ((1, -1), 270)):
        t = np.radians(np.linspace(a0, a0 + 90, 16))
        pts += list(zip(sx * (w / 2 - r) + r * np.cos(t), sy * (h / 2 - r) + r * np.sin(t)))
    c, s_ = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    poly = np.array([(cx + c * x - s_ * y, cy + s_ * x + c * y) for x, y in pts])
    cv2.fillConvexPoly(img, np.round(poly * 16).astype(np.int32), (225, 235, 240),
                       cv2.LINE_AA, shift=4)
    return box


def background(rng: np.random.Generator, kind: str, dpi: float = 120.0
               ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """`page` (text page on a desk), `blank` (page, no text), `wood`, `grey`,
    `dark` (desk), `paperback` (a lone card-shaped page on a dark desk),
    `paperback_curl` (the same, landscape, its corners rounded like a card's).
    Also returns the outlines a detector could take for a card: `page` (the
    paperback page) and `text` (lines from the first one down, as tall as
    the text width / 1.586)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    info: dict[str, np.ndarray] = {}
    if kind in ("page", "blank"):
        img = np.full((H, W, 3), rng.uniform(60, 110), np.float32)
        px0, py0 = int(rng.uniform(0.02, 0.12) * W), int(rng.uniform(0.0, 0.08) * H)
        px1, py1 = W - int(rng.uniform(0.02, 0.12) * W), H - int(rng.uniform(0.0, 0.08) * H)
        img[py0:py1, px0:px1] = rng.uniform(232, 248)
        img[py0:py1, px0:px1, 0] -= rng.uniform(0, 12)  # warm paper
        # 11 pt body text as solid word bars (harsher than real glyphs).
        lh, xh = max(6, int(dpi * 0.19)), max(2, int(dpi * 0.075))
        x0, x1 = px0 + int(dpi * 0.8), px1 - int(dpi * 0.8)
        y = y_top = py0 + int(dpi * 0.8)
        while kind == "page" and y < py1 - int(dpi * 0.8):
            x = x0
            while x < x1:
                ww = int(rng.uniform(0.15, 0.7) * dpi)
                cv2.rectangle(img, (x, y), (min(x + ww, x1), y + xh), (70, 70, 70), -1)
                x += ww + int(dpi * 0.07)
            y += lh
        if kind == "page":
            n = max(1, round((x1 - x0) / 1.586 / lh))
            y_bot = y_top + (n - 1) * lh + xh
            info["text"] = np.array([[x0, y_top], [x1, y_top], [x1, y_bot], [x0, y_bot]],
                                    np.float32)
        img = cv2.GaussianBlur(img, (0, 0), 1.2)
    elif kind in ("paperback", "paperback_curl"):
        img = np.full((H, W, 3), rng.uniform(35, 60), np.float32)
        curl = kind == "paperback_curl"   # landscape: up to half the frame fits
        info["page"] = _paperback(img, dpi, rng.uniform(0.4, 0.6) * W, 0.5 * H,
                                  rng.uniform(-5, 5) + 90 * curl, curl=curl)
    elif kind == "wood":
        base = np.array([40, 85, 140], np.float32) * rng.uniform(0.7, 1.2)
        grain = np.sin(yy / rng.uniform(6, 14) + 3 * np.sin(xx / 200.0)) * 18
        grain += cv2.GaussianBlur(rng.normal(0, 25, (H, W)).astype(np.float32), (0, 0), 3)
        img = base[None, None, :] + grain[..., None]
    elif kind == "grey":
        img = np.full((H, W, 3), rng.uniform(120, 170), np.float32)
        img += cv2.GaussianBlur(rng.normal(0, 10, (H, W)).astype(np.float32), (0, 0), 2)[..., None]
    else:  # dark desk
        img = np.full((H, W, 3), rng.uniform(30, 55), np.float32)
        img += cv2.GaussianBlur(rng.normal(0, 6, (H, W)).astype(np.float32), (0, 0), 2)[..., None]
    return img, info


def _homography(dpi: float, rot: float, tilt_x: float, tilt_y: float,
                u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """(texture px → image, card mm centred → image)."""
    Z = F * 25.4 / dpi
    a, b, c = map(math.radians, (tilt_x, tilt_y, rot))
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    Rm = Rz @ Rx @ Ry
    t = np.array([(u - W / 2) * Z / F, (v - H / 2) * Z / F, Z])
    Hm = camera_matrix() @ np.column_stack([Rm[:, 0], Rm[:, 1], t])
    T = np.array([[1 / PXMM, 0, -L_MM / 2], [0, 1 / PXMM, -S_MM / 2], [0, 0, 1]])
    return Hm @ T, Hm


def _finish(rng: np.random.Generator, out: np.ndarray, blur: float, noise: float) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    out = out * (1 - 0.3 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2))[..., None]
    if blur > 0:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    out = np.clip(out + rng.normal(0, noise, out.shape), 0, 255).astype(np.uint8)
    _ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def render(*, seed: int = 0, dpi: float = 120.0, rot: float = 3.0,
           tilt_x: float = 0.0, tilt_y: float = 0.0,
           u: float = 0.5, v: float = 0.5, bg: str = "page", card: str = "dark",
           paperback_at: tuple[float, float] | None = None, curl: bool = False,
           blur: float = 0.8, noise: float = 2.5) -> Frame:
    """One card frame. `u`, `v`: card centre as a fraction of the frame.
    `tilt_y` turns the card about its short axis (the long side
    foreshortens). `paperback_at=(x, y)` adds a paperback page (fraction of
    the frame) next to the card, with card-like corners if `curl`; its
    outline is `Frame.page`."""
    rng = np.random.default_rng(seed)
    img, _info = background(rng, bg, dpi)
    page = None
    if paperback_at is not None:
        page = _paperback(img, dpi, paperback_at[0] * W, paperback_at[1] * H, 2.0, curl)
    Ht, Hm = _homography(dpi, rot, tilt_x, tilt_y, u * W, v * H)
    tex = cv2.warpPerspective(_card_texture(rng, card), Ht, (W, H))
    wm = cv2.warpPerspective(_card_mask().astype(np.float32) / 255.0, Ht, (W, H))[..., None]
    sh = np.roll(cv2.GaussianBlur(wm[..., 0], (0, 0), 4), (3, 3), (0, 1))[..., None]
    out = img * (1 - 0.25 * sh * (1 - wm))
    out = out * (1 - wm) + tex * wm
    corners = np.array([[[-L_MM / 2, -S_MM / 2], [L_MM / 2, -S_MM / 2],
                         [L_MM / 2, S_MM / 2], [-L_MM / 2, S_MM / 2]]], np.float32)
    quad = cv2.perspectiveTransform(corners, Hm)[0]
    return Frame(_finish(rng, out, blur, noise), quad, float(dpi), camera_matrix(), page)


def render_empty(*, seed: int = 0, bg: str = "page", dpi: float = 120.0) -> Frame:
    """A negative: the background alone, no card."""
    rng = np.random.default_rng(seed)
    img, info = background(rng, bg, dpi)
    return Frame(_finish(rng, img, 0.0, 2.5), None, None, camera_matrix(),
                 info.get("page"), info.get("text"))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a = cv2.convexHull(np.asarray(a, np.float32).reshape(-1, 2))
    b = cv2.convexHull(np.asarray(b, np.float32).reshape(-1, 2))
    inter, _ = cv2.intersectConvexConvex(a, b)
    return float(inter / (cv2.contourArea(a) + cv2.contourArea(b) - inter + 1e-9))
