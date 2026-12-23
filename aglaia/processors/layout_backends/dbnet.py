# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""
PP-OCRv4 mobile text detection backend via OpenCV dnn (DBNet++ family).

Smaller (~5 MB) and more accurate than EAST. Loaded as ONNX via cv2.dnn so
no Paddle / onnxruntime install is required.

Model file: `en_PP-OCRv4_mobile_det.onnx`. Pre-converted ONNX releases are
available from the RapidOCR project:
  https://github.com/RapidAI/RapidOCR/releases

Resolution order:
  1. `AGLAIA_DBNET_MODEL` env var (absolute path)
  2. `./model/en_PP-OCRv4_mobile_det.onnx`
  3. Common absolute paths used by this repo
"""
import math
import os
from pathlib import Path
from typing import List

import cv2
import numpy as np

from aglaia.processors.layout_backends.base import LayoutBackend, BBox

# PP-OCR det model — any of v3/v4/v5, mobile or server. Same DBNet pipeline.
KNOWN_FILENAMES = [
    "en_PP-OCRv5_mobile_det.onnx",
    "en_PP-OCRv5_server_det.onnx",
    "PP-OCRv5_mobile_det.onnx",
    "PP-OCRv5_server_det.onnx",
    "en_PP-OCRv4_mobile_det.onnx",
    "en_PP-OCRv4_server_det.onnx",
    "PP-OCRv4_mobile_det.onnx",
    "PP-OCRv4_server_det.onnx",
    "en_PP-OCRv3_det_mobile.onnx",
    "en_PP-OCRv3_mobile_det.onnx",
    "PP-OCRv3_mobile_det.onnx",
]
# cwd-relative first, then the repo root (parents[3] = repo) so models drop
# into ./model[s] resolve regardless of where the app is launched from.
_REPO_ROOT = Path(__file__).resolve().parents[3]
SEARCH_DIRS = [
    "./model",
    "./models",
    str(_REPO_ROOT / "model"),
    str(_REPO_ROOT / "models"),
]

# ImageNet normalization (Paddle convention, scaled to 0-255 space).
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255.0
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255.0


def _resolve_model_path() -> Path:
    env = os.environ.get("AGLAIA_DBNET_MODEL")
    if env and Path(env).exists():
        return Path(env)
    dirs: list[str] = []
    try:
        from aglaia.app_data import models_dir as _md
        dirs.append(str(_md()))
    except Exception:
        pass
    dirs.extend(SEARCH_DIRS)
    for d in dirs:
        d_path = Path(d)
        if not d_path.exists():
            continue
        for fname in KNOWN_FILENAMES:
            p = d_path / fname
            if p.exists():
                return p
        # Fallback: anything matching PP-OCR*det*.onnx in the dir
        matches = sorted(d_path.glob("*PP-OCR*det*.onnx")) + \
                  sorted(d_path.glob("*PP-OCR*Det*.onnx"))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        "PP-OCR detection ONNX not found. Looked in: "
        + ", ".join(SEARCH_DIRS)
        + ". Set AGLAIA_DBNET_MODEL to the absolute path, or drop the "
        "det model under model/ or models/ (any PP-OCR v3/v4/v5 det ONNX is fine)."
    )


def _round32(n: int) -> int:
    return max(32, ((n + 31) // 32) * 32)


# The normalised value of each uint8 level: one row per channel.
_NORM_LUT = ((np.arange(256, dtype=np.float32)[:, None] - _MEAN) / _STD).T


def _normalize(img_rgb: np.ndarray) -> np.ndarray:
    """RGB uint8 image → (1, 3, H, W) float32 blob, C-contiguous (setInput
    copies a transposed view much slower)."""
    out = np.empty((1, 3) + img_rgb.shape[:2], np.float32)
    for c in range(3):
        cv2.LUT(cv2.extractChannel(img_rgb, c), _NORM_LUT[c:c + 1],
                dst=out[0, c])
    return out


def _try_enable_gpu(net) -> bool:
    """Enable CUDA backend if the local OpenCV build supports it."""
    try:
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        # Some builds silently fall back; the only sure check is a dummy forward.
        dummy = np.zeros((1, 3, 32, 32), dtype=np.float32)
        net.setInput(dummy)
        net.forward()
        return True
    except Exception:
        try:
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        except Exception:
            pass
        return False


# Long side of the network input when `target_size` is 0 (auto): the image as
# PageDetector hands it over (already at `processing_dpi`), never shrunk below
# AUTO_MIN_SIDE nor grown past AUTO_MAX_SIDE. A fixed 960 used to shrink a
# 1920 px frame at 100 dpi to about 50 dpi, where a corner folio's text kernel
# measures 2-15 px² and falls under `min_area_px`: 1 folio in 13 survived on
# the test pages, 13 in 13 at the frame's own size. The cap bounds the cost
# (about 4× the pixels of 960) and stays clear of the size where cv2.dnn
# crashes outright (a long side of 2880).
AUTO_MIN_SIDE = 960
AUTO_MAX_SIDE = 1920

# The high-resolution pass runs at this fraction of the `input_side` size in
# auto, unless the print is small: a text line's kernel must stay at least
# MIN_KERNEL_PX thick in the reduced input. That is where the folios of a
# small-format book start to go; ordinary print loses none (see
# docs/processors.md).
REDUCED_SCALE = 0.8
MIN_KERNEL_PX = 8.4

# Margin kept around the 960 pass's text by `text_window`, as a fraction of
# the long side: 80 px at 100 dpi, 20 mm. The furthest folio that only the
# high-resolution pass sees was 45 px out, on 350 real captures.
WINDOW_MARGIN = 80 / 1920


def text_window(boxes, W: int, H: int):
    """(x0, y0, x1, y1): the part of a W×H image worth a high-resolution
    pass, given the `boxes` of the 960 pass. About half the frame: the rest
    is the table around the book and its blank margins.

    The boxes' bounds plus WINDOW_MARGIN, which holds the corner folios the
    960 pass misses. The 960 pass can also miss more than a folio, so the
    window opens further where the bounds leave room for it:

    - sideways by 1.5 page widths, when the text is not wider than one page
      (width < 1.1 × height; a spread is wider) and the free side could hold
      another one: the facing page may carry a few faint lines only. Not to
      the frame edge: a hand or a tool there is no page;
    - to the full height, when the text is too short for a full page: a
      short chapter end has its folio far below the last line.
    """
    if not boxes:
        return 0, 0, W, H
    bx0, by0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    bx1, by1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    w, h = bx1 - bx0, by1 - by0
    m = int(round(WINDOW_MARGIN * max(W, H)))
    x0, y0 = max(0, bx0 - m), max(0, by0 - m)
    x1, y1 = min(W, bx1 + m), min(H, by1 + m)
    if w < 1.1 * h:
        reach = int(1.5 * w)
        if bx0 >= 0.6 * w:
            x0 = max(0, bx0 - reach)
        if W - bx1 >= 0.6 * w:
            x1 = min(W, bx1 + reach)
    if h < max(0.5 * H, 0.55 * w):
        y0, y1 = 0, H
    return x0, y0, x1, y1


def reopen_window(boxes, win, W: int, H: int):
    """`win` with each side pushed out to the frame edge where one of the
    high-resolution `boxes` ends within a quarter of the margin of it: a
    line pitch, so the text goes on past the window. The 960 pass can stop
    short of the last lines when their print is small. A folio inside the
    margin stays clear of the edge and reopens nothing."""
    if not boxes:
        return win
    d = WINDOW_MARGIN * max(W, H) / 4
    x0, y0, x1, y1 = win
    return (0 if min(b[0] for b in boxes) < x0 + d else x0,
            0 if min(b[1] for b in boxes) < y0 + d else y0,
            W if max(b[2] for b in boxes) > x1 - d else x1,
            H if max(b[3] for b in boxes) > y1 - d else y1)


def _grow32(a: int, b: int, size: int, scale: float):
    """[a, b) grown inside [0, size) to a length that is a multiple of 32
    network pixels at `scale`, if the frame has room for it (else the whole
    frame: `_detect_at` then stretches it to the next multiple)."""
    need = int(math.ceil(_round32(int(math.ceil((b - a) * scale))) / scale))
    if need >= size:
        return 0, size
    a = min(max(0, a - (need - (b - a)) // 2), size - need)
    return a, a + need


class DbnetBackend(LayoutBackend):
    """
    PP-OCRv4 mobile detection (~5 MB ONNX). DBNet++-based.

    Output of the network is a probability map. We threshold, find contours,
    fit minAreaRects and return axis-aligned bboxes scaled back to original
    image coordinates. The boxes are the network's shrunk text KERNELS: no
    unclip (PaddleOCR's Vatti polygon dilation) here, since widened boxes
    bridge narrow gutters before page grouping. PageDetector unclips them
    after grouping, with `unclip_ratio` (`unclip_kernels`).
    """

    name = "dbnet"
    unclip_ratio = 1.5
    # After each detect(): (length, thickness) of each returned box's kernel
    # rotated rect, index-aligned. The thickness is the text's, whatever the
    # slant: the axis-aligned height of a line bent by the page curl is not.
    kernel_sizes: List[tuple] = []

    def __init__(self, target_size: int = 0, bin_thr: float = 0.3,
                 box_thr: float = 0.5, min_area_px: float = 16.0):
        path = _resolve_model_path()
        try:
            self.net = cv2.dnn.readNetFromONNX(str(path))
        except Exception as e:
            raise RuntimeError(f"Failed to load PP-OCRv4 det model at {path}: {e}")
        self.target_size = int(target_size)
        self.bin_thr = float(bin_thr)
        self.box_thr = float(box_thr)
        self.min_area_px = float(min_area_px)
        # Probe for a GPU backend (CUDA-built OpenCV).
        self.uses_gpu = _try_enable_gpu(self.net)
        self._model_path = path
        self._net_lo = None

    def _second_net(self):
        """The net of the AUTO_MIN_SIDE pass: a second instance, loaded on
        first use. cv2.dnn reallocates a net on every change of input
        shape, so one net alternating between the two sizes paid that on
        both passes of every frame (the 960 pass cost ~3x its own run
        time); two nets keep one shape each."""
        if getattr(self, "_net_lo", None) is None:
            try:
                self._net_lo = cv2.dnn.readNetFromONNX(str(self._model_path))
                _try_enable_gpu(self._net_lo)
            except cv2.error:
                self._net_lo = self.net
        return self._net_lo

    def input_side(self, H: int, W: int) -> int:
        """Long side of the network input for an H×W image: `target_size`,
        or with 0 (auto) the image's own long side clamped into
        [AUTO_MIN_SIDE, AUTO_MAX_SIDE]."""
        if self.target_size > 0:
            return self.target_size
        return min(AUTO_MAX_SIDE, max(AUTO_MIN_SIDE, max(H, W)))

    def detect(self, img_rgb: np.ndarray) -> List[BBox]:
        """Text boxes at `input_side`, completed by a pass at AUTO_MIN_SIDE
        when that is larger.

        The network is not monotonic in scale. A higher input finds the small
        corner folios, but it stops firing on some short, sparse lines it
        sees at 960: a centred "- 5 -" folio above a chapter title scores
        ~1e-9 at 1600 px against 1.0 at 960 (10 pages in 306 lost one that
        way). So the 960 pass runs too, at a quarter of the pixels, and adds
        each box of its own that touches none of the high-resolution boxes.

        It runs first, and the high-resolution pass then only covers the
        `text_window` around what it found."""
        self.kernel_sizes = []
        if self.net is None or img_rgb is None or img_rgb.size == 0:
            return []
        H, W = img_rgb.shape[:2]
        side = self.input_side(H, W)
        if side <= AUTO_MIN_SIDE:
            found = self._detect_at(img_rgb, side)
        else:
            lo = self._detect_at(img_rgb, AUTO_MIN_SIDE, net=self._second_net())
            scale = side / max(H, W)
            min_area = self.min_area_px
            if self.target_size <= 0 and lo and REDUCED_SCALE * scale * float(
                    np.median([k[1] for _, k in lo])) >= MIN_KERNEL_PX:
                scale *= REDUCED_SCALE
                min_area *= REDUCED_SCALE ** 2
            win = text_window([b for b, _ in lo], W, H)
            found = self._detect_window(img_rgb, win, scale, min_area)
            wider = reopen_window([b for b, _ in found], win, W, H)
            if wider != win:
                found = self._detect_window(img_rgb, wider, scale, min_area)

            def touches(a, b):
                return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]
            hi = [b for b, _ in found]
            found += [(b, k) for b, k in lo
                      if not any(touches(b, o) for o in hi)]
        self.kernel_sizes = [k for _, k in found]
        return [b for b, _ in found]

    def _detect_window(self, img_rgb: np.ndarray, win, scale: float,
                       min_area: float):
        """`_detect_at` on the part `win` of the image, in image pixels."""
        H, W = img_rgb.shape[:2]
        x0, x1 = _grow32(win[0], win[2], W, scale)
        y0, y1 = _grow32(win[1], win[3], H, scale)
        side = int(round(scale * max(y1 - y0, x1 - x0)))
        return [((b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0), k)
                for b, k in self._detect_at(img_rgb[y0:y1, x0:x1], side,
                                          min_area=min_area)]

    def _detect_at(self, img_rgb: np.ndarray, side: int, net=None,
                   min_area=None):
        """[(bbox, (length, thickness))] at one input size: the axis-aligned
        box, and the sides of the kernel's rotated rect (`kernel_sizes`), in
        `img_rgb` pixels. `net` defaults to the main one, `min_area` (network
        px²) to `min_area_px`."""
        min_area = self.min_area_px if min_area is None else min_area
        net = self.net if net is None else net
        H, W = img_rgb.shape[:2]
        scale = side / max(H, W)
        newH = _round32(int(H * scale))
        newW = _round32(int(W * scale))
        if newH == 0 or newW == 0:
            return []
        rH = H / float(newH)
        rW = W / float(newW)

        resized = cv2.resize(img_rgb, (newW, newH), interpolation=cv2.INTER_LINEAR)
        blob = _normalize(resized)
        net.setInput(blob)
        pred = net.forward()  # (1, 1, newH, newW) typically
        prob = pred[0, 0] if pred.ndim == 4 else pred[0]

        binary = (prob > self.bin_thr).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST,
                                       cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in contours:
            if len(c) < 3:
                continue
            area = cv2.contourArea(c)
            if area < min_area:
                continue
            # Score: mean network probability inside the contour mask, drawn
            # in the contour's own bounding rect (a full-frame mask per
            # contour made this grow with boxes × pixels).
            bx, by, bw, bh = cv2.boundingRect(c)
            mask = np.zeros((bh, bw), np.uint8)
            cv2.drawContours(mask, [c], -1, 255, -1, offset=(-bx, -by))
            score = float(cv2.mean(prob[by:by + bh, bx:bx + bw], mask)[0])
            if score < self.box_thr:
                continue

            rect = cv2.minAreaRect(c)
            box = cv2.boxPoints(rect).astype(np.float32)
            box[:, 0] *= rW
            box[:, 1] *= rH
            x0 = int(max(0, box[:, 0].min()))
            y0 = int(max(0, box[:, 1].min()))
            x1 = int(min(W, box[:, 0].max()))
            y1 = int(min(H, box[:, 1].max()))
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            k = 0.5 * (rW + rH)
            out.append(((x0, y0, x1, y1),
                        (max(rect[1]) * k, min(rect[1]) * k)))
        return out
