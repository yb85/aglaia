#!/usr/bin/env python3
# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Validation harness for the geometric steps (TrapezoidalCorrection + PageDewarper, #251).

Why another harness. `ab_pipeline.py` scores one number, the straightness of
the output baselines, and that number is saturated: it barely separates a good
dewarp from a bad one, says nothing about horizontal scale, and false-alarms
on dot-leader index pages. A change to trap or dewarp could not be measured
with it. This harness measures the geometry itself, three ways:

  1. SYNTHETIC — pages with GROUND TRUTH IN MM. A text page is rendered on a
     known surface (spine curl, cylinder bow, corner lift, outer-edge press)
     and photographed by a known pinhole camera at a known pose; the REAL
     pipeline steps (pages_bw → pages_deskew → pages_trap → pages_dewarp of
     the pipeline YAML, in-process) run on those pixels. Every output pixel is
     then traced back to the page through the transforms the steps stamped
     (`replay_params` → `forward_transform`, the same geometry replay fuses)
     and the renderer's exact pixel → page map. After the best similarity
     (rotation + uniform scale + shift — anything more is an error), the
     residual in mm is the score: RMS and max, in x and y, over the text
     block and separately over its gutter third.

  2. FIXTURE CORPUS — the committed 3-book / 12-page corpus through the real
     CLI (`ab_pipeline.run_variant`, own process group), scored with the
     legacy baseline deviation (the 0.923 px of docs/processors.md, so the
     regression gate stays comparable) PLUS the real-page metrics below.
     Needs a layout model (`aglaia setup`); reported as skipped without one.

  3. REAL PROJECTS (opt-in, `--real a.agl …`) — the user's own projects,
     opened READ-ONLY (`?mode=ro`), never re-written. Stored outputs only, so
     a book of 500 pages scores in a minute or two. Pages the user corrected
     with a manual quad are re-run automatically in-process and the automatic
     keystone is scored against the user's one (their quad is the ground
     truth).

  4. A/B ON RAW CAPTURES (opt-in, `--ab PIPELINE --real a.agl …`) — the raw
     camera frames stored in the projects, re-run in memory from the first
     step through two pipelines, and compared page by page. The only mode
     that judges a change on real pages before anything is re-processed.
     Same read-only access; `--sample` random captures per project.

Real-page metrics (fixture and real modes), per page:
  * `curv`    legacy baseline deviation from straight, px (ab_pipeline);
  * `vert`    margin verticality: |tilt| of the left / right text margins in
              the output, degrees (worst of the two; justified pages only —
              lines are kept when their end sits within 1.5 x-heights of the
              median);
  * `jx`      horizontal-scale uniformity INSIDE the text-line support: p98/p2
              of the local x-scale of the dewarp's backward map, over output
              cells covered by text lines (≈ 1.0–1.3 on a healthy page; the
              whole-page version of the review inflated on extrapolated
              margins and gutter decompression);
  * `gx`, `gv` the glyph ruler (`aglaia/processors/glyph_ruler.py`): the
              horizontal error in mm that uneven letter widths imply, and the
              letter-size change from top to bottom in %. The only real-page
              numbers that see the horizontal scale of the TEXT itself, not
              of the fitted map. Font-size changes do not count; None on a
              page with too few separate letters. Also reported on synthetic
              pages, next to the truth;
  * `flags`   the review signals of #249: T1 implausible quad, D1 clamped
              curl on a weak page, D2 stretch on a weak page, D3 extreme
              stretch. "Weak" is approximated as a trap with < 10 baselines
              or a trap fallback, because the dewarp meta does not store its
              span count (the corpus screen did the same).

Regression bookkeeping, in every mode:
  * `stamps`  a digest of the replay maps rebuilt from stored stamps (the
              committed `tests/fixtures/geometry/replay_stamps.json` by
              default; every stored stamp of a `--real` project). An old
              stamp must replay bit-identically after a change: the digest
              must not move. A float digest is only comparable on one
              machine and one dependency set — compare runs from the same
              box.
  * `perf`    trap + dewarp p50 ms (in-process for synthetic, `nodes.elapsed_ms`
              for the fixture run).

Usage:

    uv run python scripts/geometry_harness.py                       # synthetic + fixture + stamps
    uv run python scripts/geometry_harness.py --json now.json       # … and save the report
    uv run python scripts/geometry_harness.py --compare before.json # … and diff against a saved one
    uv run python scripts/geometry_harness.py --real ~/scans/book.agl [more.agl …]
    uv run python scripts/geometry_harness.py --only synthetic -k cyl   # a subset

`--set Processor.option=value` overrides a pipeline option for the synthetic
run and the fixture run alike (same syntax as one ab_pipeline variant), so an
A/B is two runs and a `--compare`.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import platform
import random
import sqlite3
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

STAMPS_FIXTURE = REPO / "tests" / "fixtures" / "geometry" / "replay_stamps.json"
#: The steps the synthetic run executes, by pipeline step name: everything
#: from the binarizer on, i.e. what follows PageDetector's crop and the 300 dpi
#: normalisation (the renderer produces that crop directly). MarginSetter is
#: left out: it is a crop, and the score is taken on the dewarp output.
SYNTH_STEPS = ("pages_bw", "pages_deskew", "pages_trap", "pages_dewarp")
#: The geometric steps scored for time — the pair, or the joint step (#257)
#: that replaces it in `book_curved_joint`.
GEOMETRY = ("TrapezoidalCorrection", "PageDewarper", "PageRectifier")


def synth_step_names(steps: list[dict]) -> tuple[str, ...]:
    """The steps the synthetic run executes: SYNTH_STEPS when the pipeline
    has them, else everything from the binarizer up to the output margin (a
    pipeline whose geometry is another step, e.g. PageRectifier)."""
    names = [s.get("name") for s in steps]
    if all(n in names for n in SYNTH_STEPS):
        return SYNTH_STEPS
    procs = [s.get("processor") for s in steps]
    a = procs.index("Binarizer")
    b = procs.index("MarginSetter") if "MarginSetter" in procs else len(procs)
    return tuple(names[a:b])


# ═════════════════════════════ synthetic pages ═════════════════════════════

WORDS = ("lorem ipsum dolor sit amet consectetur adipiscing elit sed do "
         "eiusmod tempor incididunt ut labore et dolore magna aliqua enim ad "
         "minim veniam quis nostrud exercitation ullamco laboris nisi aliquip "
         "ex ea commodo consequat duis aute irure in reprehenderit voluptate "
         "velit esse cillum fugiat nulla pariatur excepteur sint occaecat "
         "cupidatat non proident sunt culpa qui officia deserunt mollit anim "
         "id est laborum").split()


@dataclass(frozen=True)
class Scene:
    """One synthetic capture. Lengths in mm, angles in degrees.

    Page frame: origin at the page centre, x to the right, y DOWN (image
    convention), z toward the camera. The surface height is a sum of terms
    in the distance from the binding `b` (0 at the spine, `page_w` at the
    outer edge) and in y:

      spine curl   lift_mm · (1 − e^(−b / lift_scale_mm))    rises off the spine
      cylinder     bow_mm · sin(π b / page_w)                 a bowed sheet
      corner lift  corner_mm · (b/W)² · (1 − (y+H/2)/H)²      outer TOP corner
      edge press   −press_mm · e^(−(W−b)/12) · cos²(π y / H)  thumb on the outer edge

    The first two depend on b only — a developable cylinder, rulings ∥ y,
    which is exactly the production model's family (with a different profile:
    exponential, not cubic). The last two make the height vary along y,
    which the cylinder cannot represent (FM5 of the review): they measure how
    gracefully the fit degrades, not whether it is exact.

    Flat coordinates: u = arc length along the row from the page's LEFT edge,
    v = y + H/2. Exact (an isometry) for the cylinder terms; for the y-varying
    terms the stretch along the columns is ignored — second order in the
    y-slope, < 0.1 % for the lifts used here.
    """
    name: str
    lift_mm: float = 0.0
    lift_scale_mm: float = 22.0
    bow_mm: float = 0.0
    corner_mm: float = 0.0
    press_mm: float = 0.0
    pitch_deg: float = 0.0          # about the camera x axis (top edge away)
    yaw_deg: float = 0.0            # about the camera y axis
    roll_deg: float = 0.0           # in-plane rotation (SkewFinder's job)
    binding: str = "left"           # "left" = a right-hand page of a spread
    layout: str = "justified"       # justified | centred | ragged
    page_w: float = 140.0
    page_h: float = 215.0
    distance_mm: float = 420.0
    #: Page centre offset from the optical axis, mm, in the page plane. A page
    #: of a spread sits beside the axis (the spine is near the centre of the
    #: frame), which is what makes the keystone asymmetric.
    offset_mm: tuple[float, float] = (75.0, 0.0)
    dpi: float = 300.0              # px/inch at the page centre
    font_pt: float = 11.0
    seed: int = 0

    @property
    def page_side(self) -> str:
        # PageDetector convention: the RIGHT page of a spread has its binding
        # on the left.
        return "right" if self.binding == "left" else "left"


@dataclass
class Rendered:
    """A synthetic page crop and its ground truth."""
    image: np.ndarray               # uint8 gray, the PageDetector-style crop
    truth_u: np.ndarray             # float32 mm per crop pixel, NaN off the page
    truth_v: np.ndarray
    text_box_mm: tuple[float, float, float, float]   # u0, v0, u1, v1 of the text block
    gutter_u: tuple[float, float]   # u-range of the gutter third of the text block
    dpi: float
    #: The optical axis in crop px — what PageDetector stamps as the
    #: `principal_point` meta on a real capture (#259).
    pp: tuple[float, float] = (0.0, 0.0)


def default_scenes() -> list[Scene]:
    """The committed scene set: flat to strong curl, pitch 0–12°, yaw 0–5°,
    both bindings, justified / centred / ragged layouts, and the two
    non-cylindrical deformations. Edit with care — baselines in
    docs/development.md are keyed to these names."""
    S = Scene
    return [
        S("flat_frontal", offset_mm=(0.0, 0.0)),
        S("flat_pitch8_yaw3", pitch_deg=8, yaw_deg=3),
        S("curl_mild", lift_mm=6, lift_scale_mm=25, pitch_deg=4, yaw_deg=2),
        S("curl_default", lift_mm=18, pitch_deg=4, yaw_deg=2),
        S("curl_strong", lift_mm=30, lift_scale_mm=15, pitch_deg=6, yaw_deg=4),
        S("curl_pitch12", lift_mm=12, pitch_deg=12),
        S("curl_yaw5_roll1", lift_mm=12, pitch_deg=2, yaw_deg=5, roll_deg=1.0),
        S("curl_left_page", lift_mm=15, pitch_deg=4, yaw_deg=-2, binding="right",
          offset_mm=(-75.0, 0.0)),
        S("bow_cylinder", bow_mm=8, pitch_deg=3, yaw_deg=1),
        S("corner_lift", lift_mm=12, corner_mm=8, pitch_deg=4, yaw_deg=2),
        S("edge_press", lift_mm=15, press_mm=6, pitch_deg=4, yaw_deg=2),
        S("centred_layout", lift_mm=12, pitch_deg=4, yaw_deg=2, layout="centred"),
        S("ragged_layout", lift_mm=12, pitch_deg=4, yaw_deg=2, layout="ragged"),
    ]


def _font_path() -> str:
    import matplotlib  # STIX ships inside matplotlib: present on every CI runner
    return str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "STIXGeneral.ttf")


def _height(sc: Scene, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Surface height toward the camera, mm (see `Scene`)."""
    W, H = sc.page_w, sc.page_h
    b = (x + W / 2) if sc.binding == "left" else (W / 2 - x)
    z = np.zeros(np.broadcast(x, y).shape)
    if sc.lift_mm:
        z = z + sc.lift_mm * (1.0 - np.exp(-np.maximum(b, 0.0) / sc.lift_scale_mm))
    if sc.bow_mm:
        z = z + sc.bow_mm * np.sin(np.pi * np.clip(b / W, 0, 1))
    if sc.corner_mm:
        z = z + sc.corner_mm * np.clip(b / W, 0, 1) ** 2 * np.clip(1 - (y + H / 2) / H, 0, 1) ** 2
    if sc.press_mm:
        z = z - sc.press_mm * np.exp(-np.maximum(W - b, 0.0) / 12.0) * np.cos(np.pi * y / H) ** 2
    return z


def _rotation(sc: Scene) -> np.ndarray:
    r, _ = cv2.Rodrigues(np.array([math.radians(sc.pitch_deg), 0.0, 0.0]))
    y, _ = cv2.Rodrigues(np.array([0.0, math.radians(sc.yaw_deg), 0.0]))
    z, _ = cv2.Rodrigues(np.array([0.0, 0.0, math.radians(sc.roll_deg)]))
    return z @ y @ r


def _arc_table(sc: Scene, step: float = 0.1):
    """Row arc length u(x, y) from the left edge, on a grid: (xs, ys, U)."""
    W, H = sc.page_w, sc.page_h
    xs = np.arange(-W / 2, W / 2 + step, step)
    ys = np.arange(-H / 2, H / 2 + 1.0, 1.0)
    Z = _height(sc, xs[None, :], ys[:, None])
    dz = np.diff(Z, axis=1)
    seg = np.sqrt(step ** 2 + dz ** 2)
    U = np.concatenate([np.zeros((len(ys), 1)), np.cumsum(seg, axis=1)], axis=1)
    return xs, ys, U


def _text_texture(sc: Scene, flat_w: float, px_mm: float):
    """The flat page: a gray texture at `px_mm` px/mm, and the text block box
    in mm. Margins: 18 mm at the binding, 15 at the outer edge, 20 top,
    25 bottom; paragraphs of 5–9 lines with an indent on justified pages."""
    from PIL import Image, ImageDraw, ImageFont
    Wt, Ht = int(math.ceil(flat_w * px_mm)), int(math.ceil(sc.page_h * px_mm))
    im = Image.new("L", (Wt, Ht), 238)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(_font_path(), size=max(4, round(sc.font_pt / 72 * 25.4 * px_mm)))
    rnd = random.Random(sc.seed)
    inner, outer = 18.0, 15.0
    left = inner if sc.binding == "left" else outer
    right = flat_w - (outer if sc.binding == "left" else inner)
    top, bottom = 20.0, sc.page_h - 25.0
    lead = sc.font_pt * 1.25 / 72 * 25.4
    x0, x1 = left * px_mm, right * px_mm
    width = x1 - x0
    ascent = font.getmetrics()[0]
    y = top
    para_left = 0
    while y + lead <= bottom:
        if para_left <= 0:
            para_left = rnd.randint(5, 9)
        para_left -= 1
        last = para_left == 0
        indent = 6.0 * px_mm if (sc.layout == "justified" and para_left == rnd.randint(4, 8)) else 0.0
        if sc.layout == "justified":
            target = width - indent
            if last:
                target *= rnd.uniform(0.3, 0.8)
        elif sc.layout == "ragged":
            target = width * rnd.uniform(0.7, 1.0)
        else:
            target = width * rnd.uniform(0.35, 0.9)
        words: list[str] = []
        while True:
            w = rnd.choice(WORDS)
            if d.textlength(" ".join(words + [w]), font=font) > target:
                break
            words.append(w)
        if not words:
            words = [rnd.choice(WORDS)]
        ty = (y + 0.8 * lead) * px_mm - ascent        # baseline at 0.8 lead
        if sc.layout == "justified" and not last and len(words) > 1:
            lens = [d.textlength(w, font=font) for w in words]
            gap = (target - sum(lens)) / (len(words) - 1)
            cx = x0 + indent
            for w, L in zip(words, lens):
                d.text((cx, ty), w, font=font, fill=20)
                cx += L + gap
        else:
            s = " ".join(words)
            L = d.textlength(s, font=font)
            cx = x0 + (0 if sc.layout != "centred" else (width - L) / 2) + indent
            d.text((cx, ty), s, font=font, fill=20)
        y += lead
    box = (left, top, right, y)
    return np.asarray(im), box


def render(sc: Scene) -> Rendered:
    """Photograph `sc` with a pinhole camera: ray-cast every crop pixel onto
    the surface (bisection along the ray — the surface is a height field over
    the page plane, so the ray crosses it once), read its flat (u, v) from the
    arc-length table and sample the flat texture there. The pixel → (u, v)
    maps ARE the ground truth."""
    px_mm = sc.dpi / 25.4
    f = px_mm * sc.distance_mm                  # focal, px: `dpi` at the page centre
    R = _rotation(sc)
    T = np.array([sc.offset_mm[0], sc.offset_mm[1], sc.distance_mm])
    xs, ys, U = _arc_table(sc)
    flat_w = float(U[:, -1].max())

    # Crop = projection of the page outline + a 2 mm border (PageDetector's
    # margin_mm), in a camera frame whose principal point is the origin.
    W, H = sc.page_w, sc.page_h
    t = np.linspace(-0.5, 0.5, 200)
    edge = np.concatenate([np.stack([t * W, np.full_like(t, -H / 2)], 1),
                           np.stack([np.full_like(t, W / 2), t * H], 1),
                           np.stack([t[::-1] * W, np.full_like(t, H / 2)], 1),
                           np.stack([np.full_like(t, -W / 2), t[::-1] * H], 1)])
    Pz = _height(sc, edge[:, 0], edge[:, 1])
    P = np.stack([edge[:, 0], edge[:, 1], -Pz], 1) @ R.T + T
    uv = f * P[:, :2] / P[:, 2:3]
    m = 2.0 * px_mm
    (u0, v0), (u1, v1) = uv.min(0) - m, uv.max(0) + m
    cw, ch = int(math.ceil(u1 - u0)), int(math.ceil(v1 - v0))

    # Ray-cast. Camera point on the ray of pixel (a, b): t·d with
    # d = (a/f, b/f, 1). In the page frame Q(t) = t·Rᵀd − RᵀT, and the ray
    # meets the sheet where g(t) = Q_z(t) + z(Q_x, Q_y) = 0. Solved on every
    # 4th pixel and interpolated: the hit point is a smooth function of the
    # pixel (the height field extends smoothly past the page edge), and the
    # bisection is what costs.
    step = 4
    cgw, cgh = cw // step + 2, ch // step + 2
    aa, bb = np.meshgrid(np.arange(cgw) * step + u0, np.arange(cgh) * step + v0)
    D = np.stack([aa / f, bb / f, np.ones_like(aa)], -1) @ R          # = (Rᵀ d)ᵀ
    C = R.T @ T
    zlo, zhi = -abs(sc.press_mm) - 2.0, sc.lift_mm + sc.bow_mm + sc.corner_mm + 2.0
    # Q_z = t·D_z − C_z;  bracket Q_z ∈ [−zhi, −zlo]: g < 0 at −zhi, > 0 at −zlo.
    lo = (C[2] - zhi) / D[..., 2]
    hi = (C[2] - zlo) / D[..., 2]
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        qx = mid * D[..., 0] - C[0]
        qy = mid * D[..., 1] - C[1]
        g = mid * D[..., 2] - C[2] + _height(sc, qx, qy)
        neg = g < 0
        lo = np.where(neg, mid, lo)
        hi = np.where(neg, hi, mid)
    tt = 0.5 * (lo + hi)
    gx, gy = np.meshgrid(np.arange(cw, dtype=np.float32) / step,
                         np.arange(ch, dtype=np.float32) / step)
    qx = cv2.remap((tt * D[..., 0] - C[0]).astype(np.float32), gx, gy, cv2.INTER_LINEAR)
    qy = cv2.remap((tt * D[..., 1] - C[1]).astype(np.float32), gx, gy, cv2.INTER_LINEAR)
    on = (np.abs(qx) <= W / 2) & (np.abs(qy) <= H / 2)
    # u from the arc table (bilinear), v = y + H/2.
    fx = (qx - xs[0]) / (xs[1] - xs[0])
    fy = (qy - ys[0]) / (ys[1] - ys[0])
    tu = cv2.remap(U.astype(np.float32), fx.astype(np.float32), fy.astype(np.float32),
                   cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    tv = (qy + H / 2).astype(np.float32)
    tu = np.where(on, tu, np.nan).astype(np.float32)
    tv = np.where(on, tv, np.nan).astype(np.float32)

    tex_mm = px_mm                             # texture ≈ camera resolution
    tex, box = _text_texture(sc, flat_w, tex_mm)
    tex = cv2.GaussianBlur(tex, (0, 0), 0.6)
    img = cv2.remap(tex, np.nan_to_num(tu * tex_mm, nan=-10).astype(np.float32),
                    np.nan_to_num(tv * tex_mm, nan=-10).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=55)
    img = np.where(on, img, 55).astype(np.uint8)
    rng = np.random.default_rng(sc.seed)
    img = np.clip(img.astype(np.float32) + rng.normal(0, 3.0, img.shape), 0, 255).astype(np.uint8)

    bu0, bv0, bu1, bv1 = box
    third = (bu1 - bu0) / 3
    gutter = (bu0, bu0 + third) if sc.binding == "left" else (bu1 - third, bu1)
    return Rendered(img, tu, tv, box, gutter, sc.dpi, (float(-u0), float(-v0)))


# ═════════════════════════════ running the steps ═══════════════════════════

def pipeline_steps(pipeline: str | Path = "book_curved_x2",
                   overrides: dict[str, Any] | None = None) -> list[dict]:
    """The pipeline YAML's steps, with `Processor.option` overrides applied."""
    p = Path(pipeline)
    if not p.suffix:
        p = REPO / "aglaia" / "config" / "pipelines" / f"{pipeline}.yaml"
    spec = yaml.safe_load(p.read_text())
    steps = spec.get("pipeline", [])
    for dotted, value in (overrides or {}).items():
        proc, _, key = dotted.partition(".")
        hit = [s for s in steps if s.get("processor") == proc]
        if not hit:
            raise SystemExit(f"no step with processor {proc!r} in {p.name}")
        for s in hit:
            s.setdefault("options", {})[key] = value
    return steps


def build_processor(step: dict):
    """Instantiate one step exactly as the chain does (unknown keys dropped;
    `inject_step_options` run with no calibration)."""
    from types import SimpleNamespace

    from aglaia.processors.registry import get_processor
    info = get_processor(step["processor"])
    if info is None:
        raise SystemExit(f"unknown processor {step['processor']!r}")
    opts = dict(step.get("options") or {})
    if info.inject_step_options is not None:
        opts = info.inject_step_options(opts, SimpleNamespace(options={})) or opts
    valid = {f.name for f in dataclasses.fields(info.option_cls)}
    return info.processor_cls(info.option_cls(**{k: v for k, v in opts.items() if k in valid}))


@dataclass
class StepRecord:
    name: str
    processor: str
    cls: Any
    in_wh: tuple[int, int]
    out_wh: tuple[int, int]
    params: dict | None             # the replay_params THIS step stamped
    meta: dict
    ms: float


def run_steps(image: np.ndarray, dpi: float, page_side: str,
              steps: list[dict], names=None, pp=None):
    """Run the named steps in-process on `image`; return the output buffer and
    one `StepRecord` per step. `pp`: the optical axis, stamped as the
    `principal_point` meta PageDetector gives a real page."""
    from aglaia.ImageBuffer import ImageBuffer, ImageType
    names = names or synth_step_names(steps)
    buf = ImageBuffer(image.copy(), ImageType.GRAY, dpi=dpi)
    buf.meta = {"page_side": page_side}
    if pp is not None:
        buf.meta["principal_point"] = [[float(pp[0]), float(pp[1])]]
    recs: list[StepRecord] = []
    by_name = {s.get("name"): s for s in steps}
    for nm in names:
        if nm not in by_name:
            raise SystemExit(f"pipeline has no step {nm!r}")
        proc = build_processor(by_name[nm])
        for k in ("replay_kind", "replay_params"):
            buf.meta.pop(k, None)       # a step that stamps nothing must not inherit
        in_wh = (buf.buffer.shape[1], buf.buffer.shape[0])
        t0 = time.perf_counter()
        out = proc.run(buf)
        ms = (time.perf_counter() - t0) * 1000
        if isinstance(out, list):
            out = out[0]
        recs.append(StepRecord(nm, by_name[nm]["processor"], type(proc), in_wh,
                               (out.buffer.shape[1], out.buffer.shape[0]),
                               out.meta.get("replay_params"), dict(out.meta), ms))
        buf = out
    return buf, recs


def _bilinear(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear sample of `img` at (N, 2) float (x, y) points; NaN outside."""
    from scipy.ndimage import map_coordinates
    return map_coordinates(np.asarray(img, np.float64), [pts[:, 1], pts[:, 0]],
                           order=1, mode="constant", cval=np.nan)


def trace_back(recs: list[StepRecord], pts: np.ndarray) -> np.ndarray:
    """Carry output points (N, 2) back to the first step's input frame
    through each COORDINATE step's `forward_transform` — the geometry the
    forward pass applied and the replay fuses. NaN where a point left the
    frame."""
    from aglaia.processors.abstraction import ReplayTrait
    from aglaia.processors.replay_transform import AffineTransform
    p = np.asarray(pts, np.float64).copy()
    for r in reversed(recs):
        if getattr(r.cls, "REPLAY_TRAIT", None) is not ReplayTrait.COORDINATE:
            if r.in_wh != r.out_wh:
                raise ValueError(f"{r.name}: non-coordinate step changed the frame")
            continue
        tr = r.cls.forward_transform(r.params, r.in_wh, r.out_wh)
        if tr is None:
            continue
        if isinstance(tr, AffineTransform):
            Hi = np.linalg.inv(np.asarray(tr.H, np.float64))
            q = np.c_[p, np.ones(len(p))] @ Hi.T
            p = q[:, :2] / q[:, 2:3]
        else:
            mx, my, pad = tr.make_map((r.in_wh[1], r.in_wh[0]))
            p = np.stack([_bilinear(mx, p), _bilinear(my, p)], 1) - pad
    return p


# ═════════════════════════════ scoring ═════════════════════════════════════

def similarity_residuals(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, float]:
    """Best similarity (Umeyama, no reflection) taking `src` onto `dst`;
    returns the residual vectors dst − sim(src), in dst units, and its scale."""
    ms, md = src.mean(0), dst.mean(0)
    A, B = src - ms, dst - md
    U, S, Vt = np.linalg.svd(B.T @ A)
    d = np.sign(np.linalg.det(U @ Vt)) or 1.0
    Dm = np.diag([1.0, d])
    R = U @ Dm @ Vt
    s = float((S * np.diag(Dm)).sum() / (A ** 2).sum())
    return B - s * A @ R.T, s


def _err_stats(res: np.ndarray) -> dict:
    return {"rms_x": float(np.sqrt(np.mean(res[:, 0] ** 2))),
            "rms_y": float(np.sqrt(np.mean(res[:, 1] ** 2))),
            "max_x": float(np.abs(res[:, 0]).max()),
            "max_y": float(np.abs(res[:, 1]).max()),
            "rms": float(np.sqrt(np.mean((res ** 2).sum(1)))),
            "max": float(np.sqrt((res ** 2).sum(1)).max())}


def score_geometry(rend: Rendered, recs: list[StepRecord], out_hw: tuple[int, int],
                   step_px: int = 6) -> dict:
    """Ground-truth score of one output: every `step_px`-th output pixel is
    traced to the crop, looked up in the truth maps, and the text-block
    points are similarity-aligned to their true (u, v) in mm."""
    h, w = out_hw
    gx, gy = np.meshgrid(np.arange(0, w, step_px, dtype=np.float64),
                         np.arange(0, h, step_px, dtype=np.float64))
    out = np.stack([gx.ravel(), gy.ravel()], 1)
    src = trace_back(recs, out)
    ok = np.isfinite(src).all(1)
    u = np.full(len(out), np.nan)
    v = np.full(len(out), np.nan)
    u[ok] = _bilinear(rend.truth_u, src[ok])
    v[ok] = _bilinear(rend.truth_v, src[ok])
    bu0, bv0, bu1, bv1 = rend.text_box_mm
    inside = np.isfinite(u) & np.isfinite(v) & (u >= bu0) & (u <= bu1) & (v >= bv0) & (v <= bv1)
    if inside.sum() < 50:
        return {"error": "text block not found in the output"}
    res, scale = similarity_residuals(out[inside], np.stack([u[inside], v[inside]], 1))
    gut = (u[inside] >= rend.gutter_u[0]) & (u[inside] <= rend.gutter_u[1])
    r: dict[str, Any] = {"all": _err_stats(res)}
    if gut.sum() >= 20:
        r["gutter"] = _err_stats(res[gut])
    # Share of the text block that reached the output frame at all: a step
    # that crops the page would otherwise score well on what is left.
    area_mm2 = (bu1 - bu0) * (bv1 - bv0)
    r["coverage"] = float(min(1.0, inside.sum() * (step_px * scale) ** 2 / area_mm2))
    return r


def run_synthetic(scenes: list[Scene], steps: list[dict], *, save_dir: Path | None = None,
                  log=print) -> dict:
    out: dict[str, Any] = {}
    for sc in scenes:
        rend = render(sc)
        buf, recs = run_steps(rend.image, rend.dpi, sc.page_side, steps, pp=rend.pp)
        by = {r.processor: r for r in recs}
        res = score_geometry(rend, recs, buf.buffer.shape[:2])
        if "PageRectifier" in by:
            dew = by["PageRectifier"].meta
            mode = dew.get("rectify_mode")
            trap_mode = "joint" if mode == "joint" else \
                f"pair:{dew.get('rectify_fallback')}:{dew.get('mode_used') or 'fallback'}"
        else:
            dew = by["PageDewarper"].meta
            trap_mode = by["TrapezoidalCorrection"].meta.get("mode_used") or "fallback"
        res.update(trap_mode=trap_mode,
                   dewarp_ok=bool(dew.get("success")),
                   ms={r.processor: round(r.ms, 1) for r in recs if r.processor in GEOMETRY})
        res.update(glyph_scores(buf.buffer, buf.dpi or rend.dpi))
        out[sc.name] = res
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_dir / f"{sc.name}_in.jpg"), rend.image)
            cv2.imwrite(str(save_dir / f"{sc.name}_out.jpg"), buf.buffer)
        a = res.get("all", {})
        log(f"  {sc.name:<18} rms {a.get('rms', float('nan')):6.3f} mm  "
            f"max {a.get('max', float('nan')):6.3f}  trap={res['trap_mode']}")
    return out


# ═════════════════════════════ real pages ══════════════════════════════════

def text_lines(img: np.ndarray):
    """Text-line components of an output page: (labels, stats, kept ids),
    with the same morphology as `ab_pipeline.baseline_curvature` so the two
    metrics look at the same lines."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, g.shape[1] // 40), 1))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel), 8)
    keep = [i for i in range(1, n)
            if stats[i, 2] >= g.shape[1] * 0.3 and stats[i, 3] <= g.shape[0] * 0.05]
    return labels, stats, keep


def glyph_scores(img: np.ndarray, dpi: float) -> dict:
    """`gx` (mm) and `gv` (%) of an output page — see the module docstring."""
    from aglaia.processors import glyph_ruler
    f = glyph_ruler.measure(img, dpi)
    return {"gx": f.x_error_mm() if f else None, "gv": f.v_change_pct() if f else None}


def baseline_curvature(labels: np.ndarray, stats: np.ndarray, keep: list[int]) -> float:
    """`ab_pipeline.baseline_curvature` on precomputed lines — the same value
    (a test holds them equal), vectorised: the legacy per-column loop costs
    ~0.8 s a page, which a 500-page `--real` run cannot afford."""
    devs = []
    for i in keep:
        x, y, w, h, _a = stats[i]
        ys, xs = np.nonzero(labels[y:y + h, x:x + w] == i)
        if xs.size < 50:
            continue
        low = np.full(w, -1, np.int64)
        np.maximum.at(low, xs, ys)
        cols = np.nonzero(low >= 0)[0].astype(float)
        base = low[low >= 0].astype(float)
        fit = np.polyval(np.polyfit(cols, base, 1), cols)
        devs.append(float(np.mean(np.abs(base - fit))))
    return float(np.mean(devs)) if devs else float("nan")


def margin_verticality(stats: np.ndarray, keep: list[int]) -> float | None:
    """|tilt| of the left / right text margins from vertical, degrees — the
    worse of the two. A margin is fitted only through line ends within 1.5
    line heights of the median end (indents, paragraph ends and centred lines
    drop out), and only when ≥ 4 lines carry it. None on a page with no
    justified margin (a centred title page has nothing to be vertical)."""
    if len(keep) < 4:
        return None
    s = stats[keep].astype(np.float64)
    yc = s[:, 1] + s[:, 3] / 2
    tol = 1.5 * float(np.median(s[:, 3]))
    tilts = []
    for xe in (s[:, 0], s[:, 0] + s[:, 2]):
        sel = np.abs(xe - np.median(xe)) <= tol
        if sel.sum() < 4 or np.ptp(yc[sel]) < 10 * tol:
            continue
        a = np.polyfit(yc[sel], xe[sel], 1)[0]
        tilts.append(abs(math.degrees(math.atan(a))))
    return max(tilts) if tilts else None


def _dewarp_coarse_map(params: dict, in_wh: tuple[int, int]):
    from aglaia.processors.PageDewarper import PageDewarper
    return PageDewarper._replay_sample_map((in_wh[1], in_wh[0]), params, coarse=True)


def _scale_ratio(g: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    vals = g[mask] if mask is not None else g.ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size < 20:
        return None
    lo, hi = np.percentile(vals, [2, 98])
    return float(hi / max(lo, 1e-6))


def jacobian_ratios(params: dict, in_wh: tuple[int, int],
                    line_mask: np.ndarray | None) -> dict:
    """Local x-scale non-uniformity of a dewarp's backward map: p98/p2 of
    |∂(src)/∂x_out|. `jx_page` over the central 90 % of the output (the
    review's P4, which #249's D2/D3 thresholds were measured on); `jx` over
    the output cells covered by text lines (`line_mask`, output-sized) —
    the margin extrapolation and the empty gutter no longer inflate it."""
    im_x, im_y, _pad, sx, sy = _dewarp_coarse_map(params, in_wh)
    gx = np.hypot(np.diff(im_x, axis=1), np.diff(im_y, axis=1))
    h, w = gx.shape
    out = {"jx_page": _scale_ratio(gx[int(.05 * h):int(.95 * h) + 1,
                                      int(.05 * w):int(.95 * w) + 1])}
    if line_mask is not None:
        # coarse cell (i, j) spans output x ∈ [j·sx, (j+1)·sx): sample the
        # mask at the cell centre.
        ys = np.clip(((np.arange(h) + 0.0) * sy).astype(int), 0, line_mask.shape[0] - 1)
        xs = np.clip(((np.arange(w) + 0.5) * sx).astype(int), 0, line_mask.shape[1] - 1)
        out["jx"] = _scale_ratio(gx, line_mask[np.ix_(ys, xs)] > 0)
    return out


def quad_shape(q) -> dict:
    """Side-edge tilt (`shear`: mean, `conv`: difference, degrees) and
    opposite-side length ratios of a column quad TL TR BR BL."""
    q = np.asarray(q, float)
    top, bot = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])
    lef, rig = np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])
    tl = math.degrees(math.atan2(q[3, 0] - q[0, 0], q[3, 1] - q[0, 1]))
    tr = math.degrees(math.atan2(q[2, 0] - q[1, 0], q[2, 1] - q[1, 1]))
    return {"tb": top / bot, "lr": lef / rig, "shear": (tl + tr) / 2, "conv": tl - tr}


def review_flags(trap: dict, dew: dict, jx_page: float | None) -> list[str]:
    """The #249 signals, from stored meta (thresholds of the review, §9)."""
    f = []
    if dew.get("rectify_mode") == "joint":
        # The joint step (#257): no keystone quad to judge, and the fit
        # stamps its own evidence — a weak page never reaches it.
        ok, weak, q = False, bool(dew.get("dewarp_weak")), None
    else:
        ok = bool(trap.get("trapezoid_success"))
        q = trap.get("column_quad")
        weak = (not ok) or (trap.get("n_baselines") or 0) < 10
    if ok and trap.get("column_edge_source") != "manual":
        shp = quad_shape(q) if q else None
        if (trap.get("n_full_width") or 0) < 3 or shp is None or abs(shp["shear"]) > 2.5 \
                or abs(shp["conv"]) > 4.0 or not (0.85 <= shp["tb"] <= 1.18
                                                  and 0.85 <= shp["lr"] <= 1.18):
            f.append("T1")
    rp = dew.get("replay_params") if dew.get("replay_kind") == "dewarp" else None
    if dew.get("replay_kind") == "rectify":
        rp = (dew.get("replay_params") or {}).get("dewarp")
    pr = (rp or {}).get("params") or []
    if pr:
        g = ((rp.get("spine") or {}).get("gamma")) or 0.0
        if weak and (abs(pr[6]) >= 0.45 or abs(pr[7]) >= 0.45 or abs(g) >= 0.099):
            f.append("D1")
    if jx_page is not None:
        if weak and jx_page > 1.4:
            f.append("D2")
        if jx_page > 2.5:
            f.append("D3")
    return f


def _connect_ro(path: Path) -> sqlite3.Connection:
    """READ-ONLY: a user's project is real data, never written by the harness."""
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _decode(conn, image_id, flags=cv2.IMREAD_GRAYSCALE):
    blob, dpi = conn.execute("select blob, dpi from images where id=?", (image_id,)).fetchone()
    return cv2.imdecode(np.frombuffer(blob, np.uint8), flags), float(dpi)


def _dims(conn, image_id) -> tuple[int, int]:
    w, h = conn.execute("select width, height from images where id=?", (image_id,)).fetchone()
    return int(w), int(h)


def project_pages(conn):
    """Every live branch with a trap and a dewarp node: one dict per page,
    holding those nodes and the trap's input node (pages_deskew)."""
    rows = conn.execute("""select b.scan_id, s.idx, b.branch_path, b.terminal_node_id
        from branches b join scans s on s.id = b.scan_id
        where s.deleted_at is null and b.trashed_at is null
        order by s.idx, b.branch_path""").fetchall()
    for scan_id, idx, bp, term in rows:
        chain: list[dict] = []
        nid = term
        while nid is not None:
            r = conn.execute("select id, parent_id, processor_name, image_id, elapsed_ms, "
                             "meta_json from nodes where id=?", (nid,)).fetchone()
            if r is None:
                break
            chain.append(dict(id=r[0], proc=r[2], image_id=r[3], ms=r[4],
                              meta=json.loads(r[5] or "{}")))
            nid = r[1]
        chain.reverse()
        procs = [c["proc"] for c in chain]
        if "PageRectifier" in procs:
            # The joint step (#257) is trap and dewarp at once: both roles
            # are its node, its input is the trap's and the dewarp's.
            ri = procs.index("PageRectifier")
            yield dict(scan_id=scan_id, idx=idx, branch=bp, trap_in=chain[ri - 1],
                       trap=chain[ri], dewarp=chain[ri], dewarp_in=chain[ri - 1])
            continue
        if "TrapezoidalCorrection" not in procs or "PageDewarper" not in procs:
            continue
        ti = procs.index("TrapezoidalCorrection")
        yield dict(scan_id=scan_id, idx=idx, branch=bp, trap_in=chain[ti - 1],
                   trap=chain[ti], dewarp=chain[procs.index("PageDewarper")],
                   dewarp_in=chain[ti])


def score_page(conn, pg: dict) -> dict:
    """Stored-output metrics of one page (see the module docstring)."""
    dew, trap = pg["dewarp"], pg["trap"]
    img, dpi = _decode(conn, dew["image_id"])
    labels, stats, keep = text_lines(img)
    curv = baseline_curvature(labels, stats, keep)
    jx: dict = {}
    rp, kind = dew["meta"].get("replay_params"), dew["meta"].get("replay_kind")
    in_wh = _dims(conn, pg["dewarp_in"]["image_id"]) if rp else None
    if kind == "rectify" and rp and rp.get("dewarp"):
        # the joint step's fallback pair: its dewarp ran on the trap output
        rp, kind, in_wh = rp["dewarp"], "dewarp", tuple(rp["mid_wh"])
    if kind == "dewarp" and rp:
        mask = np.isin(labels, keep).astype(np.uint8) if keep else None
        try:
            jx = jacobian_ratios(rp, in_wh, mask)
        except Exception as e:          # a retired sheet model raises on replay
            jx = {"error": repr(e)}
    return {"page": f"{pg['idx']}{pg['branch']}", "curv": curv,
            "vert": margin_verticality(stats, keep), "jx": jx.get("jx"),
            "jx_page": jx.get("jx_page"), **glyph_scores(img, dpi),
            "flags": review_flags(trap["meta"], dew["meta"], jx.get("jx_page")),
            # the joint step's time is all "dewarp" (one node, both roles)
            "trap_ms": None if trap is dew else trap["ms"], "dewarp_ms": dew["ms"],
            "dewarp_ok": bool(dew["meta"].get("success"))}


def manual_quad_error(conn, pg: dict, quad: list, steps: list[dict]) -> dict | None:
    """The user's manual quad as ground truth for the automatic keystone:
    re-run TrapezoidalCorrection (shipped options, no override) on the stored
    trap input, then map a grid inside the user's quad through both
    homographies and score the automatic one against the user's after the
    best similarity, in mm. A fallback counts as the identity."""
    from aglaia.ImageBuffer import ImageBuffer, ImageType
    H_user = pg["trap"]["meta"].get("H")
    if not H_user:
        return None
    img, dpi = _decode(conn, pg["trap_in"]["image_id"])
    buf = ImageBuffer(img, ImageType.BW, dpi=dpi)
    buf.meta = {k: v for k, v in pg["trap_in"]["meta"].items()
                if k not in ("replay_kind", "replay_params", "manual", "manual_overrides")}
    step = next(s for s in steps if s.get("processor") == "TrapezoidalCorrection")
    out = build_processor(step).run(buf)
    H_auto = out.meta.get("H") if out.meta.get("trapezoid_success") else None
    q = np.asarray(quad, np.float64).reshape(4, 2)
    a, b = np.meshgrid(np.linspace(0, 1, 15), np.linspace(0, 1, 21))
    a, b = a.ravel()[:, None], b.ravel()[:, None]
    grid = ((1 - b) * ((1 - a) * q[0] + a * q[1]) + b * ((1 - a) * q[3] + a * q[2]))

    def warp(H):
        if H is None:
            return grid
        p = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), np.asarray(H, np.float64))
        return p.reshape(-1, 2)
    res, _ = similarity_residuals(warp(H_auto), warp(H_user))
    st = _err_stats(res * 25.4 / dpi)
    return {"page": f"{pg['idx']}{pg['branch']}", "auto_mode": out.meta.get("mode_used"),
            "rms_mm": st["rms"], "max_mm": st["max"]}


# ── A/B of two pipelines on raw captures (#322) ───────────────────────────

#: Up to here a step prepares the page; past it, only the margin is set.
_AB_LAST = ("PageRectifier", "PageDewarper")


def sample_captures(path: Path, n: int, seed: int = 0) -> list[tuple]:
    """(project, scan idx, image id) of `n` random live captures."""
    conn = _connect_ro(path)
    try:
        rows = conn.execute(
            """select s.idx, n.image_id from nodes n join scans s on s.id = n.scan_id
               where n.parent_id is null and n.image_id is not null
                 and s.deleted_at is null group by s.idx order by s.idx""").fetchall()
    finally:
        conn.close()
    random.Random(f"{path.name}:{seed}").shuffle(rows)
    return [(str(path), int(i), img) for i, img in rows[:n]]


def _ab_page(img: np.ndarray, dpi: float, last: dict, ms: float) -> dict:
    labels, stats, keep = text_lines(img)
    r = {"curv": baseline_curvature(labels, stats, keep),
         "vert": margin_verticality(stats, keep), **glyph_scores(img, dpi),
         "ms": ms, "ok": bool(last.get("success")),
         "review": list(last.get("review_reasons") or []),
         "mode": last.get("rectify_mode"), "fallback": last.get("rectify_fallback"),
         "focal": last.get("rectify_focal")}
    return r


def ab_capture(job: tuple) -> list[dict]:
    """Re-run one stored raw capture, in memory, through the geometry of each
    pipeline of `arms` ({label: steps}). The steps the arms share run once, so
    every arm gets the same detected pages. Never writes to the project."""
    (path, idx, image_id), arms = job
    from aglaia.ImageBuffer import ImageBuffer, ImageType
    conn = _connect_ro(Path(path))
    try:
        img, dpi = _decode(conn, image_id, cv2.IMREAD_COLOR)
    finally:
        conn.close()
    cut = {k: st[:max(i for i, x in enumerate(st) if x["processor"] in _AB_LAST) + 1]
           for k, st in arms.items()}
    lists = list(cut.values())
    shared = 0
    while all(len(st) > shared + 1 for st in lists) and all(
            st[shared] == lists[0][shared] for st in lists):
        shared += 1

    def run(bufs, steps):
        for st in steps:
            proc, out = build_processor(st), []
            for b in bufs:
                for k in ("replay_kind", "replay_params"):
                    b.meta.pop(k, None)
                got = proc.run(b)
                out += got if isinstance(got, list) else [] if got is None else [got]
            bufs = out
        return bufs

    rows = []
    for k, page in enumerate(run([ImageBuffer(img, ImageType.COLOR, dpi=dpi)],
                                 lists[0][:shared])):
        if page.meta.get("blank_page"):
            continue
        row: dict[str, Any] = {"project": Path(path).name, "page": f"{idx}.{k}",
                               "raw_dpi": dpi, "in_wh": list(page.buffer.shape[1::-1]),
                               "in_dpi": page.dpi, "arms": {}}
        for label, st in cut.items():
            b = ImageBuffer(page.buffer.copy(), page.type, dpi=page.dpi)
            b.meta = json.loads(json.dumps(page.meta))
            t0 = time.perf_counter()
            out = run([b], st[shared:])[0]
            row["arms"][label] = _ab_page(out.buffer, out.dpi, out.meta,
                                          (time.perf_counter() - t0) * 1000)
        rows.append(row)
    return rows


def _ab_job(job):
    import contextlib
    import io
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return ab_capture(job)
    except Exception as e:              # one bad capture must not stop the run
        return [{"project": Path(job[0][0]).name, "page": str(job[0][1]),
                 "error": repr(e)}]


def run_ab(projects: list[Path], arms: dict[str, list[dict]], n: int,
           jobs: int, seed: int = 0) -> dict:
    import multiprocessing as mp
    work = [(c, arms) for p in projects for c in sample_captures(p, n, seed)]
    # One thread per worker process; spawned children read these at import.
    one = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                         "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"), "1")
    before = {k: os.environ.get(k) for k in one}
    os.environ.update(one)
    try:
        with mp.get_context("spawn").Pool(jobs) as pool:
            rows = [r for rs in pool.imap_unordered(_ab_job, work) for r in rs]
    finally:
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    rows.sort(key=lambda r: (r["project"], r["page"]))
    return {"captures": len(work), "labels": list(arms),
            "pages": [r for r in rows if "arms" in r],
            "errors": [r for r in rows if "error" in r]}


def print_ab(ab: dict) -> None:
    a, b = ab["labels"]
    pages = ab["pages"]
    print(f"\nA/B on raw captures, in memory: A = {a}, B = {b}")
    print(f"  captures {ab['captures']}  pages {len(pages)}  errors {len(ab['errors'])}")
    for e in ab["errors"][:5]:
        print(f"    {e['project']} {e['page']}: {e['error'][:120]}")
    if not pages:
        return
    for lab in (a, b):
        modes: dict[str, int] = {}
        for p in pages:
            m = p["arms"][lab]
            k = m["fallback"] or m["mode"] or ("ok" if m["ok"] else "failed")
            modes[k] = modes.get(k, 0) + 1
        print(f"  {lab}: " + ", ".join(
            f"{k} {v}" for k, v in sorted(modes.items(), key=lambda t: -t[1])))
    print(f"  {'':<22}{'A median':>9}{'B':>9}{'A p90':>9}{'B':>9}{'B better':>10}{'worse':>7}")
    for key, name, tie in (("gx", "glyph x error mm", 0.02), ("gv", "glyph |size| v %", 0.5),
                           ("vert", "margin tilt deg", 0.1), ("curv", "baseline dev px", 0.1),
                           ("ms", "time ms", 0.0)):
        v = np.abs(np.array([[_nan(p["arms"][x][key]) for x in (a, b)] for p in pages]))
        v = v[np.isfinite(v).all(1)]
        if not len(v):
            continue
        d = v[:, 1] - v[:, 0]
        m, q = np.median(v, 0), np.percentile(v, 90, axis=0)
        print(f"  {name:<22}{m[0]:9.3f}{m[1]:9.3f}{q[0]:9.3f}{q[1]:9.3f}"
              f"{(d < -tie).mean():10.0%}{(d > tie).mean():7.0%}   n={len(v)}")


def score_project(path: Path, steps: list[dict], *, log=print) -> dict:
    conn = _connect_ro(path)
    try:
        pages = list(project_pages(conn))
        mo = {(s, bp): json.loads(p) for s, bp, p in conn.execute(
            "select scan_id, branch_path, payload_json from manual_overrides")}
        scored, manual = [], []
        for i, pg in enumerate(pages):
            scored.append(score_page(conn, pg))
            q = (mo.get((pg["scan_id"], pg["branch"])) or {}).get("quad")
            if q:
                m = manual_quad_error(conn, pg, q, steps)
                if m:
                    manual.append(m)
            if log and (i + 1) % 100 == 0:
                log(f"    {path.name}: {i + 1}/{len(pages)}")
        stamps = stamps_digest(_project_stamps(conn, pages))
    finally:
        conn.close()
    return {"pages": scored, "manual_quads": manual, "stamps": stamps}


# ═════════════════════════════ replay stamps ═══════════════════════════════

def _project_stamps(conn, pages) -> list[dict]:
    out = []
    for pg in pages:
        if pg["trap"] is pg["dewarp"]:          # the joint step: one stamp
            nodes = (("dewarp", "dewarp_in"),)
        else:
            nodes = (("trap", "trap_in"), ("dewarp", "dewarp_in"))
        for key, src in nodes:
            m = pg[key]["meta"]
            if m.get("replay_kind") and m.get("replay_params"):
                out.append({"processor": pg[key]["proc"],
                            "in_wh": list(_dims(conn, pg[src]["image_id"])),
                            "params": m["replay_params"]})
    return out


def stamps_digest(stamps: list[dict]) -> dict:
    """sha256 over the replay geometry rebuilt from stored stamps: the
    homography for a trap stamp, the dewarp's coarse backward map (the full
    map is resized from it) for a dewarp stamp. Any change in how an OLD
    stamp replays moves the digest."""
    from aglaia.processors.registry import processor_classes
    classes = processor_classes()
    h = hashlib.sha256()
    for st in stamps:
        cls = classes[st["processor"]]
        tr = cls.replay_transform(st["params"], tuple(st["in_wh"]))
        if getattr(tr, "H", None) is not None:
            h.update(np.ascontiguousarray(tr.H, np.float64).tobytes())
        else:
            mx, my, pad, sx, sy = tr.make_coarse_map((st["in_wh"][1], st["in_wh"][0]))
            for a in (mx, my, np.array([pad, sx, sy], np.float64)):
                h.update(np.ascontiguousarray(a).tobytes())
    return {"n": len(stamps), "sha256": h.hexdigest()[:16]}


# ═════════════════════════════ fixture corpus ══════════════════════════════

def layout_model_available() -> bool:
    """The fixture run starts at the raw spread, so PageDetector needs a
    layout model (`aglaia setup`); CI has none."""
    if sys.platform == "darwin":
        return True                     # apple_vision
    for mod in ("dbnet", "east"):
        try:
            __import__(f"aglaia.processors.layout_backends.{mod}",
                       fromlist=["_resolve_model_path"])._resolve_model_path()
            return True
        except (FileNotFoundError, ImportError):
            continue
    return False


def run_fixture(pipeline: str, overrides: dict, work: Path, *, log=print) -> dict:
    import ab_pipeline
    if not layout_model_available():
        return {"skipped": "no layout model installed (aglaia setup)"}
    base = Path(pipeline) if Path(pipeline).suffix else \
        REPO / "aglaia" / "config" / "pipelines" / f"{pipeline}.yaml"
    work.mkdir(parents=True, exist_ok=True)
    vyaml = work / "harness.yaml"
    ab_pipeline._write_variant_yaml(base, overrides, vyaml)
    agl = work / "harness.agl"
    if agl.exists():
        agl.unlink()
    wall = ab_pipeline.run_variant("harness", vyaml, ab_pipeline.DEFAULT_IMAGES, work)
    if not agl.exists():
        return {"skipped": f"the CLI produced no project (see {work / 'harness.log'})"}
    lost = ab_pipeline.score(agl)["lost"]
    r = score_project(agl, pipeline_steps(pipeline, overrides), log=None)
    r.update(lost=lost, wall_s=round(wall, 1))
    log(f"  fixture: {len(r['pages'])} pages in {wall:.0f} s")
    return r


# ═════════════════════════════ report ══════════════════════════════════════

def _nan(v):
    return float("nan") if v is None else float(v)


def _p50(xs) -> float:
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else float("nan")


def summarize_pages(pages: list[dict]) -> dict:
    c = np.array([_nan(p["curv"]) for p in pages])
    v = np.array([_nan(p["vert"]) for p in pages])
    j = np.array([_nan(p["jx"]) for p in pages])
    gx = np.array([_nan(p.get("gx")) for p in pages])
    gv = np.abs([_nan(p.get("gv")) for p in pages])
    flagged = [p["page"] for p in pages if p["flags"]]
    return {"pages": len(pages), "ok": sum(p["dewarp_ok"] for p in pages),
            "curv_mean": float(np.nanmean(c)) if len(c) else None,
            "curv_worst": float(np.nanmax(c)) if len(c) else None,
            "vert_median": float(np.nanmedian(v)) if np.isfinite(v).any() else None,
            "vert_worst": float(np.nanmax(v)) if np.isfinite(v).any() else None,
            "jx_median": float(np.nanmedian(j)) if np.isfinite(j).any() else None,
            "jx_worst": float(np.nanmax(j)) if np.isfinite(j).any() else None,
            "gx_median": float(np.nanmedian(gx)) if np.isfinite(gx).any() else None,
            "gx_worst": float(np.nanmax(gx)) if np.isfinite(gx).any() else None,
            "gv_median": float(np.nanmedian(gv)) if np.isfinite(gv).any() else None,
            "gv_worst": float(np.nanmax(gv)) if np.isfinite(gv).any() else None,
            "flagged": len(flagged),
            "trap_p50_ms": _p50([p["trap_ms"] for p in pages]),
            "dewarp_p50_ms": _p50([p["dewarp_ms"] for p in pages])}


def summarize_synthetic(syn: dict) -> dict:
    ok = [r for r in syn.values() if "all" in r]
    if not ok:
        return {}
    g = [r["gutter"]["rms"] for r in ok if "gutter" in r]
    return {"scenes": len(syn), "scored": len(ok),
            "rms_mean": float(np.mean([r["all"]["rms"] for r in ok])),
            "max_worst": float(np.max([r["all"]["max"] for r in ok])),
            "gutter_rms_mean": float(np.mean(g)) if g else None,
            "trap_p50_ms": _p50([r["ms"].get("TrapezoidalCorrection") for r in ok]),
            "dewarp_p50_ms": _p50([r["ms"].get("PageDewarper") for r in ok]),
            # trap + dewarp, or the joint step: the per-page geometry time
            "geometry_p50_ms": _p50([sum(r["ms"].get(k) or 0.0 for k in GEOMETRY)
                                     for r in ok])}


def _f(v, fmt="7.3f"):
    if isinstance(v, (int, float)) and v == v:
        return format(v, fmt)
    return " " * (int(fmt.split(".")[0]) - 1) + "-"


def print_report(rep: dict) -> None:
    syn = rep.get("synthetic")
    if syn:
        print("\nSYNTHETIC — error after best similarity, mm (text block; gutter = its third at the binding)")
        print(f"{'scene':<18}{'rms':>7}{'max':>7}{'rms_x':>7}{'rms_y':>7}"
              f"{'g.rms_x':>8}{'g.max':>7}{'cover':>7}{'gx':>7}{'gv%':>7}  trap / dewarp")
        for name, r in syn.items():
            if "all" not in r:
                print(f"{name:<18}  {r.get('error')}")
                continue
            a, g = r["all"], r.get("gutter", {})
            print(f"{name:<18}{_f(a['rms'])}{_f(a['max'])}{_f(a['rms_x'])}{_f(a['rms_y'])}"
                  f"{_f(g.get('rms_x'), '8.3f')}{_f(g.get('max'))}{_f(r['coverage'], '7.2f')}"
                  f"{_f(r.get('gx'))}{_f(r.get('gv'), '7.2f')}  {r['trap_mode']} / {'ok' if r['dewarp_ok'] else 'FAILED'}")
        s = rep["summary"]["synthetic"]
        print(f"{'MEAN / WORST':<18}{_f(s['rms_mean'])}{_f(s['max_worst'])}"
              f"    gutter rms mean {_f(s['gutter_rms_mean'], '5.3f')}")
        print(f"perf p50: trap {s['trap_p50_ms']:.0f} ms + dewarp {s['dewarp_p50_ms']:.0f} ms"
              f" — geometry {s['geometry_p50_ms']:.0f} ms (in-process)")
    for label, block in (("FIXTURE CORPUS", rep.get("fixture")), *(
            (f"REAL {k}", v) for k, v in (rep.get("real") or {}).items())):
        if not block:
            continue
        print(f"\n{label}")
        if "skipped" in block:
            print(f"  skipped: {block['skipped']}")
            continue
        s = summarize_pages(block["pages"])
        print(f"  pages {s['pages']}  dewarp ok {s['ok']}  lost {block.get('lost') or '-'}")
        print(f"  baseline dev px   mean {_f(s['curv_mean'])}  worst {_f(s['curv_worst'])}"
              "   (legacy ab_pipeline metric)")
        print(f"  margin tilt deg   median {_f(s['vert_median'])}  worst {_f(s['vert_worst'])}")
        print(f"  jx in support     median {_f(s['jx_median'])}  worst {_f(s['jx_worst'])}")
        print(f"  glyph x error mm  median {_f(s['gx_median'])}  worst {_f(s['gx_worst'])}")
        print(f"  glyph |size| v %  median {_f(s['gv_median'])}  worst {_f(s['gv_worst'])}")
        print(f"  review flags      {s['flagged']} page(s)")
        print(f"  perf p50          trap {s['trap_p50_ms']:.0f} ms + dewarp {s['dewarp_p50_ms']:.0f} ms")
        flagged = [p for p in block["pages"] if p["flags"]]
        for p in flagged[:40]:
            print(f"    {p['page']:<8}{','.join(p['flags'])}")
        if len(flagged) > 40:
            print(f"    … {len(flagged) - 40} more (see --json)")
        if block.get("manual_quads"):
            print("  manual quads (user = truth): auto keystone error after similarity, mm")
            for m in block["manual_quads"]:
                print(f"    {m['page']:<8}{m['auto_mode'] or '-':<22} "
                      f"rms {m['rms_mm']:6.2f}  max {m['max_mm']:6.2f}")
        print(f"  stamps            {block['stamps']['n']}  digest {block['stamps']['sha256']}")
    if rep.get("stamps"):
        st = rep["stamps"]
        print(f"\nREPLAY STAMPS (committed fixture): {st['n']} stamps, digest {st['sha256']}")


def compare(old: dict, new: dict) -> None:
    """Old → new on the numbers a geometric change is judged by."""
    print("\nCOMPARE (old → new)")
    so, sn = old.get("synthetic") or {}, new.get("synthetic") or {}
    for name in sn:
        if "all" in sn[name] and "all" in so.get(name, {}):
            a, b = so[name], sn[name]
            ga, gb = a.get("gutter", {}).get("rms"), b.get("gutter", {}).get("rms")
            print(f"  {name:<18} rms {a['all']['rms']:.3f} → {b['all']['rms']:.3f}   "
                  f"max {a['all']['max']:.3f} → {b['all']['max']:.3f}   "
                  f"gutter {_f(ga, '5.3f')} → {_f(gb, '5.3f')}   "
                  f"gx {_f(a.get('gx'), '5.3f')} → {_f(b.get('gx'), '5.3f')}")
    for key in ("fixture",):
        if (old.get(key) or {}).get("pages") and (new.get(key) or {}).get("pages"):
            a, b = summarize_pages(old[key]["pages"]), summarize_pages(new[key]["pages"])
            for k in ("curv_mean", "curv_worst", "vert_worst", "jx_worst", "gx_median",
                      "gx_worst", "gv_median", "flagged",
                      "trap_p50_ms", "dewarp_p50_ms"):
                print(f"  {key}.{k:<14} {_f(a[k], '8.3f')} → {_f(b[k], '8.3f')}")
    for path in ("stamps",):
        a, b = old.get(path), new.get(path)
        if a and b:
            same = a["sha256"] == b["sha256"]
            print("  replay stamps      " + ("IDENTICAL" if same else
                                             "CHANGED — old stamps no longer replay the same"))
    for k, b in (new.get("real") or {}).items():
        a = (old.get("real") or {}).get(k)
        if a and "stamps" in a and "stamps" in b:
            same = a["stamps"]["sha256"] == b["stamps"]["sha256"]
            print(f"  {k}: stamps {'IDENTICAL' if same else 'CHANGED'}")


def _coerce(raw: str):
    import ab_pipeline
    return ab_pipeline._coerce(raw)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pipeline", default="book_curved_x2",
                    help="pipeline name under aglaia/config/pipelines/, or a .yaml path")
    ap.add_argument("--set", action="append", default=[], metavar="Processor.option=value",
                    help="override a pipeline option (repeatable)")
    ap.add_argument("--only", action="append", choices=("synthetic", "fixture", "stamps"),
                    help="run only these parts of the default command (repeatable)")
    ap.add_argument("-k", dest="scenes", default=None,
                    help="only synthetic scenes whose name contains this")
    ap.add_argument("--real", nargs="+", type=Path, default=[], metavar="PROJECT.agl",
                    help="opt-in: score these projects too (opened read-only)")
    ap.add_argument("--ab", metavar="PIPELINE",
                    help="with --real: re-run raw captures in memory through --pipeline "
                         "(A) and this one (B), and compare page by page")
    ap.add_argument("--ab-set", action="append", default=[], metavar="Processor.option=value",
                    help="override an option of the --ab pipeline only (repeatable)")
    ap.add_argument("--sample", type=int, default=10, help="--ab: captures per project")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="--ab: worker processes")
    ap.add_argument("--json", type=Path, help="write the full report here")
    ap.add_argument("--compare", type=Path, help="a report saved with --json to diff against")
    ap.add_argument("--save-images", type=Path, help="write synthetic inputs/outputs here")
    ap.add_argument("--work", type=Path, help="work dir for the fixture run (default: temp)")
    args = ap.parse_args(argv)

    def options(pairs):
        kv = (pair.partition("=") for pair in pairs)
        return {k.strip(): _coerce(v) for k, _, v in kv}

    overrides = options(args.set)
    if args.ab:
        if not args.real:
            ap.error("--ab needs --real PROJECT.agl …")
        label = args.ab if args.ab != args.pipeline else f"{args.ab} (B)"
        ab = run_ab([p.expanduser() for p in args.real],
                    {args.pipeline: pipeline_steps(args.pipeline, overrides),
                     label: pipeline_steps(args.ab, options(args.ab_set))},
                    args.sample, args.jobs)
        print_ab(ab)
        if args.json:
            args.json.write_text(json.dumps(ab, indent=1, default=float))
            print(f"\nreport: {args.json}")
        return 1 if ab["errors"] else 0
    parts = set(args.only or ("synthetic", "fixture", "stamps"))
    if args.real and not args.only:
        parts = set()                   # --real alone: just the projects
    steps = pipeline_steps(args.pipeline, overrides)
    rep: dict[str, Any] = {"pipeline": args.pipeline, "overrides": overrides,
                           "arch": f"{sys.platform}-{platform.machine()}", "summary": {}}

    if "synthetic" in parts:
        scenes = [s for s in default_scenes() if not args.scenes or args.scenes in s.name]
        print(f"synthetic: {len(scenes)} scene(s)")
        rep["synthetic"] = run_synthetic(scenes, steps, save_dir=args.save_images)
        rep["summary"]["synthetic"] = summarize_synthetic(rep["synthetic"])
    if "fixture" in parts:
        work = args.work or Path(tempfile.mkdtemp(prefix="aglaia-geom-"))
        print(f"fixture corpus (real CLI, work dir {work}) …")
        rep["fixture"] = run_fixture(args.pipeline, overrides, work)
        if rep["fixture"].get("pages"):
            rep["summary"]["fixture"] = summarize_pages(rep["fixture"]["pages"])
    if "stamps" in parts:
        rep["stamps"] = stamps_digest(json.loads(STAMPS_FIXTURE.read_text()))
    if args.real:
        rep["real"] = {}
        for p in args.real:
            print(f"real project {p.name} (read-only) …")
            rep["real"][p.name] = score_project(p.expanduser(), steps)
            rep["summary"][p.name] = summarize_pages(rep["real"][p.name]["pages"])

    print(f"\n[{rep['arch']}] pipeline {args.pipeline}"
          + (f"  overrides {overrides}" if overrides else ""))
    print_report(rep)
    if args.compare:
        compare(json.loads(args.compare.read_text()), rep)
    if args.json:
        args.json.write_text(json.dumps(rep, indent=1, default=float))
        print(f"\nreport: {args.json}")
    fx = rep.get("fixture") or {}
    if fx.get("lost"):
        print("\n!! pages were DETECTED but never dewarped — the run dropped work.",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
