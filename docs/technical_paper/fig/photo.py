"""Figures of the photographed example (test_data/test_athanase).

    uv run python docs/technical_paper/fig/photo.py

Runs the default pipeline in memory on the raw photograph and carries the
estimated sheet of each page back onto it. Needs a page-detection model
(`aglaia setup`). Writes photo_terms.jpg, photo_fit.jpg and photo_result.jpg.
"""
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import geometry_harness as gh
from aglaia.ImageBuffer import ImageBuffer, ImageType
from aglaia.processors.lm_solver import _rodrigues
from aglaia.processors.sheet_models import arclength_x, cylindrical_z

plt.rcParams.update({"font.family": "serif", "font.size": 9, "mathtext.fontset": "cm",
                     "axes.linewidth": 0.6})
BLUE, RED, GOLD, GREEN = "#0b4f8a", "#c92a2a", "#e08a00", "#2b7a4b"
DPI = 110.0
RAW = cv2.cvtColor(cv2.imread(str(ROOT / "test_data/test_athanase/athanase_150.jpg")),
                   cv2.COLOR_BGR2RGB)
HR, WR = RAW.shape[:2]


class Page:
    """One rectified page and its geometry in the raw photograph."""

    def __init__(self, buf, recs, crop, scale, box):
        self.recs, self.crop, self.scale = recs, crop, scale
        self.rp = rp = buf.meta["replay_params"]
        self.side = buf.meta["page_side"]
        self.mode = buf.meta["rectify_mode"]
        self.h, self.w = buf.buffer.shape[:2]
        self.box = box
        self.p = np.array(rp["params"])
        self.arcx, self.arcs = arclength_x(self.p, rp["page_dims"][0],
                                           x_support=rp["x_support"], soft_clip=rp["soft_clip"])

    def raw(self, pts):
        """Output pixels (N, 2) -> pixels of the photograph."""
        return gh.trace_back(self.recs, pts) + self.crop

    def at(self, x, y):
        """Page points -> pixels of the photograph."""
        s = np.interp(x, self.arcx, self.arcs) / self.arcs[-1]
        q = np.stack(np.broadcast_arrays(s * (self.w - 1),
                                         np.asarray(y) / self.rp["page_dims"][1] * (self.h - 1)), 1)
        return self.raw(np.clip(q, 0, [self.w - 1, self.h - 1]))

    def relief(self, x, y):
        """Depth of the sheet, in pixels of the photograph, towards the camera."""
        z = cylindrical_z(x, self.p[6], self.p[7], x_support=self.rp["x_support"],
                          soft_clip=self.rp["soft_clip"])
        q = _rodrigues(self.p[:3]) @ np.stack([x, np.full_like(x, y), z])
        depth = q[2] + self.p[5]
        k = self.rp["focal_length"] * max(self.rp["src_shape"]) / 2 * self.scale
        return -k * depth / depth.mean()

    def colour(self, step=2):
        """The photograph on the output grid, one pixel out of `step`."""
        yy, xx = np.mgrid[0:self.h:2 * step, 0:self.w:2 * step]
        g = self.raw(np.c_[xx.ravel(), yy.ravel()].astype(float)).reshape(*xx.shape, 2)
        g = cv2.resize(g.astype(np.float32), None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
        return cv2.remap(RAW, np.nan_to_num(g[..., 0], nan=-1), np.nan_to_num(g[..., 1], nan=-1),
                         cv2.INTER_CUBIC, borderValue=(255, 255, 255))


def pages():
    steps = {s["name"]: s for s in gh.pipeline_steps("book_curved_joint")}
    order = list(steps)
    cut = order.index("pages_2ppf")
    buf = ImageBuffer(RAW.copy(), ImageType.COLOR, dpi=DPI)
    for name in order[:cut]:
        buf = gh.build_processor(steps[name]).run(buf)
        assert buf.buffer.shape == RAW.shape and "replay_params" not in buf.meta
    out = []
    for child in gh.build_processor(steps["pages_2ppf"]).run(buf):
        recs, box = [], child.meta["parent_crop_xywh"]
        crop = np.array(box[:2], float)
        for name in order[cut + 1:order.index("pages_rectify") + 1]:
            proc = gh.build_processor(steps[name])
            for k in ("replay_kind", "replay_params"):
                child.meta.pop(k, None)
            in_wh = child.buffer.shape[1::-1]
            res = proc.run(child)
            if "replay_params" in res.meta:
                recs.append(gh.StepRecord(name, steps[name]["processor"], type(proc), in_wh,
                                          res.buffer.shape[1::-1], res.meta["replay_params"],
                                          dict(res.meta), 0.0))
            child = res
        out.append(Page(child, recs, crop, DPI / child.dpi, box))
    return out


PP = pages()
for q in PP:
    print(q.side, q.mode, "lines", q.recs[-1].meta["dewarp_n_spans"], "f", round(q.rp["focal_length"], 3), "f/f0",
          round(q.rp["focal_length"] / (2 * 300 * 300 / 25.4 / max(q.rp["src_shape"])), 3),
          "slopes", np.round(0.5 * np.tanh(2 * q.p[6:8]), 3), "dims", np.round(q.rp["page_dims"], 3),
          "zoom", q.rp["zoom"], "out", (q.w, q.h), "spine", q.rp["spine"])

L, R = sorted(PP, key=lambda q: q.crop[0])


def solve(fun, target, lo, hi):
    """The argument at which an increasing function reaches `target`."""
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fun(mid) < target else (lo, mid)
    return (lo + hi) / 2


def row(q, y_raw, x0=0.0, x1=1.0):
    """The page ordinate seen at `y_raw` in mid-page, as a curve."""
    X, Y = q.rp["page_dims"]
    y = solve(lambda v: q.at(np.array([X / 2]), v)[0, 1], y_raw, 0, Y)
    return q.at(np.linspace(x0 * X, x1 * X, 120), np.full(120, y))


def col(q, x_raw, y0=0.0, y1=1.0):
    """The page abscissa seen at `x_raw` at mid-height, as a curve."""
    X, Y = q.rp["page_dims"]
    x = solve(lambda v: q.at(np.array([v]), Y / 2)[0, 0], x_raw, 0, X)
    return q.at(np.full(120, x), np.linspace(y0 * Y, y1 * Y, 120))


def label(a, text, xy, at, color="black", ha="center"):
    a.annotate(text, xy=xy, xytext=at, ha=ha, va="center", fontsize=8, color=color,
               bbox={"fc": "white", "ec": "none", "pad": 1.2, "alpha": 0.85},
               annotation_clip=False,
               arrowprops={"arrowstyle": "-|>", "color": color, "lw": 0.9, "shrinkA": 1,
                           "shrinkB": 0, "mutation_scale": 8})


def photo(a):
    a.imshow(RAW)
    a.set_xlim(0, WR)
    a.set_ylim(HR, 0)
    a.axis("off")


def write(f, name):
    f.savefig(HERE / name, dpi=260, bbox_inches="tight", pad_inches=0.03,
              pil_kwargs={"quality": 88})
    plt.close(f)


# -- the photograph and the vocabulary ------------------------------------
f, a = plt.subplots(figsize=(6.6, 3.7))
photo(a)
for q, y in ((L, 160), (R, 697)):
    a.plot(*row(q, y, 0.06 if q is R else 0.08, 0.89 if q is R else 0.97).T, color=BLUE, lw=1.3)
for q, xs in ((L, (338, 858)), (R, (914, 1436))):
    for x in xs:
        a.plot(*col(q, x, 0.06, 0.93).T, color=GREEN, lw=1.1, ls=(0, (5, 2)))
a.plot([1455, 1470, 1470, 1455], [785, 785, 990, 990], color=RED, lw=1.2)
label(a, "binding (spine)", (897, 14), (897, -75))
label(a, "curl", (985, 96), (1180, -75))
label(a, "curl", (812, 96), (614, -75))
label(a, "edges of the\nunderlying pages", (1545, 330), (1770, 330))
label(a, "smaller type", (1474, 888), (1770, 888), RED)
label(a, "text line\n(baseline)", (1424, 693), (1770, 610), BLUE)
label(a, "justified margins", (853, 1010), (897, 1155), GREEN)
label(a, "justified margins", (923, 1022), (897, 1155), GREEN)
label(a, "outer edge of the page", (1490, 1040), (1490, 1155))
write(f, "photo_terms.jpg")

# -- the estimated sheet on the photograph, and its section ---------------
f, (a, b) = plt.subplots(2, 1, figsize=(6.6, 5.0), height_ratios=(1080, 330),
                         gridspec_kw={"hspace": 0.10})
photo(a)
for q in PP:
    X, Y = q.rp["page_dims"]
    for v in np.linspace(0, 1, 13):
        a.plot(*q.at(np.linspace(0, X, 120), np.full(120, v * Y)).T, color=BLUE, lw=0.7)
    for v in np.interp(np.linspace(0, q.arcs[-1], 10), q.arcs, q.arcx):
        a.plot(*q.at(np.full(120, v), np.linspace(0, Y, 120)).T, color=RED, lw=0.7)
label(a, "ruling\n($x$ constant)", R.at(np.array([R.rp["page_dims"][0]]), R.rp["page_dims"][1] * 0.45)[0],
      (1770, 330), RED)
label(a, "$y$ constant", R.at(np.array([R.rp["page_dims"][0] * 0.97]), R.rp["page_dims"][1] * 0.75)[0],
      (1770, 810), BLUE)
for q in PP:
    X, Y = q.rp["page_dims"]
    x = np.linspace(0, X, 300)
    z = q.relief(x, Y / 2)
    u = q.at(x, np.full(300, Y / 2))[:, 0]
    e = -1 if q is L else 0
    z = z - z[e]
    b.plot(u, z, color=GOLD, lw=2.2, solid_capstyle="round")
    m = np.interp(np.linspace(0, q.arcs[-1], 10), q.arcs, q.arcx)
    b.plot(np.interp(m, x, u), np.interp(m, x, z), "o", color=RED, ms=3, zorder=3)
    k = slice(-12, None) if q is L else slice(0, 12)
    sl = np.polyfit(u[k], z[k], 1)
    t = np.array([u[e], u[e] + (-130 if q is L else 130)])
    b.plot(t, sl[0] * (t - u[e]), color="black", lw=0.8, ls="--")
    print(q.side, "relief", round(float(z.max()), 1), "px, page width", round(float(np.ptp(u))),
          "slope at the binding", round(float(sl[0]), 2), "arc/abscissa", q.arcs[-1] / X)
b.set_xlim(0, WR)
b.set_ylim(-60, 270)
b.set_aspect("equal")
b.axis("off")
b.annotate("", xy=(180, 235), xytext=(180, 95), arrowprops={"arrowstyle": "-|>", "lw": 0.9})
b.text(195, 170, "towards\nthe camera", fontsize=8.5, va="center")
label(b, "binding", (897, -4), (897, -48))
label(b, "slope at the binding", (R.at(np.array([0.0]), 1)[0, 0] + 112, 142), (1130, 225))
label(b, "equal arc lengths $s$", (1330, 76), (1560, 170), RED)
write(f, "photo_fit.jpg")

# -- the pages before and after, in colour and binarized --------------------
def wolf(rgb, dpi):
    """Binarization by the step of the default pipeline (Wolf), at 300 dpi."""
    k = 300.0 / dpi
    if abs(k - 1) > 1e-3:
        rgb = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    step = next(s for s in gh.pipeline_steps("book_curved_joint") if s["processor"] == "Binarizer")
    out = gh.build_processor(step).run(ImageBuffer(rgb, ImageType.COLOR, dpi=300.0)).buffer
    return out if out.max() > 1 else out * 255


cells = []
for q in (L, R):
    x, y, w, h = q.box
    dpi = DPI / q.scale
    cells += [(RAW[y:y + h, x:x + w], DPI), (q.colour(1), dpi)]
sizes = [(im.shape[1] / d, im.shape[0] / d) for im, d in cells]
tall = max(h for _, h in sizes)
f, ax = plt.subplots(2, 4, figsize=(6.6, 5.9), width_ratios=[w for w, _ in sizes],
                     gridspec_kw={"wspace": 0.04, "hspace": 0.03})
for k, ((im, d), (w, h)) in enumerate(zip(cells, sizes)):
    for a, shown in ((ax[0, k], im), (ax[1, k], wolf(im, d))):
        # Averaged to the printed resolution: strokes of a binary image alias.
        n = 900 / max(shown.shape[:2])
        shown = cv2.resize(shown, None, fx=n, fy=n, interpolation=cv2.INTER_AREA)
        a.imshow(shown, cmap="gray", vmin=0, vmax=255, extent=(0, w, h, 0))
        a.set_xlim(0, w)
        a.set_ylim(tall, 0)
        a.set_xticks([])
        a.set_yticks([])
        a.set_frame_on(False)
    ax[0, k].set_title("input" if k % 2 == 0 else "rectified", fontsize=8, pad=3)
f.savefig(HERE / "photo_result.jpg", dpi=400, bbox_inches="tight", pad_inches=0.03,
          pil_kwargs={"quality": 88})
plt.close(f)
