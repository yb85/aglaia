"""Generate landing-page + doc illustration assets.

LOCAL BUILD TOOL — never run in CI. The committed assets under
``site/public/landing`` and ``docs/figures`` are the source of truth for the
site build; this script only regenerates them on demand.

Every illustration is derived from the three bundled example projects
(``test_data/test_{athanase,augustin,balthasar}/*.agl``). Those are committed
SLIM (raw + final pages only), so to rebuild the algorithm overlays — layout
boxes, sheet grid, binarized page — this script COPIES each project to a temp
dir, reprocesses it through the current default pipeline to restore every
intermediate step image (full coverage), renders from that copy, then deletes
it. Two doc figures show the keystone and dewarp processors on their own: they
come from ``book_curved_x2``. About a minute in all. Needs a page-detection
model (`aglaia setup`).

Run it again when the default pipeline's output changes, and look at every
image before committing.

    PYTHONPATH=. uv run python site/scripts/gen-landing-assets.py
"""
import base64
import io
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

from aglaia.assets import DEFAULT_PIPELINE

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "site" / "public" / "landing"
OUT.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
ATH = ROOT / "test_data" / "test_athanase" / "test-athanase.agl"
AUG = ROOT / "test_data" / "test_augustin" / "test-augustin-confessions-vii.agl"
BAL = ROOT / "test_data" / "test_balthasar" / "test-balthasar.agl"


# ── image helpers ────────────────────────────────────────────────────
def _img(blob: bytes) -> Image.Image:
    return Image.open(io.BytesIO(blob)).convert("RGB")


def fitw(im: Image.Image, w: int) -> Image.Image:
    return im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)


def fith(im: Image.Image, h: int) -> Image.Image:
    return im.resize((round(im.width * h / im.height), h), Image.LANCZOS)


def hstack(left: Image.Image, right: Image.Image, gut: int = 18) -> Image.Image:
    h = max(left.height, right.height)
    out = Image.new("RGB", (left.width + gut + right.width, h), "white")
    out.paste(left, (0, 0))
    out.paste(right, (left.width + gut, 0))
    return out


def crop_frac(im: Image.Image, left: float, top: float,
              right: float, bottom: float) -> Image.Image:
    w, h = im.size
    return im.crop((round(left * w), round(top * h),
                    round(right * w), round(bottom * h)))


def debanner(im: Image.Image) -> Image.Image:
    """Crop the dark debug header strip the inspector overlays carry: the
    consecutive near-black rows at the very top (capped at 8 % of height so a
    dark book edge can't eat the page)."""
    g = np.asarray(im.convert("L"))
    cut = 0
    for y in range(int(g.shape[0] * 0.08)):
        if g[y].mean() < 80:
            cut = y + 1
        else:
            break
    return im.crop((0, cut, im.width, im.height)) if cut else im


def save(im: Image.Image, name: str, q: int = 80) -> None:
    """Write a landing asset as WebP. PNG names → lossless; else lossy q≈80."""
    stem = name.rsplit(".", 1)[0]
    lossless = name.endswith(".png")
    p = OUT / f"{stem}.webp"
    im.save(p, format="WEBP", method=6,
            lossless=lossless, quality=(100 if lossless else q))
    print(p.name, im.size, f"{p.stat().st_size // 1024} KB")


def docfig(im: Image.Image, name: str) -> None:
    p = FIG / name
    im.save(p, quality=86, optimize=True)
    print(p, im.size)


def book_center(raw: Image.Image) -> int:
    """x of the book's spine ≈ midpoint of the bright paper span (hands /
    table are darker)."""
    g = np.asarray(raw.convert("L"), dtype=np.float32)
    col = np.convolve(g.mean(axis=0), np.ones(31) / 31, mode="same")
    bright = np.where(col > 0.62 * col.max())[0]
    return int((bright[0] + bright[-1]) // 2) if len(bright) >= 10 else g.shape[1] // 2


# ── reprocess a committed slim project to a throwaway full copy ───────
@contextmanager
def full_project(src_agl: Path, pipeline: str = DEFAULT_PIPELINE):
    """Copy ``src_agl`` to a temp dir, reprocess it through ``pipeline``
    (restoring every intermediate step image the slim copy dropped), yield an
    open read-only-ish connection, then delete the temp copy. Local-only:
    the reprocess runs the full pipeline including dewarp."""
    from aglaia.storage.db import open_db
    tmpdir = Path(tempfile.mkdtemp(prefix="aglaia-landing-"))
    tmp = tmpdir / src_agl.name
    shutil.copy2(src_agl, tmp)
    try:
        subprocess.run(
            [sys.executable, "-m", "aglaia", "run", str(tmp),
             "--force-proc", "-p", pipeline],
            cwd=str(ROOT), check=True, capture_output=True, text=True)
        conn = open_db(tmp)
        try:
            yield conn
        finally:
            conn.close()
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def scan_ids(conn) -> list[int]:
    return [r[0] for r in conn.execute(
        "SELECT id FROM scans WHERE deleted_at IS NULL ORDER BY idx")]


def scan_by_stem(conn, stem: str) -> int:
    """Pick the scan whose source_ref filename contains ``stem``. Landing
    scans are referenced by the source page they came from (e.g. athanase_150),
    NOT by position — so trimming/re-indexing the example set can't silently
    repoint a slide. Falls back to the first scan if no match."""
    for sid, ref in conn.execute(
            "SELECT id, source_ref FROM scans WHERE deleted_at IS NULL ORDER BY idx"):
        if ref and stem in Path(ref).name:
            return sid
    return scan_ids(conn)[0]


def other_scan(conn, primary: int) -> int:
    """A scan distinct from ``primary`` for slideshow variety; returns
    ``primary`` itself if it is the only surviving scan."""
    for sid in scan_ids(conn):
        if sid != primary:
            return sid
    return primary


def raw_img(conn, sid: int) -> Image.Image:
    r = conn.execute(
        "SELECT i.blob FROM nodes n JOIN images i ON i.id = n.image_id "
        "WHERE n.id = (SELECT root_node_id FROM scans WHERE id = ?)",
        (sid,)).fetchone()
    return _img(r[0])


def _leaf(conn, sid: int, branch: str) -> int:
    return conn.execute(
        "SELECT chosen_node_id FROM branches WHERE scan_id = ? AND branch_path = ?",
        (sid, branch)).fetchone()[0]


def final_img(conn, sid: int, branch: str) -> Image.Image:
    r = conn.execute(
        "SELECT i.blob FROM nodes n JOIN images i ON i.id = n.image_id WHERE n.id = ?",
        (_leaf(conn, sid, branch),)).fetchone()
    return _img(r[0])


def overlays(conn, sid: int, branch: str):
    from aglaia.storage.debug_renderers import render_chain_overlays
    return render_chain_overlays(conn, _leaf(conn, sid, branch))  # {label,url}/step


def ov_im(ov, step: str) -> Image.Image:
    """The overlay of the step called ``step``: its last pane, the result
    (labels are "<step> | <pane>")."""
    o = [o for o in ov if o["label"].split(" | ")[0] == step][-1]
    return debanner(_img(base64.b64decode(o["url"].split(",", 1)[1])))


def step_img(conn, sid: int, branch: str, step: str) -> Image.Image:
    stem = conn.execute(
        "SELECT filestem FROM nodes WHERE scan_id = ? AND branch_label = ? LIMIT 1",
        (sid, branch)).fetchone()[0]
    r = conn.execute(
        "SELECT i.blob FROM nodes n JOIN images i ON i.id = n.image_id "
        "WHERE n.filestem = ? AND n.step_name = ?", (stem, step)).fetchone()
    return _img(r[0])


# The .ba card on the landing page is locked to this aspect ratio (13/10) and
# uses object-fit:cover, so any before/after whose ratio differs gets cropped
# (e.g. augustin's taller spread lost its page tops/bottoms). Emit both images
# AT this ratio — pad the rectified pages (never crop), crop the raw spread —
# so the card shows everything without enlarging.
TARGET_ASP = 13 / 10


def _pad_to_aspect(im: Image.Image, asp: float = TARGET_ASP,
                   bg=(255, 255, 255)) -> Image.Image:
    """Pad (never crop) `im` with `bg` until its aspect ratio is `asp`."""
    w, h = im.size
    cur = w / h
    if abs(cur - asp) < 1e-3:
        return im
    if cur < asp:                          # too tall → widen
        nw, nh, ox, oy = round(h * asp), h, None, 0
    else:                                  # too wide → heighten
        nw, nh, ox, oy = w, round(w / asp), 0, None
    out = Image.new("RGB", (nw, nh), bg)
    out.paste(im, ((nw - w) // 2 if ox is None else ox,
                   (nh - h) // 2 if oy is None else oy))
    return out


def before_after(conn, sid: int, w: int = 760, nudge: int = 0):
    """Before (raw spread) ↔ after (rectified A|B), both at TARGET_ASP and the
    same dims so the fixed-ratio card never clips a page."""
    A, B = final_img(conn, sid, "A"), final_img(conn, sid, "B")
    # Same cell width on both sides, so the gutter — where the card's divider
    # starts — is at the centre whatever the two page widths.
    cell = max(A.width, B.width)
    left = Image.new("RGB", (cell, A.height), "white")
    left.paste(A, (cell - A.width, 0))
    right = Image.new("RGB", (cell, B.height), "white")
    right.paste(B, (0, 0))
    after = _pad_to_aspect(hstack(left, right, gut=cell // 12))
    raw = raw_img(conn, sid)
    rw, rh = raw.size
    bw = min(rw, round(rh * TARGET_ASP))
    x0 = max(0, min(round(book_center(raw) - bw / 2) + nudge, rw - bw))
    before = raw.crop((x0, 0, x0 + bw, rh))
    a2 = fitw(after, w)
    b2 = fitw(before, w).resize(a2.size, Image.LANCZOS)
    return b2, a2


# ── athanase: before/after + stage slideshow + doc figs ──────────────
with full_project(ATH) as conn:
    s1 = scan_by_stem(conn, "athanase_150")         # the landing-page scan

    # The hero slider (scan 1 has the spine bulge + hand): the same card as
    # the others, twice the pixels (it is shown larger).
    b, a = before_after(conn, s1, w=1520)
    save(b, "hero-before.jpg", q=72)
    save(a, "hero-after.jpg", q=72)
    # The heavy-curl card shows the other spread, so no picture appears twice.
    b, a = before_after(conn, other_scan(conn, s1))
    save(b, "curl-before.jpg")
    save(a, "curl-after.jpg")

    # Band slide: a couple of clean rectified pages.
    save(fith(final_img(conn, s1, "A"), 820), "band-slide-3.jpg", q=68)
    save(fith(final_img(conn, other_scan(conn, s1), "A"), 820), "band-slide-1.jpg", q=68)

    # 5-stage "start → finish" strip — the GUI inspector's own overlays.
    ov = overlays(conn, s1, "A")
    H = 760
    save(fith(crop_frac(ov_im(ov, "pages_2ppf"), 0.15, 0.03, 0.80, 1.0), H),
         "stage-1-detect.jpg")
    save(fith(step_img(conn, s1, "A", "05_pages_bw"), H), "stage-2-binarize.jpg")
    save(fith(ov_im(ov, "pages_deskew"), H), "stage-3-straighten.jpg")
    save(fith(ov_im(ov, "pages_rectify"), H), "stage-4-flatten.jpg")
    save(fith(final_img(conn, s1, "A"), H), "stage-5-final.jpg")

    # Doc figures — the same overlays, wider.
    docfig(fitw(ov_im(ov, "pages_2ppf"), 1100), "layout_example.jpg")
    # Binarize doc fig: normalized input ↔ clean B&W output.
    bin_in = fith(step_img(conn, s1, "A", "04_dpi_normalize_output"), 820)
    bin_out = fith(step_img(conn, s1, "A", "05_pages_bw"), 820)
    docfig(hstack(bin_in, bin_out, 14), "binarize_example.jpg")

# The two-step method, for the docs of its two processors.
with full_project(ATH, "book_curved_x2") as conn:
    ov = overlays(conn, scan_by_stem(conn, "athanase_150"), "A")
    docfig(fitw(ov_im(ov, "pages_trap"), 900), "trap_example.jpg")
    docfig(fitw(ov_im(ov, "pages_dewarp"), 900), "dewarp_example.jpg")


# ── augustin + balthasar: before/after + band slides ─────────────────
with full_project(AUG) as conn:
    s = scan_by_stem(conn, "augustin_287")
    b, a = before_after(conn, s)
    save(b, "before.jpg")
    save(a, "after.jpg")
    save(fith(final_img(conn, s, "A"), 820), "band-slide-2.jpg", q=68)
    save(fith(final_img(conn, other_scan(conn, s), "A"), 820), "band-slide-4.jpg", q=68)

with full_project(BAL) as conn:
    s = scan_by_stem(conn, "balthasar-theologique-iii_100")
    b, a = before_after(conn, other_scan(conn, s))
    save(b, "lit-before.jpg")
    save(a, "lit-after.jpg")
    save(fith(final_img(conn, s, "A"), 820), "band-slide-5.jpg", q=68)


# ── continuity-camera usage diagram (line-art, assets/brand) ─────────
save(fitw(Image.open(ROOT / "aglaia" / "assets" / "brand" / "aglaia_usage.png").convert("RGB"), 760),
     "usage.jpg", q=86)

# NOTE: replay-distorted.webp / replay-restored.webp (the smart-replay
# showcase) are committed STATIC assets — their source was a one-off debug
# dump that has been retired, so this script no longer regenerates them.

print("ALL ASSETS OK")
