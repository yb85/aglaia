# Camera calibration

Capture mode benefits from a calibrated camera matrix to:

1. Undistort frames before saving (removes barrel/pincushion).
2. Provide an accurate `focal_length` to `PageDewarper`.
3. Establish a known **DPI** (pixels per real-world inch) so the rest of the pipeline (DPIfixer, page margin, dewarp page margin) operates in real units.

## Target

`assets/calibration/calibration-chessboard_{A4,Letter}_7x10sq_25mm.pdf`. We
**generate** these ourselves — `scripts/gen_calibration_board.py` (needs the
`dev` extra for `reportlab`) — so the grid geometry is fixed and hard-coded:

| Parameter | Value | Config key |
|---|---|---|
| Board | 7 × 10 squares | (geometry of the generated PDF) |
| Inner corners | 6 columns × 9 rows | `calibration.board_cols_inner` / `board_rows_inner` |
| Square size | 25 mm | `calibration.square_size_mm` |
| Sample count | 10 | `calibration.calnum` |

Regenerate with `uv run --extra dev python scripts/gen_calibration_board.py`.
The defaults are hard-coded in `Calibrator` + `MainWindow.__init__` (read from
`args.config.get("calibration", {})`); the bundled `config/default.yml` has no
`calibration:` block, so they apply as-is. **If you change the board, update the
script, the `Calibrator` defaults, and these keys together.**

> **Print at 100%.** Set the printer dialog to "Actual Size" / "Custom Scale:
> 100%" — never "Fit to Page", which alters the 25 mm squares (and thus every
> measurement derived from them).

### Preparing the physical board

1. **Rigidity is non-negotiable.** A millimetre of warp distorts the matrix.
   Mount the sheet on a flat, rigid backing (clipboard, foam core, MDF, glass).
2. **Adhesive:** spray adhesive or a glue stick — *not* tape (it bubbles and
   tensions unevenly).
3. **Beware glare.** Glossy laser toner reflects lights → corners aren't found.
   Diffuse the lighting or angle lamps so the surface reads matte.

### Capturing good samples

1. **15–25 frames** of decent quality.
2. **Tilt it:** pitch the board forward / back / left / right up to ~45°.
3. **Map the edges:** distortion is worst at the sensor extremities — push the
   board into the corners/edges of the field of view in several frames.
4. **Hold still:** motion blur / out-of-focus corners wreck sub-pixel accuracy.
5. A good run has an RMS reprojection error well under 1.0 (ideally 0.1–0.2).

## Workflow (Full Calibration)

In the GUI, click **Full Calibration 🏁** with the chessboard visible to the camera.

1. The button text updates per sample. Move the board between captures (rotate/tilt) to cover the FOV.
2. For sample `N - 1` (penultimate), the button text says **"Last one: put the board flat, at book distance"** — the **last sample's measured DPI** is the one persisted. Make sure the board is at the same height/distance you'll be scanning books at.
3. After `calnum` samples, `cv2.calibrateCamera` runs and `cv2.getOptimalNewCameraMatrix` produces the undistortion matrix.
4. Result is written to `<APP_DATA>/camera_params.json`:

```json
{
  "camera_matrix":   [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
  "dist_coeffs":     [[k1, k2, p1, p2, k3]],
  "dpi":             237.4,
  "resolution":      [1080, 1920],
  "new_camera_matrix": [[...]]
}
```

5. Restart capture to pick up the new calibration.

## Workflow (DPI-only)

Click **Calibrate DPI 📏** with the chessboard visible at book distance for a single sample. Updates **only** the DPI field in `<APP_DATA>/camera_params.json`, keeping existing matrix/dist coeffs.

Useful when you've moved the camera vertically (changing scale) but not the lens.

## How DPI is computed

Per sample, after corner refinement (`cv2.cornerSubPix`):

```python
avg_px_per_square = (mean(horizontal_dists) + mean(vertical_dists)) / 2
dpi = (avg_px_per_square / square_size_mm) * 25.4
```

`finalize_calibration` uses **only the last sample's DPI** (the last sample is captured at scanning distance).

## DPI from an ID-1 card

**Calibrate DPI** → *Card* (`aglaia/gui/CalibrationDialogs.py`,
`aglaia/workers/CreditCardDPI.py`) measures the scale from any ISO/IEC 7810
ID-1 card (85.60 × 53.98 mm: bank, ID, loyalty cards). The live preview runs
`detect_card` every 400 ms; a capture runs `refine_and_measure` on the
frozen frame, and the user confirms the value.

**Measured in the capture geometry.** Once `camera_params.json` exists,
every capture is undistorted with `getOptimalNewCameraMatrix(alpha=1)`,
which also rescales the image (f_new ≈ 0.93·f for k1 = −0.1). The dialog
therefore undistorts every frame it shows and measures with the same
`CaptureUndistorter` (`aglaia/workers/Calibrator.py`) as `capture()`: on
the raw frame the DPI came out 3–20 % too high. The ruler method measures
on the same undistorted frame.

Detection (`detect_card_dpi`):

1. Several binary masks of the frame, downscaled to 1280 px wide: Otsu
   bright, Otsu dark, Canny, adaptive threshold, and Otsu on **chroma**
   (Lab |a−128| + |b−128|). The chroma mask makes a coloured card stand out
   on a neutral page or desk, where the page's black text merges with the
   card in every grey-level mask. Known limit: a white card on white paper
   (only its shadow and thin edge show) — use a coloured or dark card, or
   lay it on the desk at page height.
2. Contours are listed with `RETR_LIST`, nested ones included: a card lying
   on a page sits inside the page's outline, which `RETR_EXTERNAL` alone
   would return. The 40 largest per mask in the area range (0.3–18 % of
   the frame, see step 6) are examined. Each becomes the quad
   that **encloses** its convex hull (`cv2.approxPolyN`, OpenCV ≥ 4.11; an
   `approxPolyDP` sweep on older OpenCV). Its corners are the sharp corners
   of the card's rounded ones. It must explain the hull (quad/hull area
   0.97–1.06, solidity ≥ 0.75).
3. Card shape: aspect within ±12 % of 1.586, opposite sides within 1.25×.
4. **Ranked by shape, not size**: score = (1 − aspect error / 0.12) ×
   quad/hull fit. A paperback page (aspect 1.62) or an A4 sheet in view is
   bigger than the card, and used to win when the area weighed in.
5. On macOS, Apple Vision's rectangles (aspect window 0.631 ± 0.08) are
   pooled with the contours and go through the same filter and ranking,
   with Vision's confidence in place of the hull fit. They no longer return
   early: on a card lying on an A4 sheet, Vision returns the sheet.
6. **Card size**: every candidate, Vision's included, must cover 0.3–18 %
   of the frame (`MAX_AREA_FRAC`). The card lies in the capture plane, and
   the frame must show at least a book page. On real captures of open books
   it covers 3–6 %, and 13.3 % at 1920×1080 and 196 dpi; a whole page covers
   20–54 %. Above ~228 dpi at 1080p the card is too large: raise the camera. Vision returns such a page as a card-shaped rectangle,
   and its curl can pass for rounded corners: the evidence below does not
   stop it, the size does.
7. **Card evidence**, in ranking order (12 distinct candidates at most): the
   first candidate that shows it wins. It is read from the image around the
   quad, with no contour, so Vision's rectangles get the same check
   (`_card_evidence`). The quad's crop (≤ 320 px on its short side) has its 4
   sides re-fitted and intersected into sharp corners; r = the ID-1 corner
   radius (3.18 mm) at that scale.
   - **Rounded corners** (≥ 0.5): at each corner, the edge response normal to
     the ID-1 arc against the one along the two side lines over the last
     0.35 r before the corner, A / (A + S), mean of the 4 corners. A card
     puts its edge on the arc; a page's sharp corner puts it on the side
     lines, and the arc lies on plain paper.
   - **Continuous outline** (≥ 0.5): per side, the fraction of 64
     cross-sections (corner arcs left out) with a strong edge within ±2 px,
     oriented along the side; the weakest side counts. A block of text lined
     up like a card has an "edge" broken between lines and words.

   On synthetic frames, cards give roundness 0.50–0.95 and continuity
   0.59–1.00 (text abutting a card edge eats into it); paperback pages
   roundness 0.20–0.29; card-shaped text blocks continuity 0.00–0.31. The
   former check, on the contour, measured the gap between each
   enclosing-quad corner and the contour: it could not run on Vision's
   rectangles (whole book pages passed as cards at a plausible ~300 dpi on
   macOS), nor on OpenCV < 4.11, and it did not stop text blocks.

The detected DPI is the quad's long side × 25.4 / 85.6.

Measurement (`refine_and_measure`, on capture and on a manual trace only —
it costs ~30 ms, too much for the live tick): each edge is re-fitted from 48
cross-sections of ±18 px, skipping 18 % at each end (the rounded corners).
The gradient is taken once, on the colour channel with the strongest edge.
Each cross-section keeps its 3 strongest maxima; a RANSAC line (nearly
parallel to the seed edge, ≤ 3.6°) picks the maxima that line up, and among
the well-supported lines the one nearest the seed wins — on a text page a
text line is as straight as the card edge, but farther away. The 4 lines
are intersected into sharp corners; DPI = mean long side × 25.4 / 85.6.

**Confidence.** `detect_card` / `measure_quad` return a `CardResult` with
`dpi_long`, `dpi_short` (short side × 25.4 / 53.98) and their
`disagreement`. The long side stays THE estimate — on a text page the short
edges are the weak ones — and the short side is the check: a tilt, a finger
on an edge or a wrong outline makes them disagree. In the dialog:

- live: a frame whose sides disagree by more than 3.5 % (`MAX_DISAGREEMENT`)
  is not a DPI sample and does not count towards auto-capture; nor is one
  whose opposite sides differ by more than 5 % (`MAX_PERSP_RATIO = 1.05`;
  the old 1.25 never fired — a 20° tilt measured 1.03–1.17);
- captured frame: above 3.5 % the value cannot be confirmed; the dialog asks
  to lay the card flat and recapture. After a manual trace it can still be
  confirmed, with the warning.

The gate was 2 %. Real two-tone cards whose refined DPI is right within
0.5 % measure 2.2–3.2 % apart (their short edges are the weak ones), so 2 %
rejected them all; it held only while it was what stopped most false cards.
At 3.5 % a tilt of 15° about the short axis (long side ~3 % low) sits at the
gate; 20° (−5.5 %) is caught.

`CardResult.source` says where the quad came from: `"vision"`,
`"classical"`, or `"manual"` (corners placed by the user).

On the synthetic set (two seeds, 192 card frames each), at 3.5 %, 132 and
123 frames are accepted with a mean DPI error of 0.46–0.48 % (max 4.7 %),
and no negative or wrong quad passes. On 252 real cardless captures of open
books, no card is reported, classical path alone or with whole-page quads
fed in as Vision rectangles (before the size bound: 4 and 64 frames passed
the gate, all pages covering 20–34 % of the frame; 80 frames reported a
card before the card evidence). The card evidence costs a few correct
detections (161 → 155 and 156 → 148 of 192, mostly a finger on the card or
a light card on the page) and raises the live tick from ~20–40 ms to
~50–65 ms. The size bound costs only the synthetic "large card" frames
(23 → 0 accepted): 220–320 dpi on a 1080p frame, i.e. a frame 86–125 mm
tall, which cannot show a book page.

Lay the card **on the page**, not beside the book: the card measures the
plane it lies on (3 cm of book at 40 cm is ~7 %). Don't hold it.

## Focal length from two cards (#391)

The page rectifier needs the focal length, above all on strongly curled pages.
For a fixed camera, `f_px = D · dpi / 25.4`: with the DPI known, the distance `D`
from the lens to the page gives it (the card lying on the page, not the raised one). The capture panel shows that distance under
the DPI.

**Measure it.** In the DPI window, once the card on the table gave a DPI, click
**Calibrate focal length (2 cards)**. The DPI is registered at once. A picture then
shows what to do (tick **Do not show again** to skip it): stand one card on its
long side, in the same place as the first one (on the page, not on the table beside
the book), and hold the other one flat on top of it, like a T. The live view comes
back, finds the raised card and captures when it holds steady. Check that the green
lines follow its edges, then click **Use this focal length**, or **Recapture**.
Fingers may hide a part of the card, as long as a part of each side stays visible.

**Type it.** Click the distance in the capture panel.

| Where the distance comes from | Shown as | Prior of the rectifier |
|---|---|---|
| measured or typed in this session | `Distance: 412 mm` | tight (`focal_prior_sd_calibrated`) |
| an earlier session (`camera_distance_mm` in `aglaia-config.db`) | `… (uncalibrated)` | loose (`focal_prior_sd`) |
| never set | `Distance: 300 mm (uncalibrated)` | the step's own `camera_distance_mm` |

A measured distance wins over the chessboard's focal length. An earlier session's
does not.

- **Zoom** multiplies the focal length and the DPI by the same factor, so the
  distance does not depend on it.
- **When the camera is moved**, measure the DPI again. After a two-card
  measurement, the distance follows: the focal length of the camera is the same.
  A typed distance stays as it is. Another camera or format forgets the focal
  length, so measure again.
- **Each capture keeps its distance** (`camera_distance_mm` and
  `camera_distance_measured` in the metadata of the raw image), so processing it
  again gives the same result. Imported files have none. "Fix input DPI" corrects
  the distance together with the DPI.

**Method** (`aglaia/workers/CardDistance.py`). The raised card looks larger by
`r = D / (D - h)`, `h` = 53.98 mm. That ratio alone is wrong by 10 to 20 % when the
camera is tilted by a few degrees, so a pinhole camera is fitted on the visible
sides of both cards. On rendered photographs (camera at 400 mm, 170 dpi, tilted by
about 4°), with fingers on the raised card: median error 0.4 %, at most 3.3 % when
each side was at least 40 % visible. Not checked on real photographs yet.

`scripts/card_distance.py` does the same on photographs, and writes the wireframe:

```bash
uv run python scripts/card_distance.py table.jpg raised.jpg --height 53.98
```

## At capture time

If `<APP_DATA>/camera_params.json` exists, `MainWindow.capture()`
undistorts the frame with `CaptureUndistorter` (`aglaia/workers/Calibrator.py`,
shared with the DPI dialog):

1. `cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))`.
2. The same remap as `cv2.undistort(frame, mtx, dist, None, newcameramtx)`.
3. Writes the raw frame as `.jpg`.
4. Stamps DPI EXIF via PIL `.save(dpi=(dpi, dpi))`.
5. Builds `ImageBuffer(rgb_frame, dpi=self.effective_dpi(), ...)`: the DPI
   shown in the capture panel, which follows the camera zoom, with or without a
   camera calibration (#392).

A DPI measured or typed in the session overrides `--input-dpi`.

Known limit: the camera matrix does not record the zoom it was measured at.
Calibrate at the zoom you scan with (#392).

## Camera matrix into PageDewarper

`PageDewarper.inject_step_options` pulls calibration from `args.options["calibration"]` into each `PageDewarper` step's options — but **only when the matrix is real** (`Initializer._is_real_calibration`); an identity / placeholder matrix is rejected (it underflows `focal_length` to ~0.001):

```python
K   = args.options.get("calibration", {}).get("camera_matrix")
res = args.options.get("calibration", {}).get("camera_matrix_resolution")
if _is_real_calibration(K):
    step_opts["camera_matrix"] = K
    step_opts["camera_matrix_resolution"] = res
else:
    step_opts["camera_matrix"] = None
    step_opts["camera_matrix_resolution"] = None
```

It also injects `camera_dpi`, the numeric `args.options["general"]["input_dpi"]` of the capture session (the DPI of the frame the matrix describes; `None` for `auto` / `force:N`).

### How the intrinsics reach the dewarp (#255)

The dewarp's `focal_length` is in **pix2norm units of the padded analysis crop** — the image the spans are measured on, scaled by `2 / max(h, w)`. A calibrated focal `f_px` of the capture frame becomes, in those units,

```python
f = 2 * f_px * (analysis_dpi / camera_dpi) / max(h, w)   # PageDewarper.crop_focal
```

The crop's position in the frame does not enter (a focal is a scale); its size and every resampling since the frame do, and they collapse to the DPI ratio because each resampling updates the DPI meta. The calibration resolution is assumed to be the capture resolution. For a one-page crop of a typical capture this is ≈ 3–4. The principal point is not converted: after TrapezoidalCorrection's homography it is no longer the camera's, so the LM fits it (`principal_point: true`).

**Default: the calibration is NOT used** (`focal_from_calibration: false`), and every page gets `focal_length: 1.3` (`DewarpOption.focal_length`, overridable per step in the pipeline YAML). The dewarp runs after the keystone correction, whose homography leaves a general projective camera that a pinhole of the true focal does not describe; in that frame the true focal measured worse than 1.3 (geometry harness, synthetic mean 0.496 → 0.58 mm at f = 3.7; wider glyph-width spread on the review's good pages). `focal_from_calibration: true` (LM backend only) switches to the converted focal per page — the right model once the fit runs in the camera frame (#257).

Before #255 a real calibration was always applied, converted with the **frame** size (`2 * f_px / max(frame_w, frame_h)`, ≈ 1.4–1.7), and a normalised `K` was built that nothing read. Replay is unaffected either way: every dewarp stamp carries the `focal_length` it was fitted with, and replay uses that value.

## Manual edit

`<APP_DATA>/camera_params.json` is a plain JSON file. Safe to edit by hand if you have measurements from another source. Required keys: `camera_matrix`, `dist_coeffs`, `dpi`, `resolution`. Optional: `new_camera_matrix`.

Delete the file to force the GUI to ignore calibration on next start.

## Troubleshooting

- **"Chessboard corners not found"** — bad lighting, too much glare, or board partially out of frame. Move closer / tilt to avoid reflections.
- **DPI looks wrong by a constant factor** — wrong `square_size_mm` in config, or the PDF was printed with scaling. Measure printed squares with a ruler and update the config.
- **Undistorted frames look worse than raw** — likely too few samples or too little FOV coverage. Recapture with more variety in board position/orientation.
