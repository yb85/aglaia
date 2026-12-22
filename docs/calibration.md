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
`detect_card_dpi` every 400 ms; a capture runs `refine_and_measure` on the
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
   would return. The 40 largest per mask in the area range (0.3–60 % of
   the frame) are examined. Each becomes the quad
   that **encloses** its convex hull (`cv2.approxPolyN`, OpenCV ≥ 4.11; an
   `approxPolyDP` sweep on older OpenCV). Its corners are the sharp corners
   of the card's rounded ones. It must explain the hull (quad/hull area
   0.97–1.06, solidity ≥ 0.75).
3. Card shape: aspect within ±12 % of 1.586, opposite sides within 1.25×,
   and **rounded corners**: the mean distance from each enclosing-quad
   corner to the contour, over the short side, must be ≥ 0.015 (ID-1 gives
   0.024, a page or sheet with sharp corners about 0.007). A lone paperback
   page has nearly the ID-1 aspect and was otherwise taken for a card. The
   check needs the enclosing quad, so it is skipped on OpenCV < 4.11; it
   does not apply to Vision's rectangles either (no contour).
4. **Ranked by shape, not size**: score = (1 − aspect error / 0.12) ×
   quad/hull fit. A paperback page (aspect 1.62) or an A4 sheet in view is
   bigger than the card, and used to win when the area weighed in.
5. On macOS, Apple Vision's rectangles (aspect window 0.631 ± 0.08) are
   pooled with the contours and go through the same filter and ranking,
   with Vision's confidence in place of the hull fit. They no longer return
   early: on a card lying on an A4 sheet, Vision returns the sheet.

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

- live: a frame whose sides disagree by more than 2 % (`MAX_DISAGREEMENT`)
  is not a DPI sample and does not count towards auto-capture; nor is one
  whose opposite sides differ by more than 5 % (`MAX_PERSP_RATIO = 1.05`;
  the old 1.25 never fired — a 20° tilt measured 1.03–1.17);
- captured frame: above 2 % the value cannot be confirmed; the dialog asks
  to lay the card flat and recapture. After a manual trace it can still be
  confirmed, with the warning.

On the synthetic set (two seeds, 192 card frames each) the frames that pass
the gate have a mean DPI error of 0.46–0.49 %, and no negative passes it.
Lay the card **on the page**, not beside the book: the card measures the
plane it lies on (3 cm of book at 40 cm is ~7 %). Don't hold it.

## At capture time

If `<APP_DATA>/camera_params.json` exists, `MainWindow.capture()`
undistorts the frame with `CaptureUndistorter` (`aglaia/workers/Calibrator.py`,
shared with the DPI dialog):

1. `cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))`.
2. The same remap as `cv2.undistort(frame, mtx, dist, None, newcameramtx)`.
3. Writes the raw frame as `.jpg`.
4. Stamps DPI EXIF via PIL `.save(dpi=(dpi, dpi))`.
5. Builds `ImageBuffer(rgb_frame, dpi=current_dpi or args.input_dpi or 100.0, ...)`.

The calibration DPI overrides `--input-dpi` when both are present.

## Camera matrix into PageDewarper

`PageDewarper.inject_step_options` pulls calibration from `args.options["calibration"]` into each `PageDewarper` step's options — but **only when the matrix is real** (`Initializer._is_real_calibration`); an identity / placeholder matrix is rejected (it underflows `focal_length` to ~0.001 and sends Powell wandering):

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

`PageDewarper.__init__` then normalizes the matrix to the `[-1, 1]` cube the page-dewarp library expects:

```python
scl = 2.0 / max(h, w)
focal_length = (fx + fy) / 2 * scl
K[0,0] *= scl; K[1,1] *= scl
K[0,2] = (cx - w*0.5) * scl
K[1,2] = (cy - h*0.5) * scl
```

If no calibration is available, the default `focal_length: 1.3` (`DewarpOption.focal_length`, overridable per step in the pipeline YAML) is used.

## Manual edit

`<APP_DATA>/camera_params.json` is a plain JSON file. Safe to edit by hand if you have measurements from another source. Required keys: `camera_matrix`, `dist_coeffs`, `dpi`, `resolution`. Optional: `new_camera_matrix`.

Delete the file to force the GUI to ignore calibration on next start.

## Troubleshooting

- **"Chessboard corners not found"** — bad lighting, too much glare, or board partially out of frame. Move closer / tilt to avoid reflections.
- **DPI looks wrong by a constant factor** — wrong `square_size_mm` in config, or the PDF was printed with scaling. Measure printed squares with a ruler and update the config.
- **Undistorted frames look worse than raw** — likely too few samples or too little FOV coverage. Recapture with more variety in board position/orientation.
