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

## At capture time

If `<APP_DATA>/camera_params.json` exists, `MainWindow.capture()`:

1. `cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))`.
2. `cv2.undistort(frame, mtx, dist, None, newcameramtx)`.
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
