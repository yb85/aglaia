# GUI (aglaia)

PySide6 desktop app. Entry: `uv run aglaia gui [PROJECT]` — `gui` is the
default command, so `uv run aglaia` and `uv run aglaia ~/book.agl` open it too.
See the [CLI reference](./cli.md).

## Layout

A top tab bar switches between **Scans**, **Edit pipeline**, **Settings**,
**Log**, and any open image/debug viewer tabs. The **Scans** tab is the main
workspace: a collapsible left panel, the captured-scans area (grid / table /
gallery views), and a right-edge **sidebar** whose **ActivityBar** icons swap
the content pane between the **Capture**, **Import**, **Pipeline**, **OCR** and
**Export** tabs. The live webcam preview lives inside the **Capture** tab.

```
┌─────────────────────────────────────────────────────────────────────────┐
│ Scans │ Edit pipeline │ Settings │ Log │ …          ← top tab bar         │
├─────────────────────────────────────────────────────────────────────────┤
│ collap- │  Captured scans                       │  Sidebar tab    │ Act-  │
│ sible   │  (grid · table · gallery)             │  content pane   │ ivity │
│ left    │                                       │  ┌───────────┐  │ Bar   │
│ panel   │  ┌─────────────────────────────────┐  │  │ Capture   │  │ [▣]   │
│         │  │ ScanItemWidget #N               │  │  │  webcam   │  │ [⤓]   │
│         │  │  raw → step01 → … → output      │  │  │  preview  │  │ [⫶]   │
│         │  └─────────────────────────────────┘  │  └───────────┘  │ [A]   │
│         │   …  (top = newest)                    │  Import·Pipe·   │ [⇪]   │
│         │                                       │  OCR · Export   │       │
├─────────────────────────────────────────────────────────────────────────┤
│  Status / Voice label                                  ← bottom status bar │
└─────────────────────────────────────────────────────────────────────────┘
```

Sidebar tab widgets live in `aglaia/gui/sidebar/tabs/` (`CaptureTab`,
`ImportTab`, `PipelineTab`, `OcrTab`, `ExportTab`); the `ActivityBar` +
content `QStackedWidget` are assembled in `aglaia/gui/sidebar/SidebarPanel.py`.

## Threads / processes

- **MainWindow** runs on the Qt main thread.
- **WebcamThread** (`aglaia/gui/WebcamThread.py`) — QThread, `cv2.VideoCapture`, applies rotation/mirror/flip per frame, emits `change_pixmap_signal`. `get_frame()` returns the latest BGR frame on demand. 30 FPS cap.
- **ProcessMonitor** (`aglaia/workers/ProcessMonitor.py`) — QThread that blocks on `log_queue.get(timeout=0.1)` and re-emits messages as Qt signals on the main thread. Handles `image_event`, `worker_started`, `log_info/warning`, `error`, and `timing` (printed via Rich).
- **VoiceWorkerVosk** (`aglaia/gui/VoiceWorkerVosk.py`) — QThread running Vosk offline against a constrained grammar, on every platform. Emits `command_detected(action)` and `transcription_update(text)`. Skipped when the `voice` extra or the model is absent. (Apple Speech drove this until 2026-08; it is gone.)
- **Processing chain** — separate worker processes started by `IntegratedProcessingChain.start()`. Workers persist each step directly to the project `.agl` SQLite DB (no separate writer process).

## Workflow

Projects are a single SQLite `<slug>.agl` file — there are no per-step output directories on disk. Raw captures and imports become `scans` rows plus a raw root `nodes` row pointing at a `COLOR` image blob (`aglaia/storage/persister.py` `Persister`); every pipeline result is persisted as a further node. The only sibling files are slug-prefixed debug dirs and the export target.

1. `initialize(mode="capture")` (`aglaia/workers/Initializer.py`) parses args/config and builds `args.options`. For capture mode `args.options["paths"]` holds only `root`, `debug_prefix`, and `export` — no `raw`/`output` dirs.
2. `load_calibration()` reads `<APP_DATA>/camera_params.json`. If present, `cv2.getOptimalNewCameraMatrix` is computed at capture time and each grabbed frame is undistorted before it is persisted (no on-disk save).
3. `create_processing_chain(args, log_queue, db_path=…)` builds the `IntegratedProcessingChain` (`aglaia/workers/Initializer.py`). `chain.start()` spawns the multiprocessing workers — they persist each step straight to the project DB (no separate writer process).
4. `load_existing_scans` rebuilds the right-hand panel **from the SQLite DB** (`ScanRepo.list_active` → `NodeRepo`), replaying every persisted node into its `ScanItemWidget` and seeding `current_idx` from the highest scan idx.
5. `WebcamThread`, `ProcessMonitor`, `VoiceWorker` start.
6. On user action:
   - **Scan** (key `Space`/`S`, voice `scan|check|next|photo`, SIFT auto-trigger, button — all funnel through `MainWindow.capture`): grab frame → undistort (if calibrated) → BGR→RGB → in one DB session create the scan + persist the COLOR blob + raw root node (`Persister.persist_image` / `persist_node`, `ScanRepo.set_root`) → spawn the raw `ScanItemWidget` → enqueue an `ImageBuffer` (carrying `scan_id`/`parent_node_id`/`pipeline_version_id`) on the chain input queue. No `.jpg` is written.
   - **Import** (Import tab → `_on_sidebar_import_requested` → `aglaia/workers/ImportHelpers.py`): `enqueue_image_files` / `enqueue_pdf_files` persist each image — and each PDF page, rendered per-page via pypdfium2 (`pdf_extract.render_page`) — as a scan + raw root node, emit a `scan_imported` `log_queue` event, and enqueue the `ImageBuffer`. `ProcessMonitor` re-emits the event; `MainWindow.on_scan_imported` spawns the raw widget immediately, before any worker stage completes.
   - **Trash/undo** (`Backspace`/`D`, voice `trash|delete|cancel`): pop last from history, then **soft-delete** the scan in the DB (`ScanRepo.soft_delete` sets `scans.deleted_at`) so it drops out of the active list. No blobs are removed.
   - **Quit** (⌘Q / Ctrl+Q via `QKeySequence.StandardKey`, voice `done|quit`): closes the window.
   - **Rotate** (`R`): cycles preview rotation by 90°.
7. Worker `image_event`s are routed by `scan_id` (`MainWindow.on_image_event` → `scan_widgets_by_scan[scan_id]`) to update the matching `ScanItemWidget` as each node lands. The user picks the kept page per branch in the widget; export happens via the Export tab (see below).
8. On close (`closeEvent`): stop the webcam/monitor/voice threads, close the thumbnail loader, and `shutil.rmtree(<workspace>/<output_dir_name>/._temp)` if that temp dir exists. No PDF is generated on close.

## ScanItemWidget

`aglaia/gui/ScanItemWidget.py`. One per captured scan. Shows the file's progression through pipeline steps:

- `raw` thumb → one thumb per pipeline step (`pipeline_steps` = the `instance_name`s computed in `MainWindow.__init__`).
- `output` thumb is the latest persisted result for the scan.
- A 200 ms single-shot timer coalesces the refreshes triggered by a burst of `image_event`s into one repaint.
- On startup the widget is rebuilt from the project DB (`load_existing_scans` → `ScanRepo` / `NodeRepo`), not from files on disk.

## Per-page processor disable

Replaces the old exit-stage navigation (chevron step-back/forward, gallery
star, table select-as-chosen — all removed). Each page-layout can individually
**disable** a toggleable processor (linear COORDINATE/PIXEL_VALUE steps;
PageDetector and other ROI/branch-emitting steps are locked). Toggling writes a
`step_overrides` row and reruns that scan from raw (`set_step_disabled` →
`_reprocess_snaps_callback`); see [storage.md](storage.md#per-page-processor-disable-step_overrides).

The three views surface it differently, all via `MainWindow.cell_disable_states`
(`{node_id: (toggleable, disabled)}`) + `MainWindow.toggle_step_disabled`:

- **Table** (`ScansTableView`) — primary. Click a stage cell to toggle it;
  disabled cells get a red strike.
- **Grid** (`ScanItemWidget`) — keeps the chevrons (display nav only now). A
  round overlay on the displayed stage shows its pipeline index (or `R` for
  replay) — blue = active, red `✕` = disabled; click toggles. A 3px band at the
  thumbnail's top is a mini-map of the layout's disabled steps (one red slot per
  disabled stage), hidden when nothing is disabled.
- **Gallery** (`ScansGalleryView`) — a toggle (replacing the star) on the
  current stage; left/right still walks stages.

  **Navigation.** Arrows or WASD step: up/down between scans, left/right
  between stages of the current scan. **Home / End** jump to the first / last
  scan, and so do **⌘↑ / ⌘↓** — Home and End need Fn on most Mac keyboards,
  and ⌘↑/⌘↓ is the native start/end-of-document idiom there. With the mouse,
  **shift-click the up/down chevron**: the same "all the way" convention as a
  shift-click in a list, reusing a control already on screen rather than
  putting two more floating buttons over the page, which is the one part of
  this view that should stay clear. The chevron tooltips name the shortcuts,
  because a keyboard-only feature is an invisible one.

  A jump carries the current stage across, exactly as a single step does —
  arriving at page 300 must not also discard the stage being examined.

## Camera memory

Rotation, mirror and flip are remembered **per camera**, in the app-data
config DB (`camera_transforms`), and re-applied when that camera is opened
in any later project. The rig does not move between books, so the correction
that makes its feed upright is a property of the camera, not of the project.
Keyed by the device's name (AVFoundation `localizedName`), not its index —
indexes shift when devices come and go. An explicit `--transform` on the
command line wins for that session; setting the transform back to identity
forgets the entry. (`aglaia/gui/camera_memory.py`)

## Settings

`SettingsTab` is one column of titled sections, one row per setting (name and short
explanation, then the control). It holds only what no other place of the app sets,
and each key it writes must have a reader. The OCR tab, the Capture tab (dpi, camera)
and the toolbar (view, card size under `scan_card_width`) keep their own values.
Voice commands start with a capture project only if `voice_at_startup` is on.

The tip buttons (startup screen, sidebar) hide with a **supporter key**
(`aglaia/app_data/supporter.py`). The source has its hash only: never write the key
in the repository. After that, a switch replaces the field.

The **capture sound** (`gui/capture_sound.py`, `capture_sound`, off by default) plays
at the end of `MainWindow.capture`, when the page is in the project. The player is the
system's own (`afplay`, `winsound`, `pw-play` / `paplay` / `aplay`), because the app
ships without QtMultimedia. Without a player there is no sound and no error.
The sound is under CC BY 4.0: keep its credit in `ABOUT.md`, in the About window and
beside the file.

The **PDF defaults** (`export_jbig2`, off, and `pdf_ocr_layer`, on) are how the Export tab starts. A
change made in that tab counts for the session only. The page size options are
different: the Export tab itself remembers them.

*Original pipelines* moves the changed copies to `pipelines/replaced-<date>/` before it
puts the shipped versions back.

## Pipeline cards and pipeline editor

The **Pipeline** sidebar tab shows one card per step (`PipelineTimingView`), with
its timing and its main options (`MAIN_OPTIONS`, see
[processors.md](processors.md)). A click opens the card on editable fields:

- **Set** changes the pipeline of this project only. It writes the session's
  pipeline and a new row in `pipeline_versions`; the saved pipeline file, which
  other projects use, does not change. It is refused while pages are in progress,
  because a new pipeline replaces the chain.
- A card whose values differ from the saved pipeline of the same name (the user's
  copy, else the shipped one) has a coloured edge and a "Modified" line
  (`aglaia/gui/step_defaults.py`). **Reset** puts the saved values back in the fields,
  hidden parameters included, and *Set* applies them.
- The "Set resolution" card before the black and white step warns when its lowest
  dpi is under 200.
- The cards are gray, with a line that says why, while the pipeline editor is open:
  the editor holds its own copy and would write over the change.
- **Redo the existing pages** is off by default: only the next pages use the new
  values.
- **All parameters…** opens the editor on that step.

The editor (`PipelineEditorWidget`) has three columns the user can resize: steps,
parameters, preview (inside a project only). It shows the main options first; the
**All parameters** switch adds the others, and is hidden for a step that has none. Cards and editor build their fields with
the same `option_editor` (`aglaia/gui/option_fields.py`).

## Debug view / per-page editor (`DebugViewerTab`)

Click a stage thumb and a closable tab walks that page's chain, root → leaf.
Three columns: the stage strip, the selected stage's image, and the controls
with the step's data (`meta_json`) under them. The controls are beside the image
and never under it, because a page is limited by height. Drag the borders to
resize the columns; **Large image** hides the strip and the controls. Both are
remembered until the app closes.

**The strip** lists one row per pipeline step: a small thumbnail, the step
name, and a background that identifies the **kind of step** — the processor's
declared `REPLAY_TRAIT`: warps (COORDINATE), crops/splits (ROI), pixel ops
(PIXEL_VALUE); a step with no trait gets the plain zebra. It used to zebra on
the row INDEX, which carries no information — two adjacent look-alike stages
got two different shades and two unrelated stages got the same one, so
scrolling had no visible effect. Keyed by trait it reads as bands, a plugin
step included, and consecutive rows of one band (DPIfixer → SkewFinder)
alternate light/dark so a repeat is still a seam. Thumbnails are small on purpose: at the
old 200-px portrait thumb a ten-step chain needed ~3700 px of strip, so the
whole thing was a scroll with no landmarks; a default chain now fits a normal
window without scrolling.

One step can take several rows: its class lists them (`debug_rows`), each with
the fields it edits. `PageRectifier` has two (#322): **keystone**, with the
quad, and **sheet**, with the dewarp's controls. On a page of the joint fit
the keystone row shows the outline of the fitted page; dragging a corner
switches the page to the keystone + dewarp pair, and "Clear override" brings
the joint fit back. A curl or traced line of the model that is not running is
kept in the project, but not shown.

**The stage pane** shows the per-processor overlay composite — spans,
baselines, the fitted quad and grid — rendered in the background by the
processor class's `render_debug` (the built-ins' live in
`storage/debug_renderers.py`; a plugin overrides it or registers one with
`plugin_api.register_debug_renderer`). There is no "show overlays" toggle:
this view exists to show the debug data.

**Manual tuning** (M9). Stages can be corrected by hand; the edit is stored
per page-layout in `manual_overrides` and the page-branch is rerun. See
[storage.md](storage.md#per-page-manual-overrides-manual_overrides) and
[processors.md](processors.md).

What a stage can edit is read off its **class**, not its name (#141): its
`EDITABLE` fields (field → `MetaKind`) and the geometry its `render_debug`
puts under those names in a pane's `geom`. A `POLYGON` field gets vertex
handles, a `POLYGONS` field the region editor (a trash badge per region, an
add badge); the edit is stored under the field with the frame it was drawn on
(`frame_wh` / `<field>_frame_wh`), and **Clear override** drops exactly the
stage's fields. A plugin declaring `EDITABLE` therefore gets handles and Clear
with no host change; a pane offering `erase` owns the erase set even without
it. The sliders and hint text are keyed by FIELD (`skew_deg`, `roi`, `quad`,
`curl`); two field rules remain in the host — `quad` takes no inserted vertex,
and `layouts` is stored scan-wide because it decides how many branches exist.
A plugin `SCALAR` field has no generic editor (there is no range to draw a
slider from).

| Stage | Control |
|---|---|
| SkewFinder | a rotation handle on the image and a slider, both on the same angle |
| PageDetector | the ROI polygon — drag a vertex, double-click an edge to add one |
| TrapezoidalCorrection | the column quad — drag a corner. **Four corners, no more**: a keystone is a projective map from exactly four points, so this polygon refuses insertion. When the step fell back and found no quad, the corners are seeded from the frame — that is precisely the page a user wants to draw one on |
| PageDewarper | sliders for **arch**, **tilt** and the spine γ, the **spine handle** on the image, **Trace a text line** / **Trace an edge**, a **Binding** selector, **Find a better fit**, **Force dewarp**, plus **Straighten remaining bends** and drag-to-pin on the output (#277). The grid and the output preview the real result live |

**Arch and tilt are not the fitted parameters.** The solver fits α and β, the
sheet's slopes at its two fixed points: model x = 0 (the left edge) and
x = 1, where `z` is pinned to 0. Neither moves one visible thing on its own —
every drag of either reshapes the whole surface — which is what made them
unusable by hand. The editor rotates the pair:

```
arch = (α − β)/2        tilt = (α + β)/2
α    = arch + tilt      β    = tilt − arch
```

`z(0.5) = (α − β)/8 = arch/4`, so **arch alone bends the sheet** between its
fixed points and **tilt alone slides the bend** left or right. The second
fixed point is *not* the right edge. The model page is 1.1–1.9 units wide,
so x = 1 falls at 52–88 % of the width, and past it the shape is continued,
not fitted (bounded by #252). The old label "arch = mid-page rise" was
therefore wrong on most pages. The arch slider's tooltip now gives the page's
own fixed point, and the value label shows the raw value only (#281).

**Ranges, scale, dead zone (#281).** Arch and tilt run to ±0.5, the solver's own
slope bound, because joint fits do reach it; γ to ±0.15. The sliders show the
sheet's **effective** slopes. The stored curl keeps the solver's raw α, β,
which can be any size once a slope is at the bound (soft clip, #259). γ reaches past the fit's own grid (±0.10), to
where the best hand-found points sat. The old ranges came from one book and
left 1.4 % of the corpus untunable. The curl sliders are non-linear
(`_CURVE`: value = hi·(0.3·t + 0.7·t³) over the knob position t ∈ [−1, 1]).
That is about 3× finer than a linear slider near 0, where most pages live,
and coarser at the ends. The solver clips α and β at ±0.5, so past
|arch| + |tilt| = 0.5 a slider moves and the page does not. That dead zone
is shaded in orange on the arch and tilt grooves, and a value inside it turns
the label orange with a tooltip saying why.

**The preview is the real result (#273).** The first time a dewarp row is
selected, a worker thread builds the page's dewarp problem once
(`processors/curl_tuner.CurlTuner`: the input node decoded as a rerun decodes
it, the step's options from the running chain — calibration included — or,
without one, from the project's stored pipeline). Each slider move then runs,
off the GUI thread, the rerun's own frozen-curl solve: the pose, principal
point and page size are re-fitted around the curl, exactly as on reprocess.
The magenta grid on the source is that fit, and a low-resolution remap of it
(≤ 900 px) replaces the output half of the picture, framed in magenta. The
grid and the output match the rerun to the pixel (D12: 0.000 px). The old
preview drew the new curl with the last fit's pose and was off the rerun by
up to ~100 px (D12, tilt +0.05: the rerun moved the grid 47 px on average and
the old preview was 47 px off it, 100 px at worst). Solves are debounced
(40 ms) and never queued: one runs at a time and only the latest slider
position waits, so a fast drag cannot pile up work. A solve takes 40–150 ms. The note under the sliders gives
the result's size, and warns when the curl would fail the `max_oob` gate, so
the rerun would fall back to a gray page unless **Force dewarp** is on. A
page the dewarp passed through (too few spans) has no
live solve. The grid then falls back to the sheet drawn with the last fit's
pose, and the note says so. Magenta deliberately, not the renderer's green:
green is what was fitted, magenta is what the sliders are asking for.

**Find a better fit (#274).** The automatic fit can settle in a basin far worse
than a point the sliders reach. On D12 the best slider point has 1/20 of the
automatic fit's cost, and nobody finds it by hand. The button runs
`CurlTuner.candidates` on a worker thread, about 2–4 s. It solves a 3×3 grid
of (α, β) with no spine term, then the γ values (±0.05, ±0.10) on the four
best, keeping each shape's best γ. Every solve is frozen-curl, the same as the
sliders, so a candidate is exactly a `manual_overrides.curl` and storage is
unchanged. It drops a fit that would fail the `max_oob` gate, a fit whose page
size is outside ½–2× the keystone's rough page, and a fit within 4 px of a
cheaper one. Up to four outputs are shown, each with its cost against the
current fit's (`dewarp_cost`). A click sets the sliders, shows the result live
and stores the curl. **A human picks** because the cost cannot see the x-scale:
on G1 one candidate had the same cost as the shipped fit and came out 3.5×
too wide. Measured, the keypoint row deviation of the best candidate against
the shipped fit:

| page | shipped | best candidate |
|---|---|---|
| D12 | 0.298 mm | 0.060 mm (cost ×0.05) |
| second stuck page | 0.228 mm | 0.066 mm (cost ×0.09) |
| G1, G2, G3, G4, G6 | — | none cheaper than the shipped fit (best ×1.00–1.50) |

The note says "Nothing clearly better" when no candidate is at least 10 %
cheaper.

**γ needs a binding side.** The spine γ is a lift *at the binding*, so it acts
only where the page knows which edge is bound: a page of a spread gets it from
the layout (`page_side`), a single-page capture has none. There the γ slider is
disabled and says why, and **Binding** (auto / left edge / right edge) sets the
side for the page (`manual_overrides.binding_side`). The note beside it shows
what auto found. Setting a side changes the automatic fit too (spine weights,
curl seeds, γ grid), exactly as the step's `binding_side` option would (#272).

**The spine handle (#278).** Two dashed yellow page lines on the source: the
fold (where γ lifts the sheet) and, inside it, the line one decay length away
(how wide the fold is). Drag a knob sideways to move a line; the live result
follows as for a slider, and the release stores the curl's `x0` or `s`
(fractions of the model page width, see processors.md). The lines are page
lines of the current fit, so they bend with the sheet. They appear when γ has
somewhere to go — a binding side, or an `x0` already placed — and a placed
`x0` enables γ on a single page without a Binding choice. A slider move
keeps the placed spine; a "Find a better fit" pick, a plain curl, drops it.

**Trace a text line (#279).** Press the button, then drag along a line of
text on the source — one the detector missed, or one that comes out bent.
The release stores it in `manual_overrides.lines` with the frame it was drawn
on and reruns the page; the fit then uses it, weighted above a detected line
(see processors.md). Traced lines are drawn in blue, each with a trash
badge; **Clear override** drops them with the curl. With a stored curl the
live preview re-solves on the new evidence; an automatic fit shows it on the
rerun.

**Trace an edge (#280)** works the same way for a straight vertical edge — a
text margin, a column rule, the paper's edge — drawn in orange. The lines
that end on it are held to one vertical line of the page, which is the only
control that corrects a leaning margin (pitch, shear): the sliders set the
curl, not the camera.

**Tune the keystone first.** A stored curl is frozen, but the pose is
re-fitted around it on every run, from the dewarp's input. A quad edit (or a
deskew or ROI edit) upstream changes that input. The curl then sits on a
different camera, and a curl tuned before the edit may no longer suit the
page. Order matters: correct the quad, then tune the curl. After an upstream
edit, reselect the dewarp row: the live preview rebuilds from the new input
and shows what the stored curl now gives. **Clear override** returns the page
to the automatic fit.

**Force dewarp** runs the fit past the `min_spans` guard and the `max_oob`
gate. Both are right by default and both are sometimes wrong — a sparse page
whose few spans are perfectly good, a wide fit the gate reads as runaway. The
result may be worse; the node records `manual: force` (and `oob_forced` when
the gate was the thing overridden), so a bad page stays explainable.

**Straighten remaining bends (#277).** The residual mesh of the dewarp (#276,
see [processors.md](processors.md)) corrects what the sheet cannot follow — a
lifted corner, the curl at the gutter tip. The box is ticked when the mesh is
applied: by the automatic gate (the note shows its held-out test, `auto:
before → after mm`) or because the user ticked it; unticking turns it off for
the page. **Drag-to-pin:** press on a point of a bent line in the *output*
picture and drag it vertically onto where it belongs (the guide grid); on
release the pin is stored, the mesh turned on and refitted with the pin as a
heavily weighted target. A pin is stored in the frame of the mesh-free output
(the mesh does not change the output size), so it survives the refit it
causes; a pin is dropped when the fit's output size changes (an upstream edit).
**Clear pins** keeps the toggle, **Clear override** returns to the gate. Pins
are off while a live curl preview covers the output, and the live curl
preview itself does not show the mesh — the rerun does.

Handles are vector, painted by `DebugEditCanvas.EditCanvas` over the raster.
The renderers hand them the geometry as numbers (`geom`), in the coordinates
of the **stage frame**, with two mappings beside it:

- `origin` — where that frame sits inside the composite: the label bar above
  it, the crop offset of a child drawn on its parent;
- `scale` — what `_png_data_url` shrinks the composite by on its way out (Qt's
  allocation cap). The picture on screen is not the composite.
- `output_rect` (dewarp only) — `[x, y, w, h]` of the output picture in the
  composite, which the live curl result is laid over (#273).

A handle is drawn at `(point + origin) × scale`. Miss `origin` and every
handle sits a bar-height, or a crop, from its pixel; miss `scale` and the
error grows with the coordinate, which reads as everything shifted down and
right.

Every spatial edit stores the frame it was made on, so a polygon is validated
rather than silently rescaled.

**After a rerun** the branch's subtree is wiped and rewritten, so the tab's
leaf node is a dead row. If the tab's own branch is *gone* — the layout set
was edited and its layout deleted — `reload_for` re-targets the scan's first
surviving branch instead of declining: `_reprocess` leaves the editor in a
busy state that only `reload_for` clears, so declining left it disabled on
"Reprocessing…" for the rest of the session over a page that had already
finished (#121). A scan with nothing left at all clears the busy state and
says so, rather than freezing. `MainWindow._refresh_debug_tabs`, on `branch_ready`,
re-targets every open tab of that page-branch and re-keys `_debug_tabs` —
without it the tab keeps showing the pre-edit chain and the editor reads as
broken.

While that rerun is in flight the tab keeps the **previous composites** on
screen (`_adopt_stale_overlays`), row by row and only where the processor
still matches. Dropping them meant the dewarp's source | output picture was
replaced by the bare stage image plus the light Qt overlay for the whole
render — exactly while the user was comparing the live slider grid against
it (#106).

### The layout set (PageDetector rows)

On a PageDetector row the handles work on **every layout at once, in PARENT
coordinates** — the whole photo, not one child's crop. Before, the polygon
lived in the crop the detector had chosen and was clamped to it, so a page
could only ever be corrected *inwards*: a vertex could not be dragged out to
where the page really was, and the orange box was a wall.

- **Drag a vertex** anywhere on the photo; double-click an edge to insert one.
- **Trash badge** — a translucent disc at each layout's barycentre. The last
  layout keeps none: deleting it would leave the page with nothing to process.
- **Add badge** — top-right of the picture. Drops in a rectangle to drag into
  shape, offset from the ones already there so a second Add is not hidden
  under the first.

The set is stored once per scan on the **trunk** (`branch_path == ""`,
`manual_overrides.layouts` + `layouts_frame_wh`), because it decides how many
branches exist and so belongs to none of them. `PageDetector` reads it before
its own empty-page guard and lets it REPLACE detection: that is what makes a
deletion stick (a layout removed by hand is not found again next run), what
lets a layout be added to a page the detector saw as blank, and what lets the
crop follow the polygon instead of the other way round. `smart_merge` and
`max_pages` are skipped — they guard a guess, and this is not one.

A whole-scan rerun goes through `MainWindow._rerun_scans_from_raw`, which
calls `ScanItemWidget.forget_layouts()` on each card first. `handle_event`
only ever ADDS a stem, so a rerun producing FEWER layouts left the extra ones
on the card — a deleted layout kept showing its thumbnail, built from nodes
the rerun had already dropped from the DB (#123). The raw entry survives (it
is what the rerun feeds from); the incoming events rebuild the rest.

Editing the set reruns the **whole scan**, not one branch: which branches
exist is exactly what is being decided, so resuming from the split point would
rerun children about to be renumbered or deleted. Each resulting child is
stamped `manual: layouts`, named for the instrument — only that one explains a
changed page count.

**Auto-process** (on by default, remembered for the session) reruns the page
once a value *settles* — never per drag step. `EditCanvas.edited` fires on
every mouse-move so the handle tracks the cursor; `edit_finished` is the
commit, emitted on release (and immediately for an atomic edit like a
double-click vertex insert). Persisting and rerunning on `edited` launched a
chain rerun per move event, hundreds deep into one drag, until memory ran out
and the app died (#116). The sliders debounce the same way, on
`sliderReleased`.

Turn it off to make several edits and run once —
the **Reprocess** button lights up, and is dimmed while auto-process is on
because there would be nothing for it to do. **Clear override** drops this
layout's stored values and restores the automatic result.

Any other edit — a deskew, a quad, an erase region, the dewarp sliders, a
per-page step toggle — reruns only its **page-branch**, and only from the
**edited step** (#211): every node is persisted, so `reprocess_branch` resumes
from the edited node's parent (`from_step`, the edited node's `step_idx`) and
drops just the nodes below it. A dewarp override no longer reruns DPI fix,
binarize, deskew and keystone. With several edits pending (auto-process off)
the rerun starts at the earliest edited step of the branch; an edit on another
branch, at or above the split, or with no stored parent resumes from the split
point. The output is the same as a rerun from the split point.

Manual tuning **survives a force rerun**: the pages come back as they were
corrected. The Force-rerun dialog therefore offers three ways out — *Cancel*,
*Reprocess all*, and *Reprocess all and clear manual overrides* (in the danger
colour: it throws away work done by hand, which no rerun can recover). The
third clears `manual_overrides` only; the per-page step **disables** live in
`step_overrides` and keep their own toggles in the scan views.

Every rerun path — the card's ↻, *Reprocess all*, and *Apply pipeline +
reprocess* — first calls `_prepare_cards_for_rerun()`, which puts each card
back to its raw source (`ScanItemWidget.forget_layouts`) before the wipe. A
card's state is not a view of the DB, it is accumulated from events:
`handle_event` only ever ADDS a stem, and the decoded-pixmap cache is keyed by
`image_id` — a rowid the reprocess **reuses** for new pixels (257 ids came
back holding different content across one 121-scan rerun). So a card that is
not reset paints the previous run: ghost layout columns, and thumbnails of
images that no longer exist (#123, #162).

An edited pipeline also has to reach the live cards: `_spawn_widget` passes
`pipeline_steps` once and reuses the widget for the session, so
`update_pipeline_context` pushes the new list through
`ScanItemWidget.set_pipeline_steps`. Without it the card walks its original
stage rail with the new step names appended at the end, and `is_final` — which
decides the final-step zoom and where the OCR badge sits — stops matching.

`update_pipeline_context` is also where the window gets the **new chain's input
queue**. The apply runs on a plain `threading.Thread`, so the hand-off uses
`QTimer.singleShot(0, window, _swap)`: the `window` context queues `_swap` on the
GUI thread. Without a context object the timer belongs to the worker thread,
which has no Qt event loop, and never fires. The window then kept the stopped
chain's queue, and every capture after an Apply was lost, while card reprocess
(which goes through the live chain) still worked (#204). Any `singleShot` from a
`threading.Thread` / `BackgroundPrep.spawn` target in `app.py` must pass a context —
`tests/gui/test_thread_singleshot.py` enforces it.

When the chain goes idle, `_reconcile_progress_if_idle` forces the bar to 100 %
and clears stuck spinners (it exists to rescue a dropped `branch_ready`). That
is also how a run that genuinely lost work reports itself complete, so it now
calls `_report_scans_left_unprocessed`: active scans with no live `branches`
row are named in the Log tab and counted in a toast. One reprocess lost 35 of
121 scans and said 100 %; the hole only surfaced at export.

"Idle" must mean *done*, not *not started*: Reprocess all, Fix input DPI,
Apply pipeline, a card's ↻, imports and the open-time catch-up all prepare
their work on a thread (`BackgroundPrep` in `app.py`) before anything is
queued, and the idle predicate stays false while one runs. Without that the
wipe of a large project idled the chain long enough for the bar to snap to
100 % and then count the real pages on top (169/154, #230). As a second guard,
a real `branch_ready` after a forced 100 % drops the padding and counts again.

The slider ranges are chosen for manual tuning, not for the solver's freedom:
they cover the corpus's fits, not the whole clip box (see "Ranges, scale, dead
zone" above).

## Hand-edited pages in the scan views

A page carrying manual overrides looked exactly like one the pipeline decided
alone, everywhere outside the debug editor. All three views now mark it with
one quiet dot — `widgets.ManualPip`, the primary accent, no glyph, no text —
whose tooltip names what was touched ("Hand-tuned: deskew angle, dewarp
curl").

| View | Where |
|---|---|
| Table | beside the branch label, where the eye reads the row's identity |
| Card grid | top-right of the layout thumbnail, clear of the disabled band (top edge) and the nav buttons |
| Gallery | top-right of the stage image, clear of the star (top-left) and the disabled glyph (centre) |

Quiet is the requirement: a hand-edited page is not a warning, so the mark
must not compete with the disable strike (red) or the trashed state, and it is
absent entirely on a page with no override — which is the common case, and the
reason the mark says anything at all.

All three read `MainWindow.manual_fields_for_layout(scan_id, branch_path)`,
which merges the layout's own payload with the pre-split trunk's. It is
memoised per scan like `cell_disable_states` — the views ask on every repaint
and it is one SQLite round-trip each — and the cache is dropped on
`branch_ready` and on every edit the editor writes.

## Pages flagged for review

A geometric step that doubts its output (an implausible keystone, a dewarp
that stretches a sparse page) flags the page instead of reporting plain
success (#249; codes and semantics in [imagebuffer.md](imagebuffer.md#review-flags)).
The card grid makes those pages easy to find:

- **Badge** — `widgets.ReviewBadge`, a yellowish green `flag` glyph (`COLOR_REVIEW`) on
  the layout's thumbnail, bottom edge just right of the eye toggle (the hand
  mark has the bottom centre, the OCR badge the bottom right). Its tooltip
  reads the reasons in words ("Check this page: keystone sheared; dewarp
  stretches a sparse page"). Absent on an unflagged or hidden page. It means
  "take a look", not "bad page", hence not the warning colour.
- **Filter** — a `flag` toggle in the Scans tab corner (grid view only):
  checked, the grid shows only the scans with a flagged page
  (`MainWindow.set_review_filter` → `ScanItemWidget.set_review_filter`). A
  filtered-out card gives up its slot in the `FlowLayout`; each card
  re-applies the filter whenever its flags change, so a page that gets
  flagged (or fixed) during a reprocess appears (or leaves) on its own.

The card reads the reasons from its nodes' meta: live events carry the full
meta, and at boot `load_existing_scans` restores, for REVIEW nodes only, their
status and `review_reasons` (`_restored_review_meta`) — the other nodes are
still restored without meta, so a large project does not parse every node's
JSON at startup. A REVIEW stage also gets a border in the
flag's colour.

## Calibration buttons

- **Full Calibration** — guides the user through capturing `calnum` (default 10) chessboard frames. Last sample is taken with board flat at "book distance" → its measured px-per-square sets the DPI. Calls `Calibrator.finalize_calibration` → `save_calibration(...)` → writes `<APP_DATA>/camera_params.json`. Restart capture to pick up the new calibration.
- **Calibrate DPI** — single-sample, updates only the DPI field while keeping the existing camera matrix.
- **Calibrate focal length (2 cards)** — in the DPI window, once a card gave the DPI: measures the camera distance shown under the DPI in the Capture tab (click it to type a value). See [calibration.md](calibration.md).

Print `assets/calibration/calibration-chessboard_A4_7x10sq_25mm.pdf` on real A4 (at 100%) as the calibration target — generate it with `scripts/gen_calibration_board.py`. Default board is 6×9 inner corners at 25mm squares (see `docs/calibration.md`).

## Voice commands

Defaults from `config/default.yml`:

```yaml
voicecontrols:
  scan:  [scan, check, next, photo]
  trash: [trash, delete, cancel]
  quit:  [done, quit]
  debounce_time: 2
```

Implementation: the recognizer runs continuously; only **new** words on each partial result are matched. A 2-second debounce prevents double-firing. Display label shows last ~10 words.

## Keybindings

Defaults:

```yaml
keycontrols:
  scan:   [Space, S]
  trash:  [Backspace, D]
  rotate: [R]
```

Quit (⌘Q / Ctrl+Q) and close-tab (⌘W / Ctrl+W) use platform-standard
shortcuts wired via `QKeySequence.StandardKey`; they are **not** configurable
in `keycontrols`.

**Editable in the app.** The capture panel's shortcut legend carries a small
pencil; it opens a modal with **two slots per action**. Clicking a slot *arms*
it — the next key or combination pressed is what it becomes, and focus leaves.
No record button, no timeout. Tab and Escape stay the dialog's, so an armed
field cannot trap the user in it; bind Escape from the other slot.

Two slots per action is not decoration. A **presentation remote**'s fullscreen
button typically cycles between `Shift+F5` and `Esc`, so driving capture from
one needs both bound to the same action — which is the case this was built
for.

Bindings are stored per user in the app-data config DB (`KEY_KEYBINDINGS`) as
`QKeySequence` portable strings, and override the YAML `keycontrols` per
action. An action the user **cleared** is stored as an empty list: that is a
decision, not an absence, so it does not fall back to the YAML default.

Matching goes through `QKeySequence` (`aglaia/gui/keybindings.py`). The
hand-rolled matcher it replaced compared key NAMES against `event.text()` and
a table of seven names, and never looked at `event.modifiers()` — so no
combination was expressible at all. Every legacy default (`Space`, `S`,
`Backspace`, `D`, `R`) parses as a `QKeySequence`, so a config written before
the change keeps working untouched.

### Priority over the focused widget

The bindings are taken by an **application-level event filter**
(`MainWindow.eventFilter`, installed on the `QApplication`), not by
`keyPressEvent`. That method is the last stop in Qt's propagation: whatever
has focus sees the press first, and anything it accepts never reaches the
window. So `PgUp` paged the list view's scroll area instead of capturing —
it worked in the gallery, which does not consume it — and the first press
after a click was eaten by whatever had just taken focus, which reads as
"I have to press twice" (#119). A filter on the window would not have helped:
that is still downstream of its own children.

The filter only pre-empts while capture is genuinely in front
(`_capture_keys_have_priority`): the window is active, no modal dialog is
open, the capture panel is visible, and focus is not in a text entry
(`keybindings.is_text_entry` — `QLineEdit`, `QTextEdit`, `QPlainTextEdit`,
`QAbstractSpinBox`, an editable `QComboBox`, and their subclasses). Those two
exclusions are what keep `s` a letter in a filename field and let the
keybinding recorder — itself a `QLineEdit`, inside a modal — **record** a
bound key rather than fire it. Auto-repeat is ignored, so a stuck key cannot
spray captures. `keyPressEvent` stays as the path for a press that reaches
the window on its own.

## Input transforms

`WebcamThread.set_transform(str)` parses a string like `"180+mirror"`: rotation in {0, 90, 180, 270}, plus optional `mirror` (horizontal) and `flip` (vertical). The GUI transform buttons mutate this state live.

## OCR tab

The sidebar **OCR** tab (`aglaia/gui/sidebar/tabs/OcrTab.py`) picks an engine via a
`RadioCardGroup` and fires `run_requested(engine, languages, mode, complement)`
→ `MainWindow._on_ocr_run_requested` → `OcrWorker`.

**Only three cards are shown**, with the rest behind a *"N more engine(s)…"*
handle. Six cards is a wall, and for almost everyone the answer is one of the
first two — Apple Document and Cloud on a Mac, Cloud and GLM elsewhere, which
is what the declared card order already lands on once `_platform_ok` has
dropped the engines this OS cannot run.

Which three: the first three that are **usable** (`_visible_engine_keys`). A
card whose weights are not downloaded is an Install button, and that is not
what someone opening this panel came for, so it waits with the rest. Two rules
keep the fold honest: the **selected** engine is always shown — hiding the
engine that is about to run would be a panel lying about what it will do, and
it also means someone whose persisted choice is Surya opens the panel already
unfolded — and when *nothing* is usable (a fresh install, no models, no key)
the first three are shown anyway, or the Install buttons would be unreachable.

Engine cards:

- **Apple Document engine** (`apple_docs`) — **default on a capable Mac.**
  macOS 26 `VNRecognizeDocumentsRequest`: a structured, reading-ordered
  document tree (`meta.document`) plus a flat-line confidence pass. Lines
  Apple Vision can't read (non-Latin scripts like Greek — per-line
  confidence below the **confidence gate**) are cropped and re-OCR'd by a
  **complement** engine chosen in the card's *Complement engine* dropdown,
  filled from the registry (`direct_block_engines()`; **Surya** default, or
  None). Fail-open: if the complement is
  unavailable the Vision text is kept. The gate is a system param (default
  **0.7**): env `AGLAIA_OCR_CONFIDENCE_GATE` → SQLite `KEY_OCR_CONFIDENCE_GATE`
  → default, resolved by `resolve_confidence_gate()`. Raise it to offload more
  lines, lower it to offload fewer. See `aglaia/workers/ocr/apple_docs.py`.
- **Apple Vision** (`apple_vision`) — the flat `VNRecognizeTextRequest`
  path with the geometric Markdown heuristics.
- **Surya 2** / **GLM-OCR** — local VLM engines, served
  by MLX on Apple Silicon and vLLM on CUDA (needed off-mac and for full-page
  VLM runs). PaddleOCR-VL was dropped in 2026-07.
- **Cloud OCR (Mistral)** (`mistral_cloud`) — **whole-document** engine. The
  selected pages are assembled into **one PDF** (bitonal scans → CCITT G4, the
  same codec as our exports; colour/grey → JPEG), uploaded once to Mistral's
  Document AI (`mistral-ocr-latest`), and the per-page Markdown spliced back
  into per-branch results (`meta.markdown`, rendered verbatim by md_export).
  Reads any script (Greek, etc.) off-device. `whole_doc = True` makes
  `OcrWorker` send every selected page (per run mode: missing / missing+stale
  / all) in one `recognize_batch` call. Mistral caps an upload at **1000
  pages / 50 MB** — over that, the engine **truncates** to the leading pages
  that fit, OCRs those, and leaves the rest *pending* (flagged
  `meta.truncated` → `OcrWorker` `fail()`s them); a Log-tab advisory tells
  the user to **run OCR again** to continue. Page mapping is positional
  (Mistral page *i* → the *i*-th selected scan). Needs an API key; the SDK
  and the keychain are base dependencies. See
  `aglaia/workers/ocr/mistral_cloud.py`.

  *API key* — set via the card's **Set API key…** button (masked dialog).
  Resolution order (`aglaia/app_data/secrets.py`): env `MISTRAL_API_KEY` →
  `APP_DATA/.env` → **OS keychain** (`keyring`). `.env` is checked before the
  keychain so a dotenv-style dev never triggers a keychain unlock prompt.
  *Write* prefers the OS keychain, falling back to a cleartext `APP_DATA/.env`
  (0600) only when no keychain backend exists (headless Linux/Windows).
  Optional password-manager backends: `uv sync --extra keyring-bitwarden` /
  `--extra keyring-1password` (keyring auto-discovers them).

  *Key status line* — the card says where the key resolves from. Reading a
  keychain item pops a system password prompt on **macOS only**
  (`secrets.keychain_read_prompts`), so there the card probes the keychain
  only once the user engages Cloud OCR, and shows a neutral hint until then.
  On Linux (Secret Service) and Windows (Credential Locker) the read is
  silent, so the card probes at startup — deferring there only hid a key that
  was stored.

  *When there is no keychain* — the key falls back to a plaintext
  `APP_DATA/.env` (0600). `secrets.keychain_backend()` says which of the two
  reasons applies, and both the key dialog and the post-save message name it:
  `not_installed` (the `keyring` package is absent — a damaged environment,
  since it is a base dependency) or
  `no_backend` (keyring is there, nothing answered — headless Linux, bare
  Windows). Reporting the second for the first read as a broken macOS
  Keychain on a machine whose Keychain was fine (#107).

**Gating** (`aglaia/workers/ocr/apple_caps.py`): not macOS → both Apple cards
disabled ("macOS only"); macOS pre-26 → only the Document card disabled
("Requires macOS 26+"); macOS 26+ → both enabled. If the default card ends up
disabled, the tab falls back to the first enabled card. The Document engine
needs **no** Apple Intelligence.

## Export

The sidebar **Export** tab (`aglaia/gui/sidebar/tabs/ExportTab.py`) shows four
built-in format cards — plus one card per installed export destination — picked
via a radio group, then one **Export** button dispatched by
`MainWindow._on_export_clicked` on the selected key:

- **PDF** — `make_pdf("output")` → `create_pdf_from_db` assembles the chosen
  branch terminals into one PDF. Toggles: JBIG2/G4 compression, an optional
  OCR text layer (tagged with the engine, e.g. `_appleOCR`), and **Match page
  size** (#225, persisted with its alignment under `pdf_match_page`): one page
  size for the book, with an exclude list (labels as in the scan list — `11a`,
  `22`, `40b-45a`; a bad list shows an inline error and disables Export) and
  vertical (`auto|top|center|bottom`) / horizontal (`left|center|right`)
  alignment. The textpack card and destination sends use the same options.
  The PDF options (JBIG2, OCR layer, Match page size and its exclude /
  align / Inspect) are **one widget**, `ExportTab.pdf_options`, moved into the
  selected card whenever that card writes a PDF: the PDF card, the OCR
  textpack card, and a destination card (e.g. Corpus) whose *Export as* is
  PDF or textpack (#234, `_place_pdf_options`). Never a copy: one set of
  controls, one state, and the same `MatchPageSize` reaches every writer.
  **Inspect…** next to the exclude field (#228, `aglaia/gui/PageSizeInspector.py`)
  opens a modal scatter plot of every exported page's width × height in mm
  (rows from `_select_export_rows`, blobs fetched only for the hovered page):
  dashed lines at the resulting W × H, the points that set them ringed in red,
  excluded pages hollow. Hover → label, size and thumbnail; click → the page's
  label is appended to the exclude list, or its own entry removed — W × H
  recomputes live. A page excluded by a range or by a bare scan number
  covering several pages is not taken out from the plot (the dialog says which
  entry covers it); edit the list. Right-click → the dialog closes and the
  page opens in the debug viewer (`ExportTab.inspect_page_requested` →
  `MainWindow._open_debug_viewer`, #233); the hover miniature lists both
  actions. See
  [export.md](./export.md#match-page-size-225).
- **Markdown** — `_export_markdown` → `write_markdown` (see
  [markdown_export.md](./markdown_export.md)). Card is disabled until OCR data
  exists (`set_markdown_available`).
- **OCR textpack** — `_export_textpack` → `write_textpack` (see
  [export.md](./export.md#ocr-textpack)): the searchable PDF, its Markdown page
  by page and the raw OCR response in one archive for a library. Disabled until
  OCR data exists, like Markdown (`set_markdown_available` gates both cards).
- **Slim Aglaïa project** — `_export_slim_project` → `slim_export`, a pruned
  *copy* of the project DB (raw captures + chosen pages + their OCR only).
- **One card per destination** (`refresh_destinations`, key `send:<slug>`): an
  installed export plugin is an export like any other. Its card carries an
  *Export as* picker when it accepts more than one of the formats Aglaïa
  writes. See [destinations.md](./destinations.md).

A card that writes a file prompts for a name with
`QFileDialog.getSaveFileName` (defaulting to the workspace dir + an
engine/DPI-tagged filename) and reveals the written file on success
(`_reveal_in_finder`). A **destination** card prompts for nothing: the export
goes to a private staging directory and is handed to the plugin, because the
file is a courier, not a deliverable.

**Every send is logged, not just toasted.** A destination export writes the
file name and size to the Log tab when the send starts, and the plugin's own
outcome — message, URL, and whatever detail it returned — when it ends
(`error` level when the send failed). A toast lasts four seconds; a transfer
to someone else's machine is worth keeping.

**A PDF export can fail, and says so.** With the OCR-layer toggle on,
`create_pdf_from_db` raises `OcrLayerError` and deletes the file when the text
layer cannot be written (#149); the status bar carries the message, naming the
pages that got no text. A page with no OCR run is not a failure.

## Capture DPI

`effective_dpi()` is `_dpi_base × zoom`, and `_dpi_base` is unset until
someone calibrates — so it falls back to `input_dpi`. The DPI is
per-session and distance-dependent, not a camera intrinsic: moving the rig
changes it, and nothing on screen insists.

That default is expensive and silent. At 100 dpi `dpi_normalize_output` still
takes every page to 300, so the output is upsampled 3× from resolution that
was never captured — large files, soft text, worse OCR — and by the time the
export looks wrong the rig has moved and the pages have to be shot again.

So `prompt_dpi_if_uncalibrated()` opens the DPI dialog when a camera becomes
live with no DPI set, on both paths (launched with `--camera-id`, and Activate
capture). Once per activation; closing it proceeds with the default, because
this is a reminder and not a gate. `_deactivate_capture_clicked` re-arms it —
the next camera may be at a different distance (#174).

That fallback is the **last DPI the user set**, not a bare 100 (#208). Every
`_apply_dpi()` (card, measure-a-distance, typed value) stores the value in the
app-data config DB under `input_dpi`,
and `app.py` seeds `options.general.input_dpi` from it when the session was
given no DPI (`--input-dpi` or the start window win). The rig often has not
moved, so the old value is the best guess; but it was not measured in this
session, so the readout keeps its "(uncalibrated)" flag and the reminder above
still opens. With nothing stored it is 100, as before.

## Fixing a PDF's input DPI

A PDF is imported by **rendering** each page (`enqueue_pdf_files` →
`render_page`), so the density is baked into the pixels at import. The
Fix-input-DPI table therefore cannot work by relabelling: a page rendered at
72 dpi holds 72 dpi worth of detail, and calling it 350 only changes which way
`DPIfixer` resamples. A 350 dpi PDF registered at 72 kept producing an export
several times the size of the source even after the number was corrected
(#173).

`_on_apply` now calls `ImportHelpers.rerender_pdf_sources` before the rerun:
for a scan whose `source = 'pdf'`, the page is rendered again from
`scans.source_ref` (`<file>#<page>`) at the new DPI and the root image is
replaced, with the old render pruned when nothing else holds it. A capture or
an imported image is deliberately untouched — those pixels ARE the original,
and relabelling is the whole fix. A source file that has moved is named in the
Log tab and counted in a dialog, because its number changed and its pixels did
not.

**Scanned PDFs (#217).** A page that carries a scan (an image covering at
least half its box) keeps its native pixels: the new number is the true DPI of
that image, so the page renders again at its native box density, is stamped
with the new DPI, and `scans.source_scale` becomes `dpi ÷ native density`. A
page with no scan renders at box density `dpi ÷ k` with the stored `k` (NULL =
1: born-digital, as before).

## Importing a PDF: the scale model

A scanned PDF places each page image in a page box whose size often comes from
a producer default (72 or 96 points per pixel) when the scanner wrote none, so
the box says nothing physical: a 3 000 px scan becomes a 104 cm page.
`aglaia/workers/pdf_extract.py` therefore separates three things (#217):

- **native image** — per page, the largest image object (`native_image`, from
  pypdfium2 page objects: pixel size ÷ displayed size from the object's quad
  points gives the native box density `n_box`). A page with no image covering
  half its box is **born-digital**: its box is real and it renders at the
  requested density, exactly as before.
- **true DPI** `D` of the native image, per file (`decide_pdf_dpi`): given by
  the user (`--input-dpi N`), estimated from the text x-height (below), or read
  from the box. `k = D ÷ n_box`.
- **render**: each page at its native box density (every native pixel, no
  up-sampling), stamped `k × n_box` = `D`; `k` is stored per scan
  (`scans.source_scale`).

A box is **suspicious** when its native density is 72 or 96 (±1) or the page
it implies is under 7 cm or over 45 cm; a suspicious box with nothing given is
estimated, any other box trusted. `enqueue_pdf_files(pdf_dpi=…, auto_dpi=…)`
takes the per-file measurements (`StartupChoice.pdf_dpi`); the headless
commands print one line per PDF (see [cli.md](cli.md#scanned-pdfs-the-input-dpi)).

## Plain names for blocks and pipelines (#337)

The GUI shows a processing block by its display name — `SkewFinder` is
"Straighten" — with a one-line description. Both are declared on the processor
class (`LABEL`, `SUMMARY`, see [processors.md](processors.md)) and translated
in `aglaia/gui/step_names.py`, the only place that turns a technical name into
a shown one. The technical name stays in the tooltip, and is what pipeline
files, projects, logs and the CLI use.

| Block | Shown as | | Block | Shown as |
|---|---|---|---|---|
| `DPIfixer` | Set resolution | | `PageRectifier` | Flatten page |
| `SkewFinder` | Straighten | | `TrapezoidalCorrection` | Correct perspective |
| `PageDetector` | Find pages | | `PageDewarper` | Uncurl page |
| `Binarizer` | Black & white | | `MarginSetter` | Set margins |
| Replay | Sharp final image | | | |

A step the user renamed keeps that name, with its block's name on the right. A
step whose name comes from a shipped pipeline (`pages_deskew`) shows the
block's name.

The New-project page (`ModePicker.py`) lists the modes of
`aglaia/app_data/modes.py`; a mode with `more=True` is behind "More…". A card
says when the user's changed copy has a newer shipped version (#368). New
texts: run `scripts/i18n_extract.sh`, translate, then
`scripts/i18n_compile.sh`.

## Measuring a scanned PDF in the New-project page

Dropping PDFs in the New-project page (`StartupWindow._on_files_changed`)
runs `analyse_pdf` on each; the **scanned** ones open the measuring step,
`aglaia/gui/PdfDpiDialog.py` (#218). Born-digital PDFs skip it — their box is
real — and so do images, which keep the "Input DPI (images only)" spin.

The dialog sets the true DPI `D` of each file's page images, one value per
file, with **Same resolution for all files** (on by default) when several are
dropped. Three tabs:

- **Manual** — type the DPI; prefilled with the box value.
- **On-screen line** — a page at fit-to-view on `CalibrationDialogs._LineMeasureLabel`,
  with Previous / Next. It opens on the page the automatic estimate starts
  from (`pdf_dpi.first_qualifying_page`: the middle page, or the nearest one
  with a full text block). The user clicks two points on a known length and
  types it in mm; `line_dpi` divides the drawn length by the preview scale
  (preview px per native px), so `D = px_native / (mm / 25.4)` whatever the
  zoom and the page.
- **Automatic** — the x-height estimate with its confidence; the tab selected
  when the box is suspicious.

Below the tabs the dialog shows the resulting DPI, the page size it implies in
cm, and the box value it replaces. **OK** stores the values in
`StartupChoice.pdf_dpi` (str(path) → D), which `app.py` hands to
`enqueue_pdf_files(pdf_dpi=…)`. **Cancel** keeps the files and the box value
(also written to `pdf_dpi`, so nothing is estimated behind the user's back),
and the page shows a warning with a **Measure…** button to reopen the step.

## Estimating a scanned PDF's DPI

`aglaia/workers/pdf_dpi.py` guesses the true density of a scanned page from
its pixels alone, for PDFs whose page box is a producer default (#219).
It binarizes the page, takes connected components, and reads the dominant
lowercase **x-height** as the mode of their heights on a log histogram; specks
and tall components are rejected by their ratio to that mode, never by an
absolute size (which would assume the DPI being estimated). Body text is
assumed to be **11 pt with a 0.47 em x-height**, so
`D = xh_px / (0.47 × 11 / 72)`.

Pages are taken from the **middle of the book outward** (m, m+1, m−1, …): a
page counts only if its text zone — the bounding box of the x-height-band
components — covers at least half of it, so plates, blanks and chapter
openings are skipped. The estimate is the median over up to 5 qualifying pages
(at most 15 examined), with a 0–1 confidence that falls with the spread across
pages and with few components; `None` when no page qualifies. Expect **±20 %**
on real books: enough to replace a 72 or 96 dpi default, not a calibration.

## Opening a project from the Finder

macOS does not pass a double-clicked document in argv; it sends a
`QFileOpenEvent`. `_FileOpenFilter` (in `aglaia/app.py:_qt_app`) catches it and
stashes the path in the `aglaia_open_file` app property, which the launcher
loop reads on each turn.

Timing is the whole problem. `application:openFile:` arrives after
`applicationDidFinishLaunching` — once an event loop is already turning — and
by then the launcher has usually shown `StartupWindow`, whose `exec()` is a
modal loop of its own. Setting a property reaches nobody inside it, and
cancelling the dialog used to `return 0` and throw the path away: the user
double-clicked a project and got the picker (#168).

So the filter calls `app.dismiss_launcher()`, which `reject()`s a visible
`StartupWindow`. The loop treats a rejected dialog with a pending
`aglaia_open_file` as "go round again", not as a quit. Three cases, one
mechanism:

| when the event lands | what happens |
|---|---|
| before the dialog | the existing `processEvents()` drain picks it up |
| while the dialog is up | the dialog is rejected, the loop reopens on the file |
| with a project window open | `aglaia_restart="reopen"`, so the chain stops first |

## Notice of a newer version

One line, "Aglaïa X is available", on the startup screen and at the right of the
status bar (`aglaia/gui/UpdateNotice.py`). There is no popup and no automatic
installation. The × hides it until the next version.

The check is in `aglaia/update_check.py`, without Qt. `launch_gui` starts it two
seconds after launch, in a daemon thread, so that neither the window nor the exit
waits for the server; the widgets only read what is stored, and a signal tells
them when it changed. Only the GUI may import the module: `run`, `ocr` and
`server` never check. "Report a bug" uses the same check, and also counts a
version whose notice was hidden.

- **Once a day**, across restarts. A failed check counts, so an offline computer
  does not try at each start, and it does not erase a version already known.
- **What is sent**: the User-Agent `Aglaia/1.0.1 (macOS 15.2; arm64)`, that is
  the app version, the system and its version (the kernel's on Linux), and the
  processor type. The website also records the country.
- **What is accepted**: a plain `1.2.3` version. A pre-release is never
  announced; a pre-release build hears about the final version. The page that
  opens is a constant, never an address from the answer.
- **Off**: Settings → About → "Look for a new version once a day". No request is
  made then, not even by "Report a bug".

What a click does depends on `install_kind()`:

| Install | How it is recognised | Click |
|---|---|---|
| DMG, Windows installer, AppImage | packaged app | opens the download page |
| Homebrew cask | the link to this `.app` that Homebrew keeps in `Caskroom/aglaia` | copies `brew upgrade --cask aglaia` |
| Homebrew formula | runs from `Cellar/aglaia-cli` | copies `brew upgrade aglaia-cli` |
| `uv tool`, pipx | `uv-receipt.toml`, `pipx_metadata.json` | copies their upgrade command |
| pip | none of the others | copies `pip install --upgrade aglaia` |
| source checkout, or pip from git or a folder | `pyproject.toml`, `direct_url.json` | no check and no notice |

The cask and the DMG hold the same `.app`. With Homebrew in a folder other than
`/opt/homebrew`, `/usr/local` or `$HOMEBREW_PREFIX`, the link is not found and
the notice opens the download page.

## Menu bar

`MainWindow._build_menu_bar` populates `self.menuBar()`. Qt places it natively
per platform — the global top-of-screen bar on macOS, an in-window bar on
Windows/Linux — so the same code serves all three; the `QAction.MenuRole` hints
(Preferences/Quit/About) only matter on macOS and are harmless no-ops elsewhere.

- **File** — New / Open (round-trip through the launcher via
  `_confirm_then_restart`), **Slim-down current project…**, Close Project.
- **View** — Show Downloader, Close Tab, and the Table/Grid/Gallery selector.
- **Help** — Documentation, Report a Bug…, **About Aglaïa**.

**Slim-down current project** (`_on_slim_down_in_place`) is the *in-place*
sibling of the slim export: it confirms (intermediate states are dropped but
regenerable since originals are kept), then closes the project and arms an
`aglaia_restart="reopen"` round-trip. `main()` runs `slim_in_place` on the now-
free DB file (the chain has stopped) and reopens the same path — so the view
rebuilds against the slimmed project. Both paths share
`slim_export._prune_to_slim`.

**About Aglaïa** (`_open_about`, also reachable from the Settings tab's About
card) shows `AboutDialog` — a generated HTML page (`build_about_html`: version,
runtime stack, links, license) rendered in a `QTextBrowser` with links opened in
the system browser.
