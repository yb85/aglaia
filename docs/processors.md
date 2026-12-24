# Processors

All processors live in `aglaia/processors/`. Each has:

- A `*Option` dataclass extending `AbstractProcessorOption` (`aglaia/processors/abstraction.py`).
- A class extending `AbstractImageProcessor`.

## Processor contract (`AbstractImageProcessor`)

| Member | Required | Purpose |
|---|---|---|
| `LABEL: str` | recommended | Display name, a short verb phrase ("Straighten"). Empty → the GUI shows the class name. Pipeline files, logs and the CLI always use the class name. |
| `SUMMARY: str` | yes (UI-exposed) | One plain sentence for a newcomer, shown under the name and in the add-step menu. |
| `OPTIONS: dict[str, ParamSpec]` | yes (UI-exposed) | Option specs; the registry's discovery gate. |
| `MAIN_OPTIONS: dict[str, str]` | recommended | The few options most users need, `{option: plain name}`, best first: 1 to 4, never more than 8 visible at once (`visible_when` hides the others). The step cards of the project window show and edit these, and the pipeline editor shows them first. Empty → the first four options that are not `advanced`, under their technical names. Mark the names with `QT_TRANSLATE_NOOP("ProcessingBlock", …)`. |
| `REPLAY_TRAIT: ReplayTrait` | for replayable steps | `COORDINATE` / `PIXEL_VALUE` / `ROI` — drives the replay engine (see [pipeline.md](pipeline.md) → Replay pass). Also gates **per-page disable**: only COORDINATE/PIXEL_VALUE steps are toggleable; ROI / branch-emitting steps (e.g. PageDetector) are locked because skipping them would restructure the branch tree. A disabled step is bypassed with a passthrough node (see [storage.md](storage.md#per-page-processor-disable-step_overrides)). Also picks the step's colour band in the debug strip. |
| `process(buffer) -> ImageBuffer \| list[ImageBuffer] \| None` | yes | The transform. Mutate `buffer` and return it; return a list (or set `buffer.children`) to branch; return `None` to stop the branch. |
| `replay(buffer)` | no | End-of-chain reconstruction. Default re-runs `process()`; geometric processors stamp `replay_kind`/`replay_params` so the engine fuses their warp instead. |
| `OPTION_CLASS` | no | Explicit options dataclass; default is synthesised from `OPTIONS`. |
| `REGISTRY_NAME` | no | Registry key; default is the class name. |
| `summary(meta) -> str` (classmethod) | no | One-line outcome of the step read from its output meta (`fallback: too few spans`, `edges=… baselines=…`). The op-log prints it after the `(W×H@DPI)` size chain; the default (empty) leaves the line at the size chain plus the instance's `last_stats`. The debug view draws it as a caption coloured by the step's `status` (not amber by default), translating the shared vocabulary (`fallback: …`, `failed`, `OOB forced`, `keystone failed…`). No host table: a plugin's line is as rich as it chooses. |
| `EDITABLE: dict[str, MetaKind]` | no | Manual-override fields this step owns in the debug view (`{"roi": POLYGON}`, `{"quad": POLYGON}`, `{"skew_deg": SCALAR}`, a plugin's `{"erase": POLYGONS}`). The kind picks the editor; the geometry comes from the pane's `geom` under the same name; "Clear override" drops these fields (and their frames). See [gui.md](gui.md#debug-view--per-page-editor-debugviewertab). |
| `render_debug(img, parent, meta, siblings=None)` (classmethod) | no | The debug view's panes for a stored node: `[{"url", "label", "geom"}]`. Default: the function registered with `plugin_api.register_debug_renderer` for this class, else the plain output. The built-ins delegate to `storage/debug_renderers.py`. A registered function wins over a class's own override (plugin renderers first), so a plugin can redraw a built-in step. |
| `PROVIDES_META` / `REQUIRES_META` / `OPTIONAL_META` | no | Sets of `meta` keys, each declared in `aglaia/meta_schema.py` (which gives its kind): what the step may stamp on its output, what it cannot work without, and what it reads when present. `Initializer.create_processing_chain` refuses a chain where a `REQUIRES_META` key is not in an **earlier** step's `PROVIDES_META` (`UnmetMetaRequirementError`, a `MissingProcessorError`, raised before the run). Meta is a cache: a step that can compute a value or fall back without it lists it as OPTIONAL, not REQUIRED. The host plumbing (`replay_*`, `status`, `manual*`) and private `_keys` are not declared. A dict counts as its keys, so the old documentary `{key: meaning}` form still works. `tests/processors/test_processor_protocol.py` scans each built-in's source: writes ⊆ PROVIDES, reads ⊆ REQUIRES ∪ OPTIONAL ∪ PROVIDES. |

The chain calls `run(buffer)`, which wraps `process()`, enforces the
output-format contract (`ImageBuffer`, list, or `None`) and, for a COORDINATE
step, carries the coordinate meta (below). `__init_subclass__`
validates the contract at import (warns on a missing `SUMMARY`, or `OPTIONS`
keys with no matching option field).

### Coordinate meta is carried by the base class (#139)

A COORDINATE step moves pixels, so every coordinate-kind meta key — `roi`,
`erase`, and any key declared later in `aglaia/meta_schema.py` (or by a
plugin's `declare_meta`) with a geometric kind — must move with them.
(`parent_crop_xywh` is in the parent's frame, not the page's: it is OPAQUE
and rides through unchanged.) **The processor does not do it.** `run()`
snapshots the input's meta and size; after `process()` it asks the class for
`forward_transform(params, in_wh, out_wh)` and moves each such key through it
(`meta_schema.carry_geometric`):

- `params` is the `replay_params` the call stamped. The default
  `forward_transform` is `replay_transform(params, in_wh)` — the **same**
  geometry the replay engine fuses, so forward and replay cannot disagree. An
  `AffineTransform` maps the points; a `SampleMapTransform` (dewarp)
  rasterises each polygon through its sampling grid (decimated:
  `make_coarse_map`) and reads it back. `RECT_XYWH` / `POINTS` cannot survive
  a nonlinear map and are dropped.
- No fresh `replay_params` (a no-op: DPI already in range, a skew under
  `min_angle`, a keystone passthrough) → no warp; keys carried unchanged.
  `PageDewarper` overrides `forward_transform` for its one passthrough that
  still moves pixels — the padded fallback — as a translation by the pad.
- A key the processor **writes** (absent from the input, or replaced by a new
  value) is its own, in the output frame, and is never carried over — e.g.
  SkewFinder's rotated full-frame `roi` when none came in. An empty input
  value (`roi: None` / `[]`) is not a coordinate and is not carried either.
- A geometric **record** (`RECORD_GEOM`: `column_quad`, `line_boxes`, `H`,
  `page_nums`) describes one step's geometry in that step's frame. It is
  never carried through a warp: a fresh buffer does not inherit it, and a
  buffer warped in place drops it (#216). A record the step writes is kept.
- If `forward_transform` (or the dewarp's `polygon_mapper`) raises — a plugin
  with a buggy `replay_transform` — the step does not fail: the error is
  logged once per step and the input's coordinate keys are dropped.
- A processor returning a **fresh** buffer (TrapezoidalCorrection) also gets
  the input's other declared keys the output lacks (`page_side`, `blank_page`,
  …) — what its `_CARRIED_META` allow-list did by hand. Geometric records
  (`column_quad`, `H`, …) and undeclared keys are not inherited.

ROI-trait steps (PageDetector, MarginSetter) crop and branch and are not
carried by this mechanism.

### Common option fields

`AbstractProcessorOption` contributes only plumbing fields every processor
inherits: `debug` (bool), `debug_dir` (str?), `timeout_s` (float). They are
hidden from the parameter descriptions.

## DPIfixer (`aglaia/processors/DPIfixer.py`)

Clamp `ImageBuffer.dpi` into `[min_dpi, max_dpi]` via `cv2.resize`. `INTER_CUBIC` for upsampling, `INTER_AREA` for downsampling. Updates `meta["roi"]` (point coords scaled). No-op if change <1 dpi.

```yaml
options:
  min_dpi: 100
  max_dpi: 300
```

Use it both as **input clamp** (early) and **normalize** (e.g. force exactly 300dpi by setting both bounds equal).

## SkewFinder (`aglaia/processors/SkewFinder.py`)

Estimates the skew, then rotates. Two estimators, chosen by `method`.

### `method: lines` (default, #184)

Built for a camera capture where the book is a small, low-contrast part of a
cluttered frame (a table, hands, a remote, a sun patch). On book B,
five scans needed a hand-set angle before `PageDetector` split them; the Postl
estimate returned +0.2°/+0.3° on four of them whatever the page did. With
`lines`, every spread of the seven test scans splits into its two pages
without a hand-set angle. (The hand-set angles were eyeballed, just enough for
the split: they bound the estimate within 1°, they are not ground truth.)

1. **Book outline.** Otsu at 1/8 scale; the largest bright region is the book.
   Its box is the crop, and its minimum-area rectangle gives an *outline angle*.
   A region under 10 % of the frame is no book; a box over 90 % of it is a page
   already cropped, whose outline is the frame — both keep the whole frame and
   give no outline angle.
2. **Text mask.** A morphological black-hat on the crop, scaled to 1000 px
   high: strokes darker than their surroundings, whatever the lighting.
3. **Line fit.** Glyphs closed into line blobs; a line fitted through each
   blob; the length-weighted median angle. Trusted with at least 8 lines whose
   middle half agrees within 1.5°.
4. **Fallback**, when the lines are not trusted: the outline angle, then Postl.

`meta["skew_method"]` records which one gave the angle. On an undewarped page
whose lines curve, the lines disagree and Postl answers — as it did before.

A spread is not flat: the two pages of an open book differ by up to ~1° (the
curved one reads lower). The capture deskew only has to be good enough for the
split; `pages_deskew` corrects each page after it.

### `method: postl`

Projection profile over the whole frame:

1. Downscale to 400 px tall, then binarize (Otsu) — estimation only.
2. Coarse search: ±`max_angle` in 0.25° steps. Score = `sum(diff(row_sums)^2)`
   on a sheared copy (rows align when the angle matches). The shear is
   nearest-neighbour: a bilinear one blurred the rows at every angle but 0°,
   and Postl returned exactly 0.00 on pages that were not straight (#184).
3. Fine search: ±0.25° around the best angle in `accuracy` steps.

The coarse step was 1°: wider than the score peak (~0.2–0.3° at 400 px), so the
grid landed off the peak and the refinement settled on noise (#184).

### Rotation

If `apply_rotation` and `|angle| ≥ min_angle`, rotate via `cv2.warpAffine`.
Border value = white for color, configurable via `k_cluster`.

Stored as `meta["skew"]`. `meta["roi"]` polygon is transformed by the same matrix.

```yaml
options:
  max_angle: 30.0      # Search range in degrees
  min_angle: 0.1       # Minimum angle to actually apply rotation
  accuracy: 0.1        # Fine-search step
  apply_rotation: true
  k_cluster: 0         # 0 = white background. >1 = k-means cluster count for bg color detection
  method: lines        # lines (book outline + text lines) | postl (projection profile)
```

`estimate_skew(image)` is a module-level helper used by `ImageBuffer.deskew`.

## LayoutBackend (text detection)

`aglaia/processors/layout_backends/` — pluggable abstraction picked via the `backend:` YAML option on `PageDetector`.

| Backend | Model | GPU |
|---|---|---|
| `apple_vision` | macOS Vision framework | Neural Engine / GPU automatic |
| `east` | `frozen_east_text_detection.pb` (~95 MB) in `./model/` or `./models/` | CUDA via `cv2.dnn` if OpenCV is CUDA-built |
| `dbnet` | PP-OCR det ONNX (v3/v4/v5) in `./model/` or `./models/` | same as above |
| `heuristic` | none | CPU only |
| `auto` | dbnet → apple_vision (macOS only) → east. Raises an error if no model is installed (no heuristic fallback). | inherits |

Each backend reports `uses_gpu`. The chain stamps `meta['gpu'] = True` on every node produced by a GPU-backed processor; the web UI then renders a 🚀 next to the step in the per-scan timing bar.

## PageDetector (`aglaia/processors/PageDetector.py`)

Apple Vision text detection → merge overlapping x-spans → optional reduce-to-N → emit child buffers.

![PageDetector splitting a two-page spread into its left (A) and right (B) pages, each with its ROI.](figures/layout_example.jpg)

1. Optionally downscale to `processing_dpi` for detection (defaults to no downscale).
2. The configured `LayoutBackend` (`auto` → `apple_vision` on macOS) `.detect(img)` returns bounding boxes. **DBnet resizes once more**, to `target_size` on the long side. `0` (auto, default) keeps the `processing_dpi` image as it is, clamped into [960, 1920] px. The old fixed 960 halved a 1920 px frame at 100 dpi to about 50 dpi, where a corner page number's text kernel measures 2–15 px² and falls under the backend's `min_area_px` (16): 1 folio in 13 survived on the test pages, 13 in 13 at the frame's own size, with no new noise (specks stay under 16 px²). The network is not monotonic in scale, though: at the higher size it stops firing on some short, sparse lines it sees at 960 (a centred "- 5 -" folio scores ~1e-9 at 1600 px against 1.0 at 960). So when the input is above 960 a second pass runs at 960 and adds each of its boxes that touches none of the high-resolution ones. The 960 pass runs first, because it also says where to look: the high-resolution pass then covers only the **text window** (`text_window`), the bounds of the 960 boxes plus 1/24 of the long side (20 mm at 100 dpi), which is about 55 % of a book capture — the rest is table and blank margin. The furthest folio that only the high-resolution pass finds was 11 mm outside the bounds, on 350 captures. The window opens further where the 960 pass may have missed more than a folio: sideways by 1.5 page widths when the text is one page wide and another page would fit beside it, to the full height when the text is too short for a full page, and to the frame edge, with a second run (`reopen_window`), when the high-resolution pass finds text within a line pitch of a window edge. Cropping moves the output no more than moving the camera by 2 mm does (the network reacts to sub-pixel shifts): page crops by 0.26 mm (median), and no title or folio count goes down. The 960 pass cannot itself shrink: at 736 it misses lines of small print, and with them the window. In auto the high-resolution pass also runs at **0.8 of that size** (`REDUCED_SCALE`) unless the print is small: the median kernel of the 960 pass must stay at least `MIN_KERNEL_PX` thick after the reduction, or the folios of a small-format book start to go. On 489 real captures (950 pages, origin/main before both changes as the reference), 890 folios are kept against 886, all 4220 title lines, and page crops move by 0.33 mm (median). CPU time per capture, one thread on a desktop CPU: 753 ms before, 467 ms with the window, 322 ms with both (167 ms for the old single 960 pass, which lost the folios). An explicit `target_size` is not reduced. The 960 pass runs on a second instance of the network, as cv2.dnn reallocates a net at every change of input shape. Above ~2400 OpenCV's dnn crashes.
3. `xy_cut(boxes)` groups the boxes into columns at vertical whitespace gutters wider than `gutter_min_frac`. The gutter tolerates a stray: on a page with at least `GUTTER_BRIDGE_MIN_BOXES` (20) boxes, a column covered by at most `GUTTER_BRIDGE_FRAC` (2 %) of them, and at least one, still counts as whitespace, so one line end crossing the crease no longer fuses the two pages of a spread into one child. A display line (≥ `TALL_BOX_RATIO` × the median height) always occupies its columns, so a title over two columns of one page keeps it whole; a sparse page gets no tolerance; and a box over no covered column at all (a lone heading on the facing page, a folio past the margin) keeps its own run. A tolerated box joins the run holding its centre.
4. Contrast filter (`min_contrast`): drop a group whose ink range — `p95 − p5` of the pixels **under its detection boxes**, relative to the strongest group — falls below the threshold. That is what a bleed-through ghost looks like: pale where its ink is. Measured over the group's whole **bbox** instead, as it was until 2026-09, the metric is a density proxy — a sparse layout is mostly paper, so `p5` lands on paper too and the range collapses however black the ink. It deleted a title page, two chapter openings and two chronology date columns over the 141 spreads of one book, at 0.12–0.35, where the ink measure puts the worst page of that book at 0.68.
5. `smart_merge` folds over-split groups back together, scored by the `merge_*` weights. If `max_pages > 0` and the count still exceeds it, the `over_cap` strategy reduces the surplus: `"merge"` folds the best-scoring pair together (default), while `"discard"` drops the smallest page. Single-page modes (`sheet`, `book_flat_x1`) use `over_cap: discard` so marginal text bleeding in from a facing page is thrown away rather than merged into the kept page. Genuine over-splits scoring ≥ `merge_threshold` always merge regardless of strategy.
6. Tighten each page horizontally (`tighten_x`): walk in from each extreme and stop at the first step below 10% of the page width, so a cable, a hand or the edge of a cup is dropped. **On a two-page spread the spine side stands down** — it is bounded by the crease instead, taken as the midpoint of the gutter between the two page rects. The gap test cannot tell an intruder from a legitimate element that stands alone, and it was eating text: a lone date in a chronology column, and the two longest lines of a short ragged block (#86). An intruder comes from outside the book, never from the gutter, so the side is the discriminator. Single-page captures have no crease and keep the test on both sides. **Display lines always extend the bounds** (`tall_lines`: a box at least `TALL_BOX_RATIO` = 1.4 × the median box height *and* at least twice as wide as tall). A title wider than the body column stands a large step out on both sides, exactly like an intruder, and the walk cut its first and last letters (21 % of a chapter title's ink on one test page). Such a line widens the bounds the gap test decides, after the walk; a finger is as tall but never line-shaped, so it is still trimmed. Display lines stay *in* the walk: a title narrower than the long line below it is the step that joins that line to the rest, and taking it out of the walk left the line alone past the gap and cut its first letters. **On a title page** (at most `CENTRED_MAX_BOXES` = 20 boxes) every line is a display line and none is taller than the median, so the lines centred on the page's axis — the median box centre, within `CENTRED_TOL` = 3 % of the page width — widen the bounds the same way (`centred_lines`); an intruder comes from the side, off the axis. On 306 random pages this kept two more title lines whole and added nothing else.
7. Extend each page vertically into a `margin_mm` band to pick up a running head above or a page number below the body rect. Then look for a **page number the detector has no box for** (`stray_folios`). Detectors look for lines of text, and one or two isolated digits are hardly a line: some get no box at all, at any input size, with DBnet or Apple Vision. So this step reads the pixels, and is the same for every backend. It searches from 15 mm inside the text to 34 mm above and below it, and 10 mm to each side but never across the gutter, for a cluster of ink that is 1.9–4.5 mm tall and at most 14 mm wide, at least 40 % as contrasted as the page's own print (show-through is paler), surrounded by 2 mm of even paper (a finger, a stamp, the spine wedge or the leaf's edge is not even), with even paper between it and the text (a mark on the table has the leaf's edge in between). What it finds joins the ROI after the grouping, so it only ever widens a page and never changes the split; a hand-drawn layout is left alone. It also recovers other lone marks of print: a section number "- 4 -", an index letter. On 3946 real captures (7706 pages) it changed 77 pages, all by real print and none by a finger, show-through or the table; 33 of 34 labelled missing page numbers came back. With the detector's own page-number boxes removed on 300 captures, it found 593 of 621 by itself. It adds 7–10 % to the step's time (about 10 ms per page). Not covered: a page with fewer than 3 boxes, or a number further than 34 mm from the text.
8. For each page, crop the original image with `margin_mm` margin, build a child `ImageBuffer`. Intersect the parent's `meta["roi"]` polygon with the child ROI via `cv2.intersectConvexConvex` and propagate the result.
9. The child ROI — the region the downstream `Binarizer` KEEPS, everything outside it is erased — is the page's text boxes dilated by `roi_margin_mm`. With `roi_hull` (default) that's their **convex hull**; with it off, their axis-aligned bounding rect. Prefer the hull on any capture that isn't shot square-on: a text block photographed at an angle has its corners well outside the printed area, and that is exactly where the fingers holding the book, or the facing page, appear. Dilation is exact — every box is grown by the pad and the corners re-hulled, which is `hull(boxes) ⊕ square(pad)` — so no vertex is under-padded and a sharp corner can't blow up the way a miter offset would. The hull is always a subset of the padded bbox, so turning it on can only tighten the ROI. **DBnet boxes are unclipped first.** A DBnet box is the network's shrunk text *kernel*, short of the glyphs by a margin that grows with their height (a title kernel was 45 px tall for 71 px glyphs), so the constant 2 mm pad clipped the first and last letters of titles. A backend declares `unclip_ratio` (DBnet 1.5, the others 0), and each box grows until its margin is `max(2 mm, D)`, with PaddleOCR's offset `D = area × ratio / perimeter` computed on the kernel's rotated rect (`unclip_kernels`; DBnet reports the rect sizes as `kernel_sizes`). Body text, whose D is under 2 mm, does not move; titles, display lines and large print do. The rotated rect matters: a body line slanted by the page curl has a tall axis-aligned box but a body-thick kernel, and growing those boxes took in the fingers holding the book. These ink boxes feed `tighten_x`, the running-head band and the hull; `xy_cut` and the contrast test keep the raw kernels, because widened boxes bridge narrow gutters and fused two pages. On the test pages, title lines fully kept went 18/24 → 24/24 (worst 0.997 of the title ink inside the ROI) at +0.5 % ROI area on the controls; on 306 random pages the only change was one more title kept whole.
10. Returns `input_buf.children` (list of buffers). The chain re-injects each child into the pipeline starting at the next step and prunes the parent file from output.

```yaml
options:
  margin_mm: 2.0           # crop margin around each page bbox
  roi_margin_mm: 4.0       # ROI padding for the Binarizer; raise if margins clip
  roi_hull: true           # ROI = convex hull of the text boxes (false = bbox)
  max_pages: 2             # 1, 2 or 3
  blank_page: delete       # delete | 1px | match (textless spread page)
  over_cap: merge          # over-cap reduction: merge | discard (drop smallest)
  processing_dpi: 150.0    # null = no downscale
  target_size: 0           # dbnet input long side, px; 0 = auto (processing_dpi image, 960-1920, x0.8 for ordinary print)
  rescale_threshold: 0.01
  merge_threshold: 0.60    # column-merge score cutoff
  merge_gap_weight: 0.4    # gap term weight in the merge score
  merge_width_weight: 0.6  # width-similarity term weight
  merge_gap_norm_cap: 0.15 # cap on the normalized inter-box gap
```

**Blank pages (#196).** A page with no text yields no boxes, so a spread with
a blank verso comes out one page short. `blank_page` decides what happens:
`delete` (default) emits nothing for it; `1px` emits a 1×1 white placeholder,
which keeps the page count at no cost; `match` emits a white page the size of
the detected ones (median width, joint height). Positioning follows the
**largest empty area**: `blank_slots` takes the widest of the gaps left of the
first page, between two pages and right of the last page, centres the blank
there, splits that gap, and repeats until `max_pages`. A gap narrower than
`BLANK_MIN_GAP` (0.75) × the median page width takes nothing, so a cover shot
in the middle of the frame stays a single page. Blanks are sorted in with the
detected pages, so suffixes and `page_side` keep reading order. The child is
white, not a crop of the scan (that paper carries only bleed-through, which the
Binarizer would turn into specks), its ROI is the full image, and it carries
`meta["blank_page"] = True`. The keystone, dewarp and rectify steps pass such a page unchanged. A hand-drawn layout set never gets blanks.
Downstream steps pass a white page through; `MarginSetter` still adds its
margin, so a `1px` page leaves the chain at roughly 1 px + 2 × margin — or at
the fixed page size when that mode is on.

`max_pages` takes **1, 2 or 3** (was 0-8). A pipeline that saved `0` (no cap)
or a value above 3 runs with 3.

The default `auto` backend resolves **dbnet → apple_vision (macOS) → east**. The projection-profile `heuristic` is no longer an `auto` fallback — `auto` raises `LayoutModelUnavailable` if no ML model is installed (download one with `aglaia setup` or the in-app downloader); pick `heuristic` explicitly to use it.

**Hand-drawn layout set (#118).** When `manual_overrides` carries `layouts`
on the scan's TRUNK (`branch_path == ""`) — a list of polygons in
PageDetector's own input coordinates, with `layouts_frame_wh` for provenance —
it REPLACES detection for that page. The bboxes become the pages in the order
given, each polygon becomes its child's ROI verbatim (no text-tightening, no
hull: the user has already said where the page is), and the crop is derived
from the polygon rather than the polygon clamped into the crop. `smart_merge`
and the `max_pages` cap are skipped. It is read *before* the empty-page guard,
so a layout can be added to a page the detector found nothing on, and a layout
deleted by hand is not found again on the next run. A set drawn on a
differently-sized frame is refused and detection resumes, like every other
spatial override. It outranks a per-branch `roi`, which was drawn on a crop
that may no longer be the same shape.

## Erase masks (`aglaia/processors/erase.py`)

`meta["roi"]` names the region to **keep**. `meta["erase"]` names regions to
**drop** — a list of polygons in the coordinates of the buffer carrying them.
It is a general facility, not one plugin's private arrangement: any processor
that can find something the page should not contain (a library stamp, an
owner's inscription, a barcode label, a finger) says so by appending a polygon,
and the `Binarizer` consumes them.

Polygons rather than rasters, because the region has to survive the geometry —
deskew rotates, keystone applies a homography, dewarp remaps a curved sheet,
and the mask must arrive at the binarizer sitting exactly where the stamp is.
`roi` already makes that trip. No processor carries either by hand: both are
coordinate kinds in `aglaia/meta_schema.py`, and the base class moves every
coordinate key through a COORDINATE step's own `replay_transform` after
`process()` (see [Coordinate meta is carried by the base class](#coordinate-meta-is-carried-by-the-base-class-139)).
A processor that writes one in its input frame and returns would leave it at
the old coordinates — which is why it doesn't. `erase.py` keeps
`transform_affine` / `transform_perspective` / `transform_translate` for the
producers (`PageDetector` shifting a parent's masks into a child) and for
replay's inverse composition (`Replay._anchor_erase`).

### Removing a region without leaving a rim

Painting the stamp white before binarizing is the obvious move and it is wrong
twice:

* **A hard white patch is a strong local edge.** Wolf's threshold comes from a
  window's mean and variance; a window straddling the boundary sees a step and
  marks a black ring along it — a spurious blob exactly where the user asked
  for nothing.
* **Wolf is globally sensitive to a dark region.** Its formula uses the image's
  global minimum grey, so a big black stamp shifts thresholds across the whole
  page. Removing it before binarizing *is* a statistics exclusion — which is
  why "exclude from the statistics" and "paint it out" are two halves of one
  operation, not two competing options.

So the forward pass (`fill_with_paper`) fills each region with the **paper
level measured from a ring just outside it** — not white, and not one value
for the page. The `Binarizer` once had a global bg-fill for the ROI and gave
it up (`"interior lighting gradients still produce ink rings"` —
`_fill_outside_roi_with_bg`, now dead code); the lesson is that one paper level
cannot serve a page that is brighter at one edge, and a fill that does not
match its surroundings *is* the step it was meant to remove. Locally, the ring
value is the paper. The fill extends a halo of at least half a Wolf window
outside the polygon, so a window centred on the edge sees only paper on the
erased side.

After binarizing, `whiten` fills the polygon pure white with `LINE_8` — never
`LINE_AA`, since an anti-aliased edge is a row of mid-greys and a mid-grey
beside a threshold is a black pixel — grown by `erase_grow` (default 2, the
mirror of `roi_shrink`) to take any surviving rim with it.

### In replay

Replay carries a keep-mask through every geometric step and binarises once at
the end with `wolf_masked`, which already skips masked-out pixels when
computing its local statistics and whitens them afterwards. That is exactly
what an erase region needs, and it is *better* than the forward pass's fill: a
true exclusion rather than a substitution approximating one. So in replay an
erase region is not painted at all — the producing processor subtracts it from
the keep-mask (`erase.punch`) at the point in the chain where it was found, and
it rides the geometry to the final binarize for free.

The forward binarize stamps `erase` into `replay_params` as **provenance
only**. Those coordinates are in its own input frame; replay binarises a
differently-sized fused composite, so applying them there would erase the wrong
part of the page.

### Who produces one

`StampRemover` (a registry plugin, `processors/stamp-remover`) is the first
producer: it matches a library stamp by SIFT against a user-built library and
appends the matched exclusion polygon. It changes **no pixels** — it finds, and
the host removes. That split is why the plugin is small and why the removal is
correct in replay as well as in the forward pass.

Placement matters and is not a suggestion: an erase producer belongs right
after the layout split, before any geometric step. Replay folds erase regions
into its keep-mask **at the anchor**, so a producer sitting after a warp has
polygons in the wrong frame by then; `_anchor_erase` checks the frame and skips
with a note rather than erasing the wrong pixels — meaning a badly-placed
producer works in the forward pass and quietly does nothing on replay.

## Binarizer (`aglaia/processors/Binarizer.py`)

![Local adaptive binarization: an unevenly-lit page (left) becomes clean black-on-white text (right), the shadow gradient removed.](figures/binarize_example.jpg)

Local adaptive thresholds (Wolf/Sauvola/…) compute a per-window cutoff, so a
shadow or lighting gradient across the page doesn't swallow text the way a
single global threshold would.

Dispatcher with four modes:

- `NONE` — pass through.
- `GRAY` — convert to grayscale (no thresholding).
- DOXA — any algorithm name from `doxapy.Binarization.Algorithms` (e.g. `WOLF`, `SAUVOLA`, `NIBLACK`, `BERNSEN`, `BHT`, `BRADLEY_ROTH`, `OTSU`). Family-specific params (`window_mm_<family>`, `window_px_<family>`, `k_<family>`) go through `doxapy.Binarization.to_binary(binary, params)`.

```yaml
options:
  method: "wolf++"
  window_mm_wolf: 3.2    # Wolf window in mm; each family has its own window_mm_<family>/k_<family>
  k_wolf: 0.5            # Threshold bias for the wolf family
  roi_shrink: 5          # Erode meta['roi'] mask N×, force out-of-ROI pixels white
  morpho_close: 2        # Morphological close (0–10) after threshold
```

### `wolf` vs `wolf++`

**`wolf`** is doxapy's Wolf over the whole frame, with the page outline wiped
white afterwards.

**`wolf++` is Wolf that understands missing values**, and it is the same
algorithm at both ends of the chain. A pixel inside an erase region — or
outside the page outline — is not thresholded and then painted over: it is
excluded from the local mean and variance *and* from Wolf's global minimum
grey, then written white. `_wolfpp` runs `wolf_masked`; `Binarizer.apply_replay`
runs the same function on the same parameters, and the two agree to the pixel
(`tests/processors/test_erase_masks.py`).

It did not, until #144. The constructor mapped `WOLF++` to `WOLF` for doxapy,
so the forward pass ran **plain Wolf** and the `++` only engaged at replay: a
user who selected `wolf++` got two different algorithms depending on which end
of the chain they looked at. The pre-binarize paper fill existed to paper over
an algorithm that had never been asked to handle the hole — which is why it
grew the region by half a window, and why that halo ate the line of text
beside a stamp (1625 px of real ink, to remove ~25 px of specks).

`wolf++` falls through to plain Wolf when there is nothing to be mask-aware
about — no ROI and no erase — because the answer is then identical and doxapy
is three times faster (7 ms vs 23 ms on a 3 Mpx page).

Non-Wolf methods have no notion of a missing value, so an erase region is
still filled with the paper tone measured around it before thresholding — with
no halo.

ROI masking (`_apply_roi_mask`): pixels outside `meta["roi"]` are forced white
after binarization, with `roi_shrink` erode iterations first. Under `wolf++`
the outline is already excluded from the statistics, so this is a
belt-and-braces wipe rather than the thing that removes the border artefact.

BW inputs are a no-op (pass-through).

## Shared text-scale estimate (`aglaia/processors/text_metrics.py`)

Both `TrapezoidalCorrection` and `PageDewarper` size their line-joining
morphology from the median height of character-like connected components. Each
used to carry its own copy of that estimator; two copies of one estimate drift
apart. Now there is one (`median_char_height`), and the rule is **meta is a
cache, never the only source**: the keystone step writes `char_h_frac`
(dimensionless — median glyph height over the analysis frame height, so it
survives a resample), the dewarper reads it if it is there and computes it
through the same function if it is not. The pipeline works with or without the
keystone step; the two steps agree by construction; the only thing meta buys is
skipping a recomputation. (#143)

## TrapezoidalCorrection (`aglaia/processors/TrapezoidalCorrection.py`)

Keystone (pure perspective) rectification: text-line baselines → vanishing point (RANSAC + TLS) → column quadrilateral → Zhang-He metric aspect recovery → single `cv2.warpPerspective`.

The geometric model — estimator, equations, gates, and how it composes with the dewarp — is written down in the private dev notes (`aglaia-dev/private_docs/algorithms.md` §3).

All detection (binarize, connected components, morphology, span assembly, baselines, quad) runs at `processing_dpi` (default 150 — same convention as PageDewarper/PageDetector); the 4 quad corners scale back exactly and only the final warp touches the full-res buffer. Stamps `replay_kind: "perspective"` with the full 3×3 homography for the replay pass.

![TrapezoidalCorrection: text-line baselines and the fitted column quadrilateral on a page before keystone rectification.](figures/trap_example.jpg)

A **manual column quad** (`manual_overrides.quad`, M9) replaces the whole detection: the baselines, the vanishing point and the edge clustering are what is being overridden, so none of them runs and the `min_line_count` guard — which exists to protect that detection — does not apply. The four points arrive in the step's input coordinates; a non-convex quad is still refused (it has no valid homography and the warp would fold the page over itself), while the area floor is skipped because the size is the user's call. Both paths land through `_rectify`, so a corrected page differs from an estimated one by its four corners and nothing else.

```yaml
options:
  line_source: connectivity   # connectivity | meta (`line_boxes` from an upstream step — none of the shipped steps writes it, so it falls back to connectivity)
  min_line_count: 4
  processing_dpi: 150.0       # analysis resolution; final warp is full-res
  ransac_trials: 200
  margin_mm: 2.0
  zhang_he_min_skew: 0.05     # skip metric upgrade on near-axis-aligned quads
  zhang_he_principal_point: crop  # crop | frame (#259)
```

**Zhang–He principal point (#259, `zhang_he_principal_point`, default `crop`).**
The metric upgrade solves for the camera with its principal point at the
CROP's centre — on a page cut from a spread, half a page width or more off the
optical axis (median 0.55 page widths over 1,040 corpus pages). `frame` reads
the `principal_point` meta instead: PageDetector stamps the camera frame's
centre into each child, and the resample and rotation steps after it carry it
(a POINTS key). On a synthetic off-axis rectangle the real point recovers the
aspect and focal exactly where the crop centre does not
(`tests/processors/test_dewarp_small_geometric_fixes.py`). On the corpus it
gains nothing: the quads are near-fronto-parallel (median skew ratio 0.022),
so the solve is ill-conditioned with either point — accepted on 25 (crop) vs
21 (frame) of 1,040 pages, per-book spread of the ZH aspect 0.053 vs 0.056,
against 0.040 for the bbox aspect it falls back to. Kept opt-in.

Falls back to passthrough (`Status.REVIEW`) when too few baselines, when the quad fails the convexity/area/aspect-bound (`max_aspect_ratio`) sanity checks, or when the plausibility gate or the text-coverage rule below refuses it.

### Keystone plausibility gate (`keystone_*`, #247)

The side edges of the column quad are where the text lines *end*, and nothing in the fit checks that those ends are aligned. On a centred or ragged layout — title, part-title and copyright pages, poems, tables of contents — it used to find a phantom keystone or a shear and still report success: a part-title page came out squeezed at the top (sides converging −11.5°, top 0.69 × the bottom), a copyright page sheared by 7.8°. The older checks are blind to it: a centred block's baselines stay level, so `max_added_tilt_deg` sees nothing.

The gate judges the **estimated** quad only (a manual quad is the user's call and is never gated). It **refuses** the quad when any of these holds:

| option | default | refuses when |
|---|---|---|
| `keystone_min_full_width` | 3 | fewer lines touch **both** side edges |
| `keystone_min_side_ratio` / `keystone_max_side_ratio` | 0.85 / 1.18 | a top/bottom or left/right side-length ratio falls outside |
| `keystone_max_shear_deg` + `keystone_weak_support_full_width` | 2.5 / 5 | \|mean side-edge tilt\| exceeds 2.5° **and** fewer than 5 full-width lines carry the quad (weak support) |
| `keystone_max_convergence_deg` + `keystone_weak_support_full_width` | 4.0 / 5 | \|left tilt − right tilt\| exceeds 4° on weak support. Many justified lines make a strong convergence a real, strong keystone, which is kept. Corpus: 7 of 7,475 fitted quads exceed 4°; 5 have 3–4 full-width lines, the strongest has 7 |

A refused page passes through unchanged (it is already deskewed; the dewarp handles the rest) with `Status.REVIEW` and `fallback_reason: "implausible keystone: …"`.

**On strong support, shear only flags.** After deskew a camera converges the verticals rather than leaning them together, so a shear is suspect; on weak support it refuses (above). With ≥ 5 full-width lines, though, the shear cases are mostly handheld captures not yet validated by eye, so the quad is **kept** and the page only gets a review reason (`keystone_review: ["shear"]`), and the step's status is REVIEW.

**Review flags (#249).** Both outcomes flag the page: a refusal adds `trap:<check>` for each refusing check, a kept-but-sheared quad adds `trap:shear`, to the page's `review_reasons` (see [imagebuffer.md](imagebuffer.md#review-flags)). The flag never changes the output; the GUI badges the page and `aglaia run` lists it.

`keystone_gate: false` turns the gate off. Whatever the decision, the step meta records it and the measures: `keystone_plausible` (bool), `keystone_refusal` (refusing checks by stable name — `full_width`, `shear`, `convergence`, `side_ratio`, and `text_coverage` from the rule below — empty when kept), `keystone_review` (flag-only checks — `shear` on strong support), `keystone_shear_deg`, `keystone_convergence_deg`, `keystone_tb_ratio`, `keystone_lr_ratio`, plus `n_full_width`. The keys are absent when the gate did not run (gate off, manual quad, or an earlier fallback).

Measured on the Dec 2026 review set: the six good pages (\|shear\| ≤ 1.7°, \|conv\| ≤ 1.2°, ratios 0.92–1.13, ≥ 3 full-width lines) are bit-for-bit unchanged. Refused: a part title (convergence on 4 full-width lines + side ratio), a copyright page (shear 7.8° on 4 full-width lines), a centred contents page, a letter + poem and two index pages (0–2 full-width lines). Flagged but kept: a short handheld crop (shear 3.1° on 5 full-width lines). On the 7,714-page corpus screen about 147 pages (1.9 %) are refused and 37 more flagged for shear.

### Text-coverage rule (`min_text_coverage`, #253)

The estimated quad must hold at least `min_text_coverage` (default 0.7) of the text: each baseline counts the part of its x-extent that lies between the quad's leftmost and rightmost corners. A quad that latched onto one column of a two-column index, or onto a sliver after the edge fit collapsed, leaves half the text beside it; a narrow body column next to short marginalia (dates, line numbers) holds nearly all of it. The test is horizontal only: a running head or a footnote block above or below the quad is not a miss. `0` turns it off; a manual quad is never judged.

It replaces the old `min_column_aspect` test (refuse w/h < 0.5, "column too thin"), which used the column's shape as a proxy for a collapsed fit and so also refused every legitimate narrow column — 123 of the 222 trap fallbacks of the Dec 2026 corpus screen, ~60 consecutive pages of one book. A pipeline that still sets `min_column_aspect` gets the usual unknown-option warning and the key is ignored. The sanity bound `max_aspect_ratio` (w/h within 1/5 … 5) stays.

A refusal goes through the same path as the plausibility gate: the page passes through with `Status.REVIEW`, `text_coverage` is appended to `keystone_refusal` (with `keystone_plausible: false`, even when `keystone_gate` is off), and `fallback_reason` reads `quad misses the text (holds 48% of the line length < 70%)`, after the gate's own `implausible keystone: …` part when both refuse. The measured `text_coverage` is in the step meta whenever an estimated quad reached the check.

Measured on the review set: the narrow-column page D08 is now corrected (cover 1.0; the dewarp's horizontal stretch stays flat — `jx_page` 1.10 → 1.11, thanks to the bounded extrapolation of #252), the index page D06 is still refused (cover 0.48), and G1–G6 and the other D pages are unchanged (cover ≥ 0.95). On the 7,714-page corpus, of the 123 stored "column too thin" fallbacks, 9 are now refused by the plausibility gate anyway, 90 are corrected and 24 are refused by this rule (index columns, quads cut through the text); 9 pages the old rules accepted are newly refused (index halves, copyright pages with a quad through the text).

### Spine-aware estimation (`spine_aware`, default off)

Near the binding the page curls out of plane, so the bottom-most ink sits
progressively lower than the true baseline. That is evidence which is
systematically *wrong*, not merely noisy, and an unweighted fit lets it tilt
the line and drag the vanishing point. Knowing which edge carries the fold —
the `page_side` meta PageDetector stamps on a spread, which survives this step
since 2026-08 — allows three corrections:

1. **Curl-zone down-weighting.** Column weights ramp from a 0.25 floor at the
   fold to 1 outside the innermost 30% of page width. The RANSAC inlier band
   scales with the weight (curl-displaced bottoms fall out more easily),
   candidates score by weight sum, and the refit is weighted least squares.
   Measured on a synthetic line, this cuts the curl-induced baseline tilt by
   **57-69%** across sag strengths of 12-30 px.
2. **Fold-side cluster bandwidth ×2.** Only that edge — its endpoints wobble
   with the curl and would otherwise splinter into clusters below
   `min_support`.
3. **A well-supported tilt disagreement is kept.** With curl-weighted
   baselines both edges are genuine evidence, so a disagreement backed by
   ≥ max(6, half the members) on both sides is real keystone convergence, not
   one side locking onto a slanted minority. When one edge *is* weak, the fold
   side arbitrates (curl corrupts it by construction) rather than member count.

`spine_aware: false` gives the exact side-agnostic behaviour, and the option
is inert on single-page scans (no `page_side` to resolve).

> **Off by default, on the corpus evidence.** It was briefly enabled and then
> reverted. On the 12 fixture pages: mean 0.926 → 0.929 px, median
> 0.879 → 0.897 (worse, ~9× the noise floor), worst page 1.206 → 1.128
> (better). More tellingly the per-page benefit correlates **+0.275** with
> page curl — the *opposite* of the mechanism's premise, with low-curl pages
> gaining (−0.024 mean) and high-curl pages losing (+0.031).
>
> It is kept rather than removed because the two measurements genuinely
> disagree and the direct one is strong: −57 to −69% curl-induced baseline
> tilt on synthetic sag, plus the iOS port's device validation on **handheld**
> captures. The fixture corpus is rig captures — a different curl regime, and
> the most plausible reconciliation, though that is a hypothesis rather than
> something measured here. **Turn it on for handheld or strongly-curled
> material**, where the corpus above says nothing useful either way.

## PageDewarper (`aglaia/processors/PageDewarper.py`)

**Dewarping** removes the curvature + perspective that make a photographed
book page look bowed: near the spine the page curves and tilts, so every text
line bends into a banana shape a single deskew rotation cannot undo.
PageDewarper fits a 3-D *sheet* model to the detected text baselines and
re-projects it flat, recovering straight lines. The chain runs deskew first
(cheap global tilt), then dewarp for the residual curvature.
The model (camera, sheet, objective, solver, output grid, gates) is written
down in the private dev notes (`aglaia-dev/private_docs/algorithms.md` §4–5), with its
known failure modes in §6.

![PageDewarper: the fitted sheet grid over a curved page, used to flatten the baselines.](figures/dewarp_example.jpg)

| | Deskew | Dewarp |
|---|---|---|
| Model | single rotation angle | 3-D cylindrical sheet (cubic + spine curl) |
| Fixes | whole-page tilt | curvature **and** perspective |
| Cost | cheap | optimisation (LM) |
| When | flat sheets, light skew | bound books, curled pages |

Sheet-model dewarping built on the `page-dewarp` library.

### The solver

One solver: Levenberg-Marquardt with analytic Jacobians and a Schur complement
over per-span *arrowhead* blocks (`aglaia/processors/lm_solver.py`), on the CPU.
It needs ~10-60 iterations where the derivative-free Powell solver it replaced
needed 10⁴-10⁵ objective evaluations: 28 s → 0.25 s per page on the test fixture,
at a *better* final objective. The JAX, MLX and Powell solvers, the `backend`
option and the batched GPU solve were removed in #362. An old pipeline that says
`backend: auto` or `lm` loads as before; any other value is ignored with a
warning.

The LM problem is bipartite: 8 (or 10) *global* camera params against S span
heights `y_i` and N per-keypoint abscissae `x_ij`. Points in a span share only
`y_i`, so each local Hessian block is an **arrowhead** matrix eliminated in
O(nᵢ) by Sherman-Morrison; the Schur complement leaves one `n_cam × n_cam`
solve per iteration.

### Camera and objective upgrades

Three findings from the iOS port's on-device debugging (issue #60):

- **`principal_point`** (default on) — fit (cx, cy) alongside the pose, camera
  block 8 → 10. A homography composed with a perspective view of a *curled*
  page is a general projective camera; the centred square-pixel pinhole cannot
  represent it, which is why the fit under-curls near the spine after
  `TrapezoidalCorrection`. Measured on the fixture page: output line curvature
  1.77 → 0.98 px.
- **`spine_weight_boost` / `spine_weight_zone`** (default 4 over the
  spine-side 25%) — the binding-side tail is a least-squares minority, so an
  unweighted fit systematically under-curls there (2-4 px at 300 dpi). Weights
  ramp from `boost` AT the binding to 1 at the far edge of the zone. Needs a
  resolvable binding side (see `binding_side`); off otherwise.
- **`spine_gammas` / `spine_gamma_scale`** — grid search over a
  spine-localized directrix term `z += γ·exp(−|x − x_binding| / s)`, each
  candidate fitted and the best objective kept. γ = 0 (the plain cubic) always
  competes, so the grid can only improve the fit. Only identifiable *with*
  the principal point — under the 8-param camera the composed-camera offset is
  absorbed into curl and masks the basis term. Also fixes horizontal
  compression at the fold: output x-scale comes solely from ∫√(1+z′²)dx, so an
  under-sloped surface under-allocates arc length exactly there. Both signs of
  each γ are tried (the physical curl direction is not fixed across corpora).
- **`spine_search: continuous` (#256, default) — γ and s fitted, kept by
  BIC.** The grid above picked γ by raw objective among seven solves, so any γ
  that lowered the robust cost by ε won: γ ≠ 0 on 54 % of the corpus, 2,345
  of 4,146 picks at the smallest grid value, and the decay was fixed at
  `spine_gamma_scale`·W. Now γ and σ = ln s are two more LM globals
  (`lm_solver.SpineFree`), solved from the plain cubic's optimum with γ
  started at ±0.05 (two solves instead of six), and the spine is kept only if
  it wins by the Bayesian information criterion: its two parameters must buy
  n·ln(c₀/c₁) > 2·ln n on the n keypoint residuals (data costs; priors
  excluded). Priors, in BIC units of the page's own cost: `spine_sign_cost`
  (4) for a γ of 0.05 on the disfavoured side, `spine_s_cost` (1) per unit of
  ln(s/s₀). A fitted |γ| above `spine_gamma_max` (0.1, the old grid edge) is
  refused — a sharper / stronger spine grid was prototyped in the review and
  broke G6 — and so is a decay below 0.04·W. The two solves start from the
  winning curl seed's start, not from the plain optimum (whose basin the
  spine term cannot leave): γ alone with s held at s₀, then γ and s together.
  The stamp keeps the `spine` format (γ, s_x, x₀), so replay and old
  stamps are unchanged. `spine_search: grid` restores the search above; an
  empty `spine_gammas` turns both off.

  *Measured (Dec 2026).* A random 250-page sample of the user corpus, stored
  keystone output, grid → continuous: γ ≠ 0 on 51 % → 14 % of pages, 85 → 19
  picks at |γ| ≤ 0.02, 19 → 0 at the grid edge 0.1; signs +33/−94 →
  +11/−25. Geometry harness: synthetic mean unchanged (0.496 mm;
  curl_strong 0.548 → 0.556, centred 0.666 → 0.653), stamps identical,
  dewarp p50 ~420 → ~360 ms. Review pages: G2 jx 1.19 → 1.14 (α no longer
  railed: −0.62 → −0.44, γ −0.10 → none), G6 1.14 → 1.12 (β off the clip:
  0.50 → 0.18), G3 γ 0.02 → 0.08 with s 0.25·W (jx 1.08, gutter glyph
  ratio 1.07 → 1.06), G4 margins 0.72° → 0.63°, G1 jx 1.06 → 1.07, D12
  unchanged.

  *Sign.* With +z pointing away from the camera, γ > 0 deepens the valley at
  the binding — what a page does — and that is the sign the synthetic pages
  of the geometry harness (exponential lift off the spine, ground truth known)
  fit. `spine_sign: 1` favours it. The Dec 2026 review labelled the other sign
  physical; on its 20-page set the choice changes only D12 (γ > 0 kept with
  `spine_sign: -1`, margins worse) and nothing on G1–G6.
- **Curl initialisation (#250) — deterministic multi-start.** The plain cubic
  is solved from two fixed seeds: flat (curl 0) and *curled toward the spine*
  (`_CURL_SEEDS`, the corpus medians of the solved (α, β) per binding side);
  the lowest robust cost wins (a tie keeps flat), and the γ grid then starts
  from the winning seed — one extra solve per page, not one per γ. Without a
  resolvable binding side only the flat seed runs. A page's result
  depends on the page alone: it replaced a worker-local ring of recent
  same-side fits, whose seed changed with the worker count, the page order and
  a lone reprocess (#211). Measured on the review's 20-page set plus 84
  contiguous pages from two books, in-process: 81/84
  and 17/20 pages give the exact cold-start output, the rest move by < 1 % of
  the objective (G2 α −0.561 → −0.624, the value of the stored warm run);
  dewarp time +1 LM solve (in-process p50 359 → 376 ms, ≈ +5 %).
- **Grid multi-start (#275, `multistart_grid`, default on).** The two seeds
  leave some pages in a basin whose objective is 15–30× a point the manual
  sliders reach (D12; a second page of the same book). After them, the sheet
  is solved with the curl **frozen** at each (α, β) of the candidate
  gallery's grid (`CurlTuner.CANDIDATE_SLOPES`², {−0.1, 0, 0.1}², pose
  re-fitted, ≤ 15 LM iterations each — a screen), the cheapest frozen fit is
  released (one free solve), and it replaces the seeds' fit only if it
  **halves** the objective and the page it implies stays within 0.5–2× the
  keystone's rough page on each side with its **aspect** within 1.25× — the
  output aspect, since the remap height is pinned to the rough page. The
  factor 2 is what keeps good pages as they are: the objective is flat along
  the x-scale, so grid starts end at the seeds' cost with another page width
  (G1: up to 1.9× wider). The spine search then starts from the winning
  start, as for a seed. Weak pages skip it; a hand-set curl never runs it.
  So does a fit that costs less than 4 noise variances a keypoint
  (`_GRID_MIN_COST`; the stuck pages sit above 20): 99 % of 1,009 real pages.

  *Measured (Dec 2026).* D12 objective 1.08e-2 → 3.65e-4 (keypoint
  straightness rms 0.335 → 0.048 mm), the second stuck page 8.18e-3 →
  4.63e-4 (0.250 → 0.053 mm), output aspect within 0.3 % / 2 %. G1–G6:
  bit-identical. Over 400 distinct pages of eight books (every 3rd page of two, every 25th of six), re-solved in-process: only those
  two change. Solve p50 +~50 ms; geometry harness dewarp p50 340 → ~430 ms (noisy box),
  synthetic scores and replay stamps identical.

`binding_side: auto` reads the `page_side` meta the PageDetector stamps on
two-page spreads; single-page scans need it set explicitly or the spine
features stay off for that page. That meta has to *survive* the intervening
steps — `TrapezoidalCorrection` returns a fresh `ImageBuffer` and dropped it
until 2026-08, which silently disabled the spine features **and**
flat_spline's binding-side flip/penalty **and** the per-side curl seed
for every page in the default pipeline. The base class now carries the
input's declared meta onto a fresh buffer (#139), so no allow-list is needed.

**Measured on `book_curved_x2` over the full fixture corpus (`test_athanase`,
`test_augustin`, `test_balthasar` — 6 spreads → 12 pages), mean deviation of
the output text baselines from a straight line:**

| sheet model | solver | mean | worst page | ms/page |
|---|---|---|---|---|
| **cylindrical + spine curl** | **LM, 10-param** | **0.923 px** | **1.194** | 659 |
| cylindrical (γ off) | LM, 10-param | 0.960 px | 1.345 | 236 |
| flat_spline | MLX | 1.679 px | 3.315 | 553 |
| bspline_twist | MLX | 1.648 px | 3.053 | 635 |
| sine_twist | MLX | 1.645 px | 3.051 | 681 |

Measured with `slope_emphasis: 0`; the shipped default of 1 scores 0.926 px,
inside the noise floor (that option changes horizontal scale, which this
vertical metric cannot see — see below).

The cylindrical + spine-curl model wins on **every one of the 12 pages**. Most
of that margin is the LM solver and the principal point (an 8-param Powell fit
of the same model scores 2.04 px); the γ term itself adds a further ~4% on the
mean and ~11% on the worst page, for ~3× the fit time (the grid is 6 extra LM
fits). The twist family never wins on any page.

### Slope-based x decompression (`slope_emphasis`, default 1)

The arc-length grid corrects the **surface-length** term: paper is
inextensible, so sampling uniformly in x stretches text by √(1+z′²) where the
sheet is steep. It does *not* correct **projective foreshortening** — where the
page recedes steeply near the spine the camera sees those glyphs compressed
however the surface is parameterised, and arc length alone gives them no extra
output pixels.

`slope_emphasis` (k) weights the grid measure by `(1 + z′²)^(k/2)`, so steep
regions claim proportionally more output width. z′ is recovered per segment
from the measure itself (`ds/dx = √(1+z′²)`), so it needs no model derivative.
**k = 0 reproduces the arc-length grid exactly** — the path every
already-stamped project replays through — and the value is carried in the
replay stamp so a replayed page is sized like the live one.

**When it matters.** The weight is `(1 + z′²)^(k/2)`, so the effect scales
with the *square* of the sheet slope — negligible on a mildly curled page,
substantial on a strongly curled one. Measured at k = 1 (output width, and the
share of output columns landing in the steepest quarter of page-x):

| max \|z′\| | width k=0 → k=1 | steep-quarter share |
|---|---|---|
| 0.10 | +0.3% | 0.251 → 0.251 |
| 0.25 | +0.5% | 0.252 → 0.253 |
| 0.50 | +1.5% | 0.256 → 0.262 |
| 1.67 | **+16.9%** | 0.318 → **0.403** |

**Default k = 1**, matching the iOS port, where it is device-validated on real
captures. Be clear about what backs that: it is device validation there plus
the maintainer's judgement on his own scans — **not** a local measurement. The
A/B harness scores *baseline straightness*, a vertical property, and this
changes only horizontal scale, so the harness is structurally blind to it. What
the harness can say is that it does not regress: k = 1 over the corpus scores
0.926 px against k = 0's 0.923, at the run-to-run noise floor (~0.002 px, see
`docs/development.md`). The fixture corpus also fits mild curl, where the table
above puts the effect under 1% — so a null result there is what the mechanism
predicts, not evidence either way.

**Is it a stand-in for a short focal? (#255, measured Dec 2026.)** The
review's hypothesis was that the gutter compression this corrects is a symptom
of `focal_length: 1.3` being ≈ 2.7× shorter than the camera's. It is not, in
the post-keystone frame the dewarp sees: with f = 3.7 the gutter glyphs of the
review page G4 stay as narrow (median glyph width gutter / middle third 0.88 at
f = 1.3, 0.89 at 3.7, 0.83 at 3.7 with k = 0), and every good page loses
horizontal uniformity. What the geometry harness (`scripts/geometry_harness.py`,
ground truth in mm) does show is that k = 1 costs accuracy on synthetic curl:
mean 0.496 → 0.484 mm at k = 0 (curl_default 0.400 → 0.349, curl_strong 0.548 →
0.480), with the good pages' glyph ratios unchanged. It also explains the small
loss bounded extrapolation (#252) showed: the tangent continuation keeps the
steep gutter slope past the last line, and k = 1 widens it — at k = 0 the
bounded remap beats the unbounded one (0.484 against 0.488 mm). The default
stays 1 until the maintainer re-judges it on real captures; the measurements
favour retiring it.

Set `slope_emphasis: 0` to recover the exact pre-#70 arc-length geometry.
Projects stamped before this option carry no key and replay at 0 regardless of
the current default — they render exactly as they were fitted.

### Sparse pages: priors scaled to the evidence (#248)

`min_spans` (3) lets a handful of short lines fit an 8-plus-DOF camera and
sheet, and nothing in the objective scales with how much text there is: the γ
grid and `slope_emphasis` add freedom regardless, `cubic_cost` is 0, and only
pitch is regularised (`shear_cost`) — **yaw and roll are free**. On a short
index page or a title page the fit runs away: glyphs magnified ~2×, a column
squeezed to ~60 %, a title arched, all at a remap the OOB gate passes. Yaw, not
curl alone, drives it: a prototype with curl priors only still squeezed D10.

A page is **weak** when it has fewer than `weak_min_spans` (10) spans, or when
its mean span width is below `weak_min_cover` (0.45) of the keypoint x-range
(two short index columns, a centred title block). A weak page gets:

- no γ grid (one solve instead of seven), and `slope_emphasis` 0 for its remap
  (stamped as such, so replay rebuilds the same grid);
- `cubic_cost` = `weak_cubic_cost` (2e-3);
- an L2 prior `weak_pose_cost` (40) on yaw² + roll² — the weight `shear_cost`
  already puts on pitch;
- below `flat_below_spans` (6) spans, the curl frozen at 0: pose and page dims
  are fitted around a flat sheet.

Above `flat_below_spans`, a weak page still runs the deterministic multi-start
(one plain solve per curl seed, each under these priors) but never the γ grid.

A hand-set curl (`manual_overrides.curl`) is never weak. Set
`weak_min_spans: 0` and `weak_min_cover: 0` to turn the rule off.

Measured on the review's page set (production trap → dewarp, rule off → on),
p98/p2 ratio of the remap's local horizontal scale (≈ 1.0–1.3 on a healthy
page): D09 2.65 → 1.20, D10 1.43 → 1.00, D11 1.63 → 1.00, D01 1.62 → 1.15,
D02 1.88 → 1.04. G1–G6 are not weak (15–44 spans) and fit bit-for-bit as
before.

Every fitted page records its evidence in the meta, for review flags:
`dewarp_n_spans`, `dewarp_weak`, and `dewarp_cost` — the final robust
reprojection cost per keypoint, priors excluded (evaluated with the LM
objective whatever the backend). `dewarp_spine_axis` (`{s_x, x0}`, or `None`
when the binding side is unresolved) says where a spine term would sit, so the
debug view can preview a hand-set γ on a page whose fit chose the plain cubic
(#271).

### Manual curl

`manual_overrides.curl = {alpha, beta, gamma}` freezes the sheet and re-fits
only the pose, principal point and page size around it (`_solve_lm`, LM backend
only). γ is placed with `_spine_axis`, so it needs a binding side: the
`binding_side` option, the layout's `page_side`, or the per-page
`manual_overrides.binding_side` (#272). Without one γ is ignored.

**The spine handle (#278).** The curl may also carry `x0` and `s`, the fold's
position and decay length in units of the model page width (`model_dims[0]`:
`x0` 0 = left edge, 1 = right edge; `s` 0.15 = the default
`spine_gamma_scale`). `_spine_axis` places a hand-set γ there instead of at
the binding edge with the default width. A placed `x0` needs no binding side;
`s` alone moves only the width of the binding's spine. They are clamped to
`x0` ∈ [−0.25, 1.25] (a crop that cut the gutter off puts the fold outside
it) and `s` ∈ [0.02, 1.0]. The stamp's `spine` already carries `{gamma, s_x,
x0}` in model units, so replay needs nothing new; a curl without the keys
fits and stamps exactly as before.
`processors/curl_tuner.py` is the same solve for the debug view's live preview
(#273). `CurlTuner` builds the problem once and answers each curl with the
step's own code: `_set_manual_curl` (the priors, cubic and margin anchors a
rerun with that curl poses), `_solve_lm`, `_page_geometry` (page dims, zoom,
residual mesh, sampling grid) and `_replay_stamp`, then a low-resolution
remap. A test holds its `replay_params` equal to a real run's. The tuner asks
`_page_geometry` for no mesh: the gate (#276) never applies it over a hand-set
curl, so the rerun of a previewed curl has none either — except when the
page's `residual` override turns it on (#277), where the preview leaves the
mesh to the rerun (gui.md).

### Traced evidence (#279)

Which text lines the fit uses is automatic, and the fit has no vertical
evidence at all. On a sparse or busy page the user can add a line: `manual_overrides.lines` is a list of `{kind, pts, frame_wh}`,
`pts` a polyline in the step's **input** pixels, `frame_wh` the frame it was
drawn on (a line drawn on a frame of another size is dropped and named in
`manual_dropped`, like any spatial override). A `kind: "text"` line is
resampled along its length every `SPAN_PX_PER_STEP` analysis pixels, as the
detected spans are, and joins the fit as one more span after them (the
detected spans keep their indices, which the margin anchors refer to). Its
keypoint residuals are weighted `trace_weight` (8) on the LM backend: the
user looked, so a traced line counts for more than a detected one. Traced
lines count toward the `min_spans` guard. Honoured lines are stamped
`manual: lines`; they change only the fit, so replay is the stamp as ever,
and a page without them fits exactly as before.

It works with the automatic fit and with a hand-set curl (the pose is then
re-fitted with the traced line in the evidence; the live tuner is rebuilt on
it). Measured on D12, the page whose automatic fit sits in a basin 20× too
costly: one five-click trace along the bent second footnote moves the fit to
the good basin — keypoint row deviation 0.335 → 0.061 mm, bottom third
0.531 → 0.070 mm, the traced footnote 0.66 → 0.06 mm — the result the best
slider point gives, without the slider search. A trace along a short line
the detector missed, in a region the fit already explains, changes nothing
measurable, as it should.

A `kind: "vertical"` line (#280) is a straight vertical edge of the page — a
text margin, a column rule, the paper's edge — and becomes a margin of the
justified-margin term below, whatever `margin_weight` says
(`_edge_anchors`). Each detected text line is extended along the straight
line through its two ends to where it meets the edge; that point is an
anchor of the edge's margin, weighted `trace_edge_weight` (64). A line is
anchored when the meeting point lies within the traced length, its nearer
end within 0.2 of the page width (the edge of THIS column, not the next one),
and the edge does not cut the line; an edge needs two anchored lines. Unlike
the detected margins, which steer only the automatic fit, a traced edge
steers every fit, a hand-set curl's included; and as with them, a page with
anchors has its pitch prior lowered to `margin_shear_cost`, so pitch and
shear become reachable — nothing else the user sets reaches them. Detected
and traced margins are fitted together (one unknown page-x each, a weight
per anchor).

Measured on D06 (a two-column index page whose right column leans): one
three-click trace of that column's left margin turns its slope on the output
from −1.12° to −0.08° (headword residual about the fitted margin 7.6 →
1.8 px); the left column moves from −0.18° to +0.39°. Tracing the left
margin too gives −0.04° and −0.28°.

### Justified-margin constraints (#254, `margin_weight`, default off)

Every keypoint of the LM fit has a free page-x, so the objective only says
"each text line is an iso-y curve": the horizontal foreshortening (yaw, pitch,
the x-scale along the page) is weakly observable, and pitch is pinned by
`shear_cost`. A justified margin adds the missing evidence: the line ends on
it lie on one vertical line of the page — a ruling of the sheet, straight in
the image.

*Detection* (`_margin_members`). Each line's two ends are read on its fitted
baseline at the ink extent (`_sample_spans_xband(ends=…)`; the outermost step
sample sits up to half a step inside). Per side, ends are grouped by x (a gap
over 2·tol starts a group: two columns, or a hanging indent, give two) and
refined to those within `margin_tol_char` × char height of a straight line. A
group is a margin with ≥ `margin_min_lines` lines and ≥ `margin_min_frac` of
the page's lines, spread over ≥ 25 % of the text height. The justified-support
test of the keystone gate (#247) then applies: a margin is kept only if ≥
`margin_min_full` of its lines also end on a margin of the other side. Centred
or ragged ends never form one, and a ragged-right block contributes nothing.

*Solve* (`lm_solver.MarginAnchors`). Each margin gets one global unknown, its
page-x, placed after the camera block; each member line end is a robust
residual between the projection of (x_m, y_i, z(x_m)) and the observed end,
weighted by `margin_weight`. It touches the globals and one span height only,
so the arrowhead/Schur structure is unchanged. The margins' page-x are taken
out of the parameter vector after the solve: the stamp, page dims, remap and
replay see the usual layout, and old stamps replay bit-identically. Margins
make pitch observable, so on a page that has them `shear_cost` is replaced by
`margin_shear_cost` (4).

*Measured (Dec 2026).* Geometry harness, synthetic mean RMS 0.496 → 0.402 mm
with `margin_weight: 64` (curl_pitch12 1.71 → 0.59, curl_default 0.40 → 0.35,
bow_cylinder 0.25 → 0.18; corner_lift, non-cylindrical, 0.40 → 0.45; centred
and ragged unchanged). With pitch fully free (`margin_shear_cost: 0`) 0.390,
but worse margins on real pages. On the review's real pages, run on their
stored keystone output, the result is mixed: margin verticality better on G1
(0.53° → 0.42°) and G6, worse on D12 (0.65° → 0.73°); x-scale uniformity a
little worse on G1/G6 (jx 1.06 → 1.09, 1.14 → 1.19); G2–G4 have no qualifying
margin; D07's two-column index gets none either. Hence off by default. The
review's large gain belongs to the camera-frame fit (#257): after the keystone
homography the camera the dewarp models is not the real one.

### Residual straightening mesh (`residual_mesh`, default on, #276)

The sheet (cubic + spine term) cannot represent a lifted corner or a bend that
changes down the page; whatever it cannot represent stays bent (D12: the last
words before the gutter still rise). After the fit, every span keypoint is
traced back onto the fitted page (Newton on the projection) and lands at a
page-y `y` a little off its line's height `Y`. `residual_mesh.py` fits a
smooth field D(x, Y) to those offsets — a tensor cubic B-spline over the
lines' own box (6 knot intervals per axis), a second-difference roughness
penalty `residual_lambda` (default 1e-3; larger = stiffer) and a Huber IRLS
fit, constant outside the box — and the remap samples the page at
(X, Y + D(X, Y)). It is y-only: the per-keypoint page-x is free in the fit,
so the x residual is absorbed already. The output size does not change.

It is **gated on held-out lines**: fitted on the even lines and scored on the
odd ones, then the other way round. It is applied only if the held-out RMS
(each keypoint's output row against its line's median) drops by
`residual_min_gain` (25 %) and by 0.02 mm, on a page of ≥ 8 lines, and if it
compresses no row band past half (`d(Y + D)/dY > 0.5`). It is skipped on a
hand-set curl (the user's model; the live curl preview does not show it), on
the flat rungs and off the LM backend. `meta["dewarp_residual"]` records the
test — `{heldout_mm: [before, after], applied, max_shift_mm}` — whatever the
outcome; `replay_params["residual"]` (`{version, box, tx, ty, coeffs}`)
carries the mesh only when it is applied, so a refused page stamps exactly
what it stamped before, and a stamp without the key (every pre-#276 one)
replays unchanged. `dewarp_grid_lattice` adds the same D to the overlay grid.

The page's `manual_overrides.residual` (#277, the debug view's **Straighten
remaining bends** box and drag-to-pin — [gui.md](gui.md)) replaces the gate:
`on: false` never applies the mesh, `on: true` always does (over a hand-set
curl too), with an optional `lam` and `pins`. A pin `[u, v_from, v_to]`
(output px of the mesh-free dewarp) becomes a target D(x(u), Y(v_to)) =
Y(v_from) − Y(v_to) of weight 200 (a keypoint weighs 1), exempt from the
Huber down-weighting; pins drawn on an output of another size are dropped
(`manual_dropped`). The node records `manual: residual`; the mesh is stamped
and replayed like an automatic one.

Measured on the Dec 2026 review set before the grid multi-start (#275)
(in-process re-runs, forced), held-out RMS in mm: D12 0.335 → 0.114 (applied, max shift 2.7 mm), a second curled
page of the same book 0.250 → 0.064, G2 0.062 → 0.037 and G3 0.118 → 0.055
(applied, max shift 0.65 / 0.56 mm, no visible change but straighter line
ends), D13 0.104 → 0.059, D14 0.069 → 0.047 (0.2 mm). Refused: G1
(0.054 → 0.045, −17 %; 0.33 mm if forced), G4, G5, G6, D08, and every
multi-column index (D05, D06, D07, another two-column page: held-out
*worse*, the "bend" there is a second column at another height); D09 / D10
have too few lines. Geometry harness: synthetic scenes all refuse it (their
held-out residual is 0.02–0.04 mm, the sheet fits them), so every score and
the replay-stamp digest are unchanged.

With #275 the sheet itself fits D12 (held-out 0.049 mm before the mesh), so
the gate now refuses it there (0.049 → 0.051); G2 / G3 still take it
(0.062 → 0.037, 0.118 → 0.055; max shift 0.65 / 0.56 mm), G1, G4–G6 and the
multi-column indexes still refuse it.

### Review flags (`review_*`, #249)

Only the OOB gate fails a fit, so a sparse-page runaway that stays in bounds
used to be reported SUCCESS. The step now sets its status to **REVIEW** and
adds a `dewarp:<check>` reason to the page's `review_reasons` (see
[imagebuffer.md](imagebuffer.md#review-flags)) when, after a successful fit:

| option | default | reason | fires when |
|---|---|---|---|
| `review_curl_rail` | 0.45 | `curl_railed` | \|α\| or \|β\| ≥ 0.45 (the clip is 0.5) on a weak page |
| `review_weak_stretch` | 1.4 | `stretch_weak` | `dewarp_jx` > 1.4 on a weak page |
| `review_max_stretch` | 2.5 | `stretch_extreme` | `dewarp_jx` > 2.5 on any page |
| — | — | `page_size` | the size correction was clipped (#387, step 6 of the algorithm) |

`dewarp_jx` (stamped on every fitted page) is the p98 / p2 ratio of the
remap's local horizontal scale — source px per output px along a row — over
the central 90 % of the output grid: ≈ 1.0–1.15 for a uniform
rectification, > 1.4 for a local bulge or a squeezed column. It is noisy off
weak pages (gutter decompression and the extrapolated margins inflate it),
hence the high threshold there. The review's `|γ| ≥ 0.099 × weak` signal is
not implemented: since the weak-page rule a weak page gets no γ grid, so it
cannot fire. A hand-set curl is never flagged, and `review_flags: false` turns
the checks off. The output is unchanged either way. The thresholds come from
the Dec 2026 review (20 pages + a 7,714-page meta screen): starting values, to
re-measure with `scripts/geometry_harness.py`.

### Failure ladder

A fit is judged by the `max_oob` gate on its remap, not by its objective — the
objective cannot see a wild remap. On one fixture page γ = −0.10 (the grid
edge) scored *below* γ = 0 while overshooting the gate. A rejected fit walks
down, cheapest rung first:

| rung | what | cost | why it can fail |
|---|---|---|---|
| 1 | LM fit, spine term fitted (or γ grid searched) | ~550 ms | the spine term can select a wild surface |
| 2 | diverged `page_dims` → rough dims, let the gate judge | free | — |
| 3 | re-fit with the spine term off (plain cubic) | ~125 ms | the curl itself can run away |
| 4 | re-fit with the **curl frozen at 0** — pose and page dims around a flat sheet | ~6 ms | cannot: a zero-curl surface has no runaway remap |
| 5 | grayscale passthrough, `Status.ERROR` | — | — |

Rung 4 gives a page that is perspective- and pose-corrected but **not**
curl-corrected — worse than a good fit, much better than a grey one. It is
also the only rung that answers the *other* documented failure: LM parking a
shape DOF on the ±0.5 curl clamp at a competitive objective but a wild remap.
It is dormant on healthy pages (0 firings across the 12-page corpus).

**LM with the plain 8-param camera is not uniformly better than Powell**,
even though it reaches an equal-or-better objective.
The objective has a near-flat curl/pose valley and LM occasionally parks a
shape DOF ON the ±0.5 curl clamp — same objective as the sane region, wild
remap (reproduced here: α = −0.503 on one page). The principal-point DOF
removes the degeneracy, which is why it is on by default. If you turn
`principal_point` off, expect the pre-#60 quality band, not the numbers above.

> The iOS port retries a rejected fit on Powell, which is right where Powell
> costs ~540 ms. On the desktop it is 25-80 s per page — 200× the γ back-off
> for the same recovery — and until #64 the chain dropped a page whose step
> outlived the run, so the Powell retry lost the very page it was meant to
> save. Rungs 3 and 4 are the desktop equivalent, at 125 ms and 6 ms.

### The sheet model

One model: the **cylindrical** sheet `z(x) = (α+β)x³ − (2α+β)x² + αx` — a
generalised cylinder, every horizontal slice sharing one height profile — plus
the optional spine-curl term above.

**Shape options (#259, LM only).** `cubic_normalised` (default off) fits the
cubic on u = x / W instead, z = W·[(α+β)u³ − (2α+β)u² + αu] with W the model
page width (≈ 1.2): its roots and its edge slopes α, β sit at the page edges,
where the raw cubic put its second root at x = 1, inside the page. Synthetic
harness 0.496 → 0.490 mm (curl_default 0.400 → 0.345, curl_strong 0.556 →
0.519, bow 0.250 → 0.260); review pages mixed — G4 margins 0.63° → 0.55°, G6
jx 1.12 → 1.10, but G2 jx 1.14 → 1.19 (a spine term of the other sign gets
accepted) and G3 1.13 → 1.17 with the spine term off. Opt-in until the pages
agree. `soft_clip` (default on) passes α, β through 0.5·tanh(·/0.5) instead of
a hard ±0.5 clip, whose zero gradient froze a fit that touched the bound (G2's
α sat at −0.62 before #256); harness and G1–G6 unchanged. Both are stamped
(`cubic_w`, `soft_clip`) and read by replay and the debug overlay; stamps
without them replay the raw cubic under the hard clip bit-identically. A
manual curl is re-fitted on the raw cubic unless it carries `cubic_w` (the
debug viewer copies it from the stamp it was edited on).

The twist/spline family (`sine_twist`, `bspline_twist`, `flat_spline`:
Fourier-sine and clamped cubic B-spline profiles modulated by a linear-in-y
twist gain) was **retired in 2026-08**. They were strictly more expressive on
parameter count and strictly worse on results — see the table below, where the
cylindrical + spine-curl model wins on every page. A fold concentrates
curvature at the spine, which one localized term captures robustly, while the
global spline families spread degrees of freedom where there is no curvature,
overfit noisy spans more easily, and are harder to optimise.

This is a **hard break**: a `.agl` node stamped with one of those models raises
on replay (`sheet_models.canonical_model`) rather than being rebuilt against a
different surface — re-process such a page from source. Do not reintroduce them
without beating 0.923 px on the same corpus.

Pipeline:

1. Pad input by `dewarp_margin` mm with white border.
2. Downscale to `processing_dpi` (default 150) for span analysis; the remap reads full-res pixels.
3. Build a text mask (mm-sized MORPH_CLOSE, char-scale adaptive); assemble spans; fall back to line-mask morphology if <3 text spans.
4. Sample span curves via robust span-level fits (`fit_span_baseline`: IRLS Tukey cubic over each text line's ink profile — descenders/dashes rejected by the loss, keypoints reach line ends). `baseline_source` selects what feeds the model: `bottom` (baselines), `top` (x-height toplines), `average` (midlines), or `both` (baseline + topline as separate spans, doubling vertical constraints); the default is `bottom`. Toplines are validated to sit 0.3–2.5 x-heights above the baseline.
5. Optimize the sheet + per-span/per-point coords. With `use_huber` (default on) the reprojection loss is pseudo-Huber (`huber_delta`, normalized units) (via IRLS — the Gauss-Newton weight `1/√(1+r²/δ²)` recomputed each Jacobian pass) — stray spans (footers, captions) can't drag the sheet. `cubic_cost` regularizes the shape params against phantom curl on flat input (α/β L2 for cylindrical; bending energy for the twist models: Σ(k²c_k)² for sine_twist, second differences of the control polygon for bspline_twist — γ unpenalised). The whole geometry path (solvePnP init, optimise, page dims, remap) runs under the configured `focal_length`.
6. Remap with an **arc-length-uniform x grid** (`sheet_models.arclength_x`, mid-row profile): output width sized from the sheet's arc length, so text near the steep gutter side keeps its true width instead of stretching by √(1+z′²). Output **height** is sized from the page height measured in the image (`rough_dims`, stamped as `model_dims`), not from the fitted `page_dims`: the remap runs at `zoom = rough_h / page_h` (see *Size correction* below). The fit trades camera depth against page size, so `page_dims` drifts page to page while the image scale does not — with `zoom = 1.0` two facing pages of one book came out 11 % smaller and 9 % larger than their input, both still stamped at the input DPI (#202). Stamps before #202 carry `zoom: 1.0` and replay at that scale. One function builds that grid — `PageDewarper._sample_grid`, shared by the live remap, by replay (`_replay_sample_map`) and by the debug overlay (`storage/debug_renderers.dewarp_grid_lattice`), so all three describe the same surface. Replay params carry `page_dims` / `focal_length` / `zoom` / `decimate` / `pad_px` / `src_shape` / `slope_emphasis` / `x_support` / `cubic_w` / `soft_clip`, plus `camera_np` (8, or 10 when pvec[8:10] is the fitted principal point) and `spine` (the winning `SpineCurl`, or null). Those last two are load-bearing: the sampling grid derives from them, so a consumer that ignores either draws — or remaps — a different sheet. Pre-#60 stamps carry neither and default to the 8-param pinhole with no spine term, exactly the surface they were fitted on.
   **Bounded extrapolation (#252, `bound_extrapolation`, default on).** The sheet is fitted on the span keypoints only, but the remap samples it over the whole crop. Outside the spans' page-x range the cubic (and the spine term) used to extrapolate freely: a side column of short lines — dates, marginalia, which `min_span_width_ratio` drops — came out shifted and squeezed (D08 of the Dec 2026 review, once its keystone is corrected: x-scale non-uniformity jx 1.69 → 1.11 with the bound). The remap now uses the fitted profile only over `x_support` = the spans' fitted x-range ± `support_margin` (fraction of the page width, default 0) and continues it along its **tangent** beyond (`sheet_models.cylindrical_z`: C0 + C1 at the boundary, so no seam; a plane outside; the arc-length grid holds the slope constant there). The fit itself is untouched — its keypoints all lie inside the support — and so is the remap inside it, up to the arc-length offset of the side region. `get_page_dims_model` fits the crop corner on the same bounded surface. In y there is nothing to bound: the sheet is a cylinder ruled along y, so below the last line it is already a plane. `x_support` is stamped into the replay params; replay and the debug overlay rebuild the same surface, and stamps without the key (pre-#252, or the option off) replay the unbounded cubic **bit-identically**. Side effect: a fit whose unbounded remap tripped `max_oob` only in the blank extrapolated margin is now kept instead of walking the failure ladder (G6 keeps its γ = −0.1 spine fit; output as straight).
   **Size correction (#387).** Scaling the page and its distance together leaves the image unchanged, so the fitted page has no unit of its own and `zoom` has no natural bound: on two pages of a bundled test photograph it is 0.45 and 0.47. A `zoom` outside 0.5–2 is followed when the fitted aspect is within 1.25 (`_GRID_ASPECT`) of the measured one, i.e. when both sides moved alike. Otherwise the fitted height is wrong, not only its unit: `zoom` is clamped to 0.5–2, which bounds the output width (height × fitted aspect), and the page is flagged `dewarp:page_size` — PageRectifier then runs the pair (`joint_review`). Up to 1.0.2 it was always clamped, and such pages came out too large at the input DPI; stamps keep the value they carry.
7. **Output size** comes from `page_dims`, which lives in `norm2pix` units — scale `0.5 · max(h, w)` of the *padded* input. So the output height is measured against the longer reference side, never against `ref_h`: upstream page-dewarp used `img.shape[0]` there, which is the same number only on a portrait crop. On a landscape one (a chapter opening, a part-title, any short page whose text block is wider than tall) that scaled the whole remap by `ref_h / ref_w` while the node stayed stamped 300 dpi — a 1289×533 page landed at 520×224. Portrait crops are unaffected, so already-stamped projects replay to the size they have today.
8. Sanity check: if remap goes out of bounds by more than `max_oob` px, abandon dewarp and return grayscale of padded input (`Status.ERROR`). Span-count guard (`min_spans`) passes through with `Status.WARNING` instead of running an under-constrained fit. **`manual_overrides.force` (M9) runs past both.** They are right by default and sometimes wrong — a sparse page whose few spans are perfectly good, a wide fit the gate reads as runaway. Forcing is per page, never a default, and stamped (`manual: force`, plus `oob_forced` when the gate was the thing overridden) so a bad page stays explainable.

```yaml
options:
  principal_point: true         # fit (cx, cy) — the keystone-composed camera
  spine_weight_boost: 4.0       # residual weight at the binding (1 = off)
  spine_weight_zone: 0.25       # width of the up-weighted spine zone
  spine_gammas: 0.02, 0.05, 0.10  # spine-curl γ grid ("" = off)
  spine_search: continuous      # γ, s fitted + BIC (#256) | grid
  spine_sign: 1.0               #   favoured sign of γ (0 = no prior)
  spine_sign_cost: 4.0          #   BIC units for |γ| = 0.05 of the other sign
  spine_s_cost: 1.0             #   BIC units per unit of ln(s/s0)
  spine_gamma_max: 0.1          #   refuse a larger fitted |γ|
  spine_gamma_scale: 0.15       # spine-curl decay length, fraction of page width
  binding_side: auto            # LM spine features: auto | left | right
  multistart_grid: true         # frozen-curl grid starts, kept if 2× better (#275)
  bound_extrapolation: true     # tangent continuation outside the lines' x-range (#252)
  margin_weight: 0.0            # justified-margin constraints (#254); 64 = measured
  margin_tol_char: 0.6          #   line end within this × char height of the margin
  margin_min_lines: 8           #   lines per margin (and ≥ margin_min_frac of the page's)
  margin_min_full: 5            #   of them also on a margin of the other side
  margin_min_frac: 0.3
  margin_shear_cost: 4.0        #   pitch prior on a page with margins
  trace_weight: 8.0             # weight of a hand-traced text line (#279)
  trace_edge_weight: 64.0       # anchor weight of a hand-traced edge (#280)
  cubic_normalised: false       # cubic on x / page width (#259)
  soft_clip: true               # tanh bound on α, β instead of a hard clip
  support_margin: 0.0           # widen that range, fraction of page width
  baseline_source: both         # bottom | top | average | both
  use_huber: true               # robust pseudo-Huber reprojection loss
  huber_delta: 0.005            # pseudo-Huber scale (when use_huber)
  max_oob: 400.0
  page_margin_mm: 5.0
  dewarp_margin: 5.0
  remap_decimate: 4
  shear_cost: 40.0
  cubic_cost: 0.0               # shape regularizer (α/β or spline bending); 0 = off
  focal_length: 1.3             # crop-normalised focal (docs/calibration.md)
  focal_from_calibration: false # calibrated focal in crop units instead (#255)
  processing_dpi: 150.0         # Span analysis downscale
  min_spans: 3
  weak_min_spans: 10            # fewer spans → weak page (priors below)
  weak_min_cover: 0.45          # mean span width / x-range below → weak page
  weak_cubic_cost: 0.002        # curl prior on a weak page
  weak_pose_cost: 40.0          # yaw²+roll² prior on a weak page
  flat_below_spans: 6           # fewer spans → flat sheet (curl frozen)
  min_span_width_ratio: 0.5     # drop partial-width spans (footers, page numbers)
  kernel_char_mult: 2.0
  thickness_char_mult: 3.0
  edge_max_length_char_mult: 3.0
  line_join_mm: 4.0             # fallback kernel when char scale unknown
```

When `debug: true` or `--debug`, writes intermediate visualizations to `<workspace>/debug/`:

- `<stem>_0_spans.jpg` — colored span overlays.
- `<stem>_1_initial.jpg` — keypoint projection from initial params (side-by-side with input).
- `<stem>_2_optimized.jpg` — initial vs. optimized keypoint projection.

## PageRectifier (`aglaia/processors/PageRectifier.py`, #257)

One step in place of TrapezoidalCorrection → PageDewarper: the keystone and
the curl are fitted together, as **one pinhole camera looking at one curled
sheet**. It is the geometry step of the default pipeline, `book_curved_joint`
(#322). The pair stays inside it as the fallback, and as its own pipeline
(`book_curved_x2`).

*Why.* Everything upstream of it (DPI resample, deskew rotation, page crop) is
a similarity, so the deskewed page crop is still a true pinhole image: square
pixels, a known optical axis, a focal that scales with the DPI. The pair
breaks that: the keystone homography H turns the camera into a 5-DOF one
(f_x ≠ f_y, skew) the dewarp cannot represent, and the dewarp then has to
hold pitch by `shear_cost`. Fitted before H, the camera is a real one.

*Model.* PageDewarper's LM objective (cubic sheet, free spine term, margin
anchors) with three changes:

- the **principal point is held** at the optical axis PageDetector stamps as
  `principal_point` (carried by every COORDINATE step since); without it, the
  crop centre. It is the 10-parameter camera with columns 8–9 pinned
  (`lm_solver.Objective(fixed_pp=True)`);
- the **focal is free** (`lm_solver.FocalFree`: one extra global, ln f, under
  an L2 prior). The prior: the calibration through `crop_focal` when there is
  one (`focal_prior_sd_calibrated`, 0.05) — or, before it, the camera distance
  measured for the capture (`camera_distance_mm` meta, #391, same tight prior;
  loose when it comes from an earlier session) —, else a camera at
  `camera_distance_mm` (300) from the page, f_px = D · dpi / 25.4
  (`focal_prior_sd`, 0.3 in ln f);
- **vertical evidence is required** (`margin_shear_cost` 0: pitch free):
  justified margins (`margin_weight` 64), **letter sizes** (`glyph_weight` 1,
  below), or both. The text lines alone leave pitch and the focal open.

*Letter sizes (#321).* The same letter has the same size everywhere on a
printed page. `glyph_ruler.size_map` pairs look-alike letters of the crop,
assigns them to the detected text lines, cuts the lines into font-size blocks
where the size jumps (> 3.5 % between two lines), and condenses the pairs into
ln width and ln height on an 8 × 6 grid per block, with their precision. Each
block keeps a free constant: footnotes in smaller type are not a tilt, and
they still measure the slow variation. The solver predicts both sizes from the
camera and the sheet (`lm_solver.GlyphScale`). The term depends on the globals
only, so the arrowhead structure of the solve is unchanged. Letter sizes
cannot see a shear or the page's aspect: the lines and the margins do. Off
with `glyph_weight: 0`.

It runs in two stages: the plain cubic + margins with the focal free, from
both curl seeds; then PageDewarper's own solve (spine term, BIC, failure
ladder) at that focal, from that pose. The frozen-curl screen of #275 is off
here (`multistart_grid: false`): from a pose already fitted with all the
evidence it changed none of 1,091 real pages.

*Cost (Dec 2026, one core of a desktop CPU, 20 real pages).* In ms per
page, before → after the solver and evidence speedups: 727 → 186 in all; the
lines and the start pose 76 → 27, letter sizes 78 → 38, the solve 454 → 92,
page size, mesh and remap 80 → 27, coordinate meta 48 → 2. A refused page
pays for stage 1 and the pair.

*Fallback: the pair.* The page goes to TrapezoidalCorrection → PageDewarper,
with the options of `fallback_pipeline`'s `pages_trap` / `pages_dewarp` steps
(default `book_curved_x2`), when:

| `rectify_fallback` | when | flagged |
|---|---|---|
| `no_margins` | no justified margin, and too few separate letters to measure | no |
| `weak` | a sparse page (#248) | no |
| `manual_quad` | the page carries a manual quad | no |
| `manual_pair` | it carries a curl or a traced line made on the pair's dewarp | no |
| `joint_failed` / `joint_review` | the joint dewarp failed, or raised its own review reason | yes |
| `focal` | fitted f outside [1/`focal_max_ratio`, `focal_max_ratio`] × prior (1.6) | yes |
| `margins` | margin line ends off the fitted vertical page lines by more than `margin_max_rms_char` (0.5) char heights, RMS | yes |
| `pose` | tilt of the page's mean plane from the optical axis over `max_tilt_deg` (25°) | yes |

`focal` is checked after the first stage, `margins` and `pose` after the
solve: a refused fit never pays for the remap (#322). The tilt is that of the
sheet's mean plane over the text, not of the model's z = 0 plane: a slope of
the sheet and a turn of the camera cancel, and sound right-hand pages read
25–35° on the latter for a page tilted 3–7°.

"Flagged" = `review_reasons` gets `rectify:<reason>` and the status is
REVIEW (#249): the joint model was tried and judged implausible.

*Replay.* A joint page stamps `replay_kind: dewarp` with a PageDewarper stamp
(the 10-parameter camera, its fitted focal): it replays exactly as a dewarp.
A pair page stamps `replay_kind: rectify`, `replay_params: {mode: pair, trap,
dewarp, mid_wh}`, and `replay_transform` returns the composite backward map
(dewarp map, then H⁻¹) — the fold the engine would make of the two steps, so
replay still resamples once. The page's coordinate meta (roi, erase, …) is
carried through that same composite. Meta: `rectify_mode` (`joint` | `pair`),
`rectify_focal`, `rectify_fallback`.

*Manual edits (#322).* The step edits a quad and everything PageDewarper
edits. A curl or a traced line belongs to the camera frame it was made in, and
says so: `mode: "joint"` for the joint fit, no `mode` for a dewarp behind a
keystone (the pair's, or a trap + dewarp pipeline's). An edit without `mode`
runs the pair; one of the other frame is dropped (`manual_dropped`), never
misread. A hand-set curl freezes the sheet and still fits the camera: focal
free, margins and letter sizes kept, no plausibility check. The live preview
runs that same solve (`curl_tuner`), on either model.

*Measured on raw captures (#322, Dec 2026; `--ab`, 178 pages of 18 books).*
167 pages go joint; 3 are tried and refused (focal 2, margins 1), 8 are not
tried or not fittable. Against the pair: median horizontal error 0.275 →
0.097 mm (p90 0.547 → 0.172), better on 90 % of pages and worse on 1 %;
margin tilt 0.27 → 0.30°; time 0.91 → 1.46 s per page with 16 processes. The
three refused pages cost 1.4–1.7× the pair (2.2–2.8× before #322).

*Measured with letter sizes (#321, Dec 2026).* Synthetic mean RMS 0.158 →
0.070 mm: centred_layout 0.653 → 0.057 and ragged_layout 0.570 → 0.040 now go
joint; curl_strong is slightly worse (0.364 → 0.380). On 175 real pages re-run
in memory, 156 go joint (143 without): the median horizontal error read by the
glyph ruler is 0.085 mm (0.100 without, 0.297 for the pair), and margin tilt
is unchanged. The ruler is no longer independent evidence for this step, the
margins are. Cost: about +0.25 s per page.

*Measured without them (Dec 2026, `scripts/geometry_harness.py`).* Synthetic scenes, mean
RMS after best similarity 0.496 → 0.158 mm, worst 4.92 → 2.27 mm; every
justified scene goes joint (curl_pitch12 1.71 → 0.03, curl_default 0.40 →
0.04); centred and ragged fall back and are unchanged; curl_strong is worse
at its max (1.59 → 2.27 mm). Geometry p50 404 ms vs 524 ms for the pair.
Fixture corpus (12 real pages): mixed — margin verticality worst 1.52° →
0.71°, median baseline curvature 0.97 → 1.02 px, x-scale worst 1.24 → 1.39;
one page falls back on `pose`. Its limits: an old project
without `principal_point` mostly falls back (a wrong axis makes the joint
fit implausible); a page that tries the joint fit and falls back costs both
solves; the pipeline preview panel does not draw a `rectify` stamp.

## MarginSetter (`aglaia/processors/MarginSetter.py`)

The last step of every shipped pipeline (`output_margin`). It **crops to the
ink content**, then pads a white border — so the margin is measured from the
text, not from whatever canvas the previous step left behind. `margin_mm`
takes a CSS-style shorthand (`"2"` all round, `"2 6"` V H, `"2 6 3 4"` L R T B);
`margin_px` overrides it in pixels. All four shipped pipelines ask for **2 mm**,
which is also the bare default.

`width_floor` (advanced, **off**) pads the page back out to the step's input
width when the crop came out narrower. Physically the floor is defensible —
flattening a curved page can only grow its width, and an earlier fix for that
up-scaled the image and squished glyphs — but the promise is about *page*
width, while this step's contract is content-crop plus a stated margin.
Horizontally it therefore re-adds exactly the whitespace the crop removed, and
the margin stops being the one you set: over 40 real pages asking for 5 mm,
top and bottom came out exactly 5.0 mm while left and right ranged 10.2-16.8 mm
and varied page to page (#112). Turn it on only when every page must stay at
least as wide as the dewarp made it.

The forward pass stamps `min_width_px` (0 = no floor) so `apply_replay`
reproduces it exactly; a chain stamped before the option existed carries the
old unconditional value and still replays as it ran.

**Fixed page size (#197).** With `fixed_size` on (default off), the cropped
and padded block is placed on a white page of `page_size_mm` — `"W H"` in mm,
default **A5** `"148 210"` — at the step's DPI, so every page of the book comes
out the same size. `margin_mm` is then the *minimum* margin. `h_align`
(`left|center|right`, default `center`) and `v_align` (`top|center|bottom`,
default `top`) place the block. When the block overflows the page on an axis,
`clip` decides: off (default), the page grows to the block on that axis only;
on, the page keeps its size and the block is cut following the alignment —
`left` cuts on the right, `center` on both sides, `right` on the left (same for
top/center/bottom). A page with **no ink** — a blank page from `PageDetector.blank_page` (#196), `1px` or `match` — always comes out at exactly the page size, whatever `clip` says: there is no content to keep, and a large blank must not grow the page. `width_floor` does not apply in this mode. The forward pass
stamps `replay_params["page"]` (`wh_px`, alignments, `clip`) so `apply_replay`
places the page the same way.

```yaml
- name: output_margin
  processor: MarginSetter
  options:
    margin_mm: "2"
    fixed_size: true
    page_size_mm: "148 210"   # A5
    h_align: center           # default
    v_align: top              # default
    clip: false
```

Note the ROI margins never reach the output: because this step crops to ink,
`PageDetector.roi_margin_mm` and the hull ROI govern what the Binarizer keeps,
not what the final page measures.

## Apple Vision detection (`aglaia/processors/layout_backends/apple_vision.py`)

`AppleVisionBackend` is the `apple_vision` `LayoutBackend` used by
PageDetector for text-box detection:

- `detect(img_rgb)` — returns the list of bounding boxes (no text).

It uses `VNRecognizeTextRequest` with `RecognitionLevelAccurate` and language
correction disabled, wrapped in `objc.autorelease_pool` to keep memory bounded.
Text *recognition* for OCR is a separate concern — the `apple_vision` /
`apple_docs` OCR engines live under `aglaia/workers/ocr/` (see [OCR](ocr.md)).

## Writing a new processor

1. Add a file in `aglaia/processors/`.
2. Define an option dataclass:

```python
from dataclasses import dataclass
from aglaia.processors.abstraction import AbstractProcessorOption, AbstractImageProcessor
from aglaia.ImageBuffer import ImageBuffer

@dataclass
class MyOption(AbstractProcessorOption):
    threshold: int = 42
```

3. Define the processor:

```python
from aglaia.processors.abstraction import ReplayTrait
from aglaia.processors.option_specs import _i

class MyProcessor(AbstractImageProcessor):
    name: str = "MyProcessor"
    LABEL = "Do one thing"
    SUMMARY = "One plain sentence for a newcomer."
    OPTIONS = {"threshold": _i(42, 0, 255, "Threshold value.")}
    OPTION_CLASS = MyOption
    REPLAY_TRAIT = ReplayTrait.PIXEL_VALUE   # omit if the step isn't replayable
    def __init__(self, options: MyOption):
        super().__init__(options)
        self.threshold = options.threshold
    def process(self, buf: ImageBuffer) -> ImageBuffer:
        # mutate buf.buffer / buf.meta / set buf.children
        return buf
```

4. **Nothing to register.** `aglaia/processors/registry.py` auto-discovers
   the class on first access — it scans `aglaia/processors/*.py` for
   `AbstractImageProcessor` subclasses that declare `OPTIONS`. The GUI
   add-step menu, the pipeline loader (`Initializer`), and the worker
   chain (`IntegratedProcessingChain`) all read through the registry; no
   `OPTION_MAP` / `PROCESSOR_REGISTRY` edits, no `if name == "X"`
   branches. (To extend without touching the repo, drop the file in
   `<APP_DATA>/plugins/processors/` and approve it in the trust prompt.)

5. Reference it in a pipeline YAML by its registered name — `REGISTRY_NAME`
   if set, else the class name (case-sensitive).

Return semantics:

- Return the same buffer → chain continues with that buffer.
- Set `buffer.children = [child1, child2, ...]` (or return a list) → chain branches; each child re-enters at the next step.
- Return `None` → branch stops, warning logged.

## User plugins (no repo edit)

Users add processors (and OCR engines) without modifying the repo, in either of
two shapes. Both end up in the same registry and the same trust ledger.

**Installed from the store** — the normal path. Lands as a directory with a
manifest naming its entry module:

```
<APP_DATA>/plugins/processors/<slug>/aglaia-plugin.toml
<APP_DATA>/plugins/processors/<slug>/<entry>.py
```

**Dropped in by hand** — a loose module, for a one-off you wrote yourself:

```
<APP_DATA>/plugins/processors/   AbstractImageProcessor subclass (SUMMARY + OPTIONS)
<APP_DATA>/plugins/ocr/          OcrEngine subclass decorated @register
```

### A store-installed processor gets a `PluginContext`

`self.ctx` — settings, secrets, its own `data_dir`, a log line — exactly as a
destination does. Use it for anything the plugin needs to keep: a model, a
cache, a library of reference images.

It is a **lazy class property**, not a value fixed at registration, because
processors are constructed inside spawned workers from a pickled
`ChainElement`; a context built in the parent would never arrive. Each process
that asks builds its own, which is also what SQLite wants.

A hand-dropped loose module gets `ctx is None`. It never declared a manifest,
so it never declared it wanted settings or secrets — and there is no slug to
namespace them under. A plugin that needs a context needs a manifest.

(`<APP_DATA>` = `aglaia/app_data.plugins_dir()`; on macOS
`~/Library/Application Support/Aglaia/plugins/…`.)

**Trust gate.** Code is not run blindly. At GUI startup
`aglaia/gui/plugin_trust.py` (wired in `aglaia/app.py:_qt_app`) shows a warning
for every file that is new or whose content changed since it was
accepted, offering **Add / Delete / Skip**. Accepted files are recorded
in the `plugins` table of `aglaia-config.db` with a sha256.

**Invariant — import == code execution.** Discovery
(`aglaia.app_data.plugins.import_accepted()`, called by the processor
registry and `aglaia/workers/ocr/__init__.py`) imports *only* accepted,
sha-matching files; an unacknowledged or modified file is never imported.
Plugin dirs are placed on `sys.path` so a plugin's module name resolves
identically inside spawned pipeline workers (spawn re-imports by name).

**Headless/CLI** has no popup — it loads only already-accepted plugins
and prints a "pending" warning for the rest. Acknowledge them once via
the GUI.

> Threat model: stop a user from blindly running a file he dropped (or
> that something dropped for him). It is *not* a defense against an
> attacker with write access to the data dir — hence no signing.

**Worked example.** `examples/plugins/processors/ExemplePluginDespeckler.py`
is a complete, heavily-commented drop-in processor shipped for reference. It
demonstrates the whole contract in one file: declaring `OPTIONS` /
`OPTION_CLASS`, **consuming upstream metadata** (`meta["char_h_frac"]`),
**joining the replay pass** as a `PIXEL_VALUE` step via `apply_replay()`, and
**declaring** the meta it reads (`OPTIONAL_META`) and stamps (`PROVIDES_META`). Copy it into `<APP_DATA>/plugins/processors/`
and accept it in the trust prompt to try it live.

### Shared cross-step metadata: `char_h_frac`

`TrapezoidalCorrection` and `PageDewarper` both estimate the median glyph
height while detecting text lines. They stamp it as
`meta["char_h_frac"]` — glyph height ÷ page height, dimensionless, so it
survives any later resample/warp (a consumer multiplies by *its own* image
height to get pixels). Absent if fewer than ~30 char-like components were
found. This is the canonical "text scale" hint for downstream steps (e.g. a
despeckler sizing its speckle threshold) that would otherwise recompute it.
