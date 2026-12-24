# ImageBuffer

`aglaia/ImageBuffer.py:ImageBuffer` — the canonical envelope passed between every part of the system.

## Fields

| Field | Type | Purpose |
|---|---|---|
| `buffer` | `np.ndarray` | Pixel data. RGB (H,W,3), Gray (H,W), or BW (H,W with values in {0,255}). |
| `type` | `ImageType` | `COLOR`, `GRAY`, or `BW`. Determines write format (jpg/png) and helper conversion. |
| `dpi` | `float` | Image DPI. Used by DPIfixer, Binarizer template eval, page margin calc, dewarp. |
| `path` | `str?` | Source file path (raw image) — used for routing GUI events. |
| `parent` | `ImageBuffer?` | Parent buffer (set on child crops by PageDetector). |
| `parent_stem` | `str?` | Parent filestem cached as string so child copies don't drag the whole parent through pickling. |
| `filestem` | `str?` | Output filename stem (no extension). E.g. `mybook_001`, `mybook_001_A`. |
| `out_dir` | `str?` | Disk-write hint for `ImageBuffer.write` (see below). The live chain persists to the project DB and ignores it. |
| `scan_id`, `parent_node_id`, `pipeline_version_id`, `branch_path`, `branch_label`, `depth` | `int?`/`str` | DB tree context — carried by the chain so `Persister` can link each step's node to its scan, parent node and branch. |
| `children` | `list[ImageBuffer]` | Set by branching processors (PageDetector). |
| `meta` | `dict` | Per-buffer metadata. See below. |

## meta keys — the schema

Every key has a declared **kind** (`aglaia/meta_schema.py`), and the kind decides what a warp does with it.
Geometric kinds are moved by the transform machinery; records stay on the node that produced them;
everything else is copied. **An undeclared key is dropped at the first warp, with a log line** — an
undeclared coordinate list passing through untransformed is exactly the `DPIfixer` bug (155ab37), so
"pass it along, it's probably fine" is the failure mode, not the safe default.

Plugins declare theirs at import: `declare_meta("stamps_found", MetaKind.SCALAR)` from `aglaia.plugin_api`.
Keys starting with `_` are a processor's private scratch and are OPAQUE by rule.

`tests/test_meta_schema.py` scans the source for every `meta["…"]` literal and fails on an undeclared one,
and checks this table lists every declared key — neither the code nor this page can drift from the schema.

| Key | Kind | Set by |
|---|---|---|
| `roi` | polygon — **transformed** by every warp | PageDetector (child outline); every COORDINATE step moves it |
| `erase` | polygons — **transformed** | any erase producer (StampRemover); moved by every COORDINATE step |
| `principal_point` | points `[[x, y]]` — **transformed** | PageDetector: the input frame's centre (the optical axis, assumed), moved into each child; read by TrapezoidalCorrection's Zhang–He under `zhang_he_principal_point: frame` (#259) |
| `parent_crop_xywh` | opaque rect [x,y,w,h] in the **parent's** frame — copied, never transformed by the child's warps | PageDetector |
| `column_quad` | geometric **record** in the producer's own input frame — kept for its debug view, never carried downstream | TrapezoidalCorrection |
| `line_boxes` | geometric **record** in its producer's frame — dropped by any step that warps the page, so it reaches TrapezoidalCorrection (`line_source=meta`) only when no warp lies between them | no shipped step (a plugin may); read by TrapezoidalCorrection |
| `H` | geometric **record** in the producer's own input frame — kept for its debug view, never carried downstream | TrapezoidalCorrection |
| `page_nums` | geometric **record** in the producer's own input frame — kept for its debug view, never carried downstream | (debug overlay) |
| `page_side` | label — copied | PageDetector |
| `erase_sources` | label — copied | erase.py |
| `manual` | label — copied | manual.py (which fields were hand-edited) |
| `manual_dropped` | label — copied | manual.py |
| `replay_kind` | label — copied | every COORDINATE / PIXEL_VALUE step |
| `fallback_reason` | label — copied | PageDewarper |
| `column_edge_source` | label — copied | TrapezoidalCorrection |
| `keystone_refusal` | label (list) — copied | TrapezoidalCorrection: the checks that refused the quad — the plausibility gate's (`full_width`, `shear`, `convergence`, `side_ratio`) and the text-coverage rule's (`text_coverage`); empty when it was kept |
| `keystone_review` | label (list) — copied | TrapezoidalCorrection: gate checks that only flag the page for review, quad kept (`shear` on ≥ `keystone_weak_support_full_width` full-width lines) |
| `review_reasons` | label (list) — copied | TrapezoidalCorrection, PageDewarper, Replay: why the page is flagged for review (#249), as `"<step>:<check>"` codes — see [Review flags](#review-flags) |
| `line_source` | label — copied | TrapezoidalCorrection |
| `mode_used` | label — copied | TrapezoidalCorrection |
| `skew_angle` | scalar — copied | SkewFinder |
| `skew` | scalar — copied | SkewFinder (the GUI's name, written directly) |
| `skew_method` | scalar — copied | SkewFinder: which estimate gave `skew` (`lines`, `outline`, `postl`, `none`) |
| `success` | scalar — copied | PageDewarper |
| `oob` | scalar — copied | PageDewarper (out-of-bounds fraction) |
| `char_h_frac` | scalar — copied | TrapezoidalCorrection, PageDewarper |
| `recovered_aspect_w_h` | scalar — copied | TrapezoidalCorrection |
| `dewarp_success` | scalar — copied | PageDewarper |
| `trapezoid_success` | scalar — copied | TrapezoidalCorrection |
| `oob_forced` | scalar — copied | PageDewarper |
| `dewarp_n_spans` | scalar — copied | PageDewarper: spans that constrained the fit (#248) |
| `dewarp_weak` | scalar — copied | PageDewarper: the page was fitted under the weak-page priors (#248) |
| `dewarp_cost` | scalar — copied | PageDewarper: final robust reprojection cost per keypoint, priors excluded (#248) |
| `dewarp_spine_axis` | opaque — copied | PageDewarper: `{s_x, x0}` of the spine term a hand-set γ would use (model page-x), `None` when the binding side is unresolved (#271) |
| `dewarp_jx` | scalar — copied | PageDewarper: horizontal scale ratio of the remap, p98 / p2 over the central 90 % (#249) |
| `dewarp_residual` | opaque — copied | PageDewarper: the residual mesh's held-out test — `{heldout_mm: [before, after], applied, max_shift_mm}` (#276) |
| `rectify_mode` | label — copied | PageRectifier: `joint` (one camera + surface fit) or `pair` (it ran trap → dewarp) (#257) |
| `camera_distance_mm` | scalar — copied | capture: distance from the camera to the page, the PageRectifier's focal prior (docs/calibration.md) |
| `camera_distance_measured` | scalar — copied | capture: set in that session (tight prior), not remembered from an earlier one |
| `rectify_focal` | scalar — copied | PageRectifier: the fitted focal, pix2norm units of the analysis crop (joint only) |
| `rectify_fallback` | label — copied | PageRectifier: why the pair ran — `no_margins`, `weak`, `manual_quad`, `joint_failed`, `joint_review`, `focal`, `margins`, `pose` |
| `oob_pct` | scalar — copied | PageDewarper / manual quad path |
| `status` | scalar — copied | chain / PageDewarper |
| `blank_page` | scalar — copied | PageDetector (white page for a textless side, #196) |
| `elapsed_ms` | scalar — copied | chain |
| `disabled` | scalar — copied | chain |
| `gpu` | scalar — copied | chain |
| `n_baselines` | scalar — copied | TrapezoidalCorrection |
| `n_full_width` | scalar — copied | TrapezoidalCorrection |
| `keystone_plausible` | scalar — copied | TrapezoidalCorrection: the plausibility gate's decision, the text-coverage rule included (absent when neither ran nor refused) |
| `keystone_shear_deg` | scalar — copied | TrapezoidalCorrection: mean side-edge tilt of the fitted quad |
| `keystone_convergence_deg` | scalar — copied | TrapezoidalCorrection: left minus right side-edge tilt |
| `keystone_tb_ratio` | scalar — copied | TrapezoidalCorrection: top / bottom edge length |
| `keystone_lr_ratio` | scalar — copied | TrapezoidalCorrection: left / right edge length |
| `text_coverage` | scalar — copied | TrapezoidalCorrection: fraction of the baseline length inside the estimated quad's x-range (#253; refuses below `min_text_coverage`) |
| `n_vblocks` | scalar — copied | TrapezoidalCorrection |
| `n_vp_inliers` | scalar — copied | TrapezoidalCorrection |
| `vp_inlier_frac` | scalar — copied | TrapezoidalCorrection |
| `recovered_focal_px` | scalar — copied | TrapezoidalCorrection |
| `stamps_found` | scalar — copied | StampRemover (plugin) |
| `replay_params` | opaque — copied, never interpreted in transit | every replayable step — the replay engine owns its shape |
| `oob_stats` | opaque — copied, never interpreted in transit | PageDewarper |
| `manual_overrides` | opaque — copied, never interpreted in transit | chain (this branch's hand edits) |
| `manual_overrides_all` | opaque — copied, never interpreted in transit | chain (every branch's) |
| `frame_wh` | opaque — copied, never interpreted in transit | debug renderers |
| `erase_frame_wh` | opaque — copied, never interpreted in transit | debug viewer (erase edits) |
| `layouts_frame_wh` | opaque — copied, never interpreted in transit | debug viewer (layout edits) |

### Review flags

A step that produced its output but doubts it says so (#249): it sets its **own** node's `status` to
`Status.REVIEW` (4) and adds reasons to `review_reasons`, through `aglaia.Status.flag_for_review`. The list
describes the **page**: it is a label, so it rides downstream, and each step rewrites only its own prefix
(`trap:`, `dewarp:`, `rectify:`), so re-running one step replaces its reasons and keeps the others'. The replay node
gathers the whole trail's reasons and is REVIEW when there are any, so the page's final node carries the
flag. Codes:

| Code | Set when |
|---|---|
| `trap:full_width`, `trap:convergence`, `trap:side_ratio`, `trap:shear` | the keystone gate refused the quad (the page passed through) — or, for `trap:shear` on strong support, only flagged it (quad kept); see the keystone plausibility gate in [processors.md](processors.md) |
| `dewarp:curl_railed` | `\|α\|` or `\|β\|` ≥ `review_curl_rail` on a weak page |
| `dewarp:stretch_weak` | `dewarp_jx` > `review_weak_stretch` on a weak page |
| `dewarp:stretch_extreme` | `dewarp_jx` > `review_max_stretch` on any page |
| `dewarp:page_size` | the fitted page height is off by more than a factor 2 and its aspect is not the measured one: the size correction was clipped |
| `trap:text_coverage` | the keystone quad holds less than `min_text_coverage` of the text (the page passed through) |
| `rectify:joint_failed`, `rectify:joint_review`, `rectify:focal`, `rectify:margins`, `rectify:pose` | PageRectifier refused its joint fit and ran the keystone → dewarp pair; see the fallback table in [processors.md](processors.md) |

**A flag never changes the output.** REVIEW is a status like the others to the chain, the persister
(`nodes.status_int`), the replay and every export: a flagged page is replayed, exported and OCR'd exactly as
it would be with SUCCESS. Only the views read it — a flag badge on the page in the scan grid with the reasons
in its tooltip, a "flagged only" filter in the grid's corner, and the list printed at the end of
`aglaia run`. A REVIEW node *without* reasons (a trap passthrough for too few lines, which predates the
flags) does not flag the page.

Undeclared/private in the wild: `_dewarp_*` (PageDewarper solver state, OPAQUE by the `_` rule).

When emitting `image_event`, `_emit_event` normalizes some keys for the GUI:

- `dewarp_success` → `success`
- `oob_stats` → `oob`
- `skew_angle` → `skew`

## Helpers

| Method | Behavior |
|---|---|
| `to_rgb()` | Returns 3-channel RGB ndarray (converts gray/RGBA). Non-mutating. |
| `to_gray()` | Returns single-channel grayscale. Non-mutating. |
| `to_bw()` | Returns Otsu-thresholded BW. Non-mutating. |
| `check_binary()` | True if 2D with ≤2 unique values. |
| `rescale(target_dpi, threshold)` | Resizes buffer to match `target_dpi` (skip if diff < threshold). Mutates. |
| `copy()` | Deep clone of `buffer` + deepcopy of `meta`. Does NOT deep-copy `parent` (keeps reference / `parent_stem` string). |
| `deskew(...)` | Estimate + apply skew in place. Prefer the `SkewFinder` processor. |

`binarize()`, `detectLayouts()`, `dewarp()` are duck-typing convenience helpers.

## write(collection, options, suffix=None, ...)

`ImageBuffer` keeps a general-purpose disk writer (`aglaia/ImageBuffer.py`). It is **not** called by the live `IntegratedProcessingChain` — that path persists each step to the project `.agl` SQLite DB via `aglaia/storage/persister.py`. The logic below documents the envelope's own write behaviour, used by off-chain helpers.

Decides where to save based on this priority:

1. `options["paths"][collection]` if set.
2. `options["paths"]["root"]` if set → `<root>/<collection>/<stem>.{ext}`.
3. Existing `self.out_dir` (PDF mode), with sibling-folder heuristics:
   - If `out_dir` equals the output root, redirect to its parent + collection.
   - If `collection == "output"`, respect `out_dir` exactly.
   - Otherwise rewrite to `<out_dir.parent>/<collection>`.
4. Fallback: `paths["output"].parent / collection`.

Filename:
- `self.filestem` (or `paths["filestem"]`, or `"capture"`) + optional `_<suffix>`.
- Extension: `.png` if `type == BW`, else `.jpg`.

Before writing, **same-stem conflicts in the target folder are unlinked** (jpg ↔ png hygiene).

Output format:
- `.jpg` — PIL save, RGB or L mode, quality=95, optimize=true, with `dpi=(dpi, dpi)` EXIF.
- `.png` — BW via PIL `'1'` mode (1bpp), or OpenCV `cv2.imwrite` for color.

`executor`: optional `ThreadPoolExecutor` for async writes — only relevant to off-chain `write` callers; the live chain does not use this method.

After a successful write, an `image_event` tuple is pushed on `log_queue` if `event_type` is set:

```python
('image_event',
 raw_path,          # absolute normalized path of the original raw file (walked via parent chain)
 filestem,
 event_type,        # usually the chain step's instance_name
 full_path,         # absolute normalized path of just-written file
 gui_meta,          # meta dict with key normalization
 parent_stem)
```

## Lifecycle examples

### Capture (single page)

```
raw_frame (cv2 BGR)
  → cv2.cvtColor BGR→RGB
  → ImageBuffer(buf=rgb, type=COLOR, dpi=capture_dpi, filestem='mybook_001', scan_id=...)
  → input queue.put(...)
  → worker runs full pipeline in place; persist_step → DB node+image per step
```

### PDF (2-page spread)

```
PDF page → PIL Image (extracted or rendered at median DPI)
  → raw stored as a scan in the project DB
  → ImageBuffer(COLOR, dpi, filestem=stem, scan_id=...)
  → input queue.put(ib)
  → worker pipeline: DPIfixer → SkewFinder → PageDetector
       PageDetector emits buf.children = [child_A, child_B]
       chain persists the parent node (marks it a branch point),
       persists each child node, re-injects each as a DB ref at step 4
  → each child: DPIfixer (300) → Binarizer → SkewFinder → PageDewarper
  → each step persisted as a DB node+image (branch labels A, B)
```

## Pitfalls

- **Always `copy()` before crossing process boundaries**. Copy a buffer before persisting or re-injecting it to avoid mutating the in-flight buffer.
- BW palette preservation: after a non-binarizing step runs on a BW input, the chain re-binarizes the result with `binarize_fixed(127)` so jpg compression artifacts don't accumulate.
- `roi` lives in **parent coordinates** until PageDetector remaps it via `cv2.intersectConvexConvex` (then it's in child coordinates).
- `dpi` is metadata only — the buffer is *not* automatically rescaled when you set it. Use `DPIfixer` (or `rescale()`).
