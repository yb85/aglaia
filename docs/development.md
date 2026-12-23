# Development

## Environment

- Python 3.12 (`.python-version`). `<3.13` constraint in `pyproject.toml`.
- `uv` for dependency management. Lockfile: `uv.lock`.

```bash
uv sync                                  # install all deps into .venv
uv run python -c "import cv2, doxapy, PySide6, pikepdf"   # sanity check
```

`[tool.uv] override-dependencies` keeps `opencv-python` out: `page-dewarp` and
`mlx-vlm` require it, but it writes into the same `cv2/` folder as our
`opencv-python-headless` (#361). An environment synced before that change loses
`cv2/` when uv removes the package. Repair it once, with your usual extras:

```bash
uv sync --extra … --reinstall-package opencv-python-headless
```

## Runtime requirements

- **macOS** at runtime only for the `apple_vision` page-detector backend and the Apple OCR engines. Voice control is Vosk, offline and cross-platform. Off macOS, `PageDetector` resolves to DBnet or EAST, so the default pipeline runs — install a layout model first (`aglaia setup`).
- **Dewarp**: the LM solver (`aglaia/processors/lm_solver.py`), NumPy on the CPU, about 0.25 s per page. No JAX, no GPU. `--extra cuda` is for vLLM-served VLM OCR only.
- **`model/` / `models/`** dirs hold downloaded ML weights (Surya / EAST / DBNet). Gitignored; managed via the `models_dir` config key (Settings → Models), default `<APP_DATA>/models`.

## Running

Quick smoke test (single SkewFinder step, synthetic image):

```bash
uv run python tests/test_processing_chain.py
```

Capture GUI (needs a camera at `--camera-id 0` by default):

```bash
uv run aglaia gui /tmp/test_scans
```

Headless batch (PDF import lives in the GUI import panel; CLI batch
reprocesses an existing project):

```bash
uv run aglaia run /tmp/test_scans.agl -p book_curved_x2
```

## Module map (quick reference)

| Concern | File |
|---|---|
| Buffer envelope + write | `aglaia/ImageBuffer.py` |
| Processor interface | `aglaia/processors/abstraction.py` |
| Processors | `aglaia/processors/*.py` |
| Chain abstractions | `aglaia/workers/chain_abstraction.py` |
| Active chain | `aglaia/workers/IntegratedProcessingChain.py` |
| Initializer (args, factory, template eval) | `aglaia/workers/Initializer.py` |
| Camera calibration | `aglaia/workers/Calibrator.py` |
| PDF I/O | `aglaia/workers/PDFprocessor.py` |
| GUI process bridge | `aglaia/workers/ProcessMonitor.py` |
| GUI main window | `aglaia/gui/MainWindow.py` |
| GUI per-scan widget | `aglaia/gui/ScanItemWidget.py` |
| Webcam thread | `aglaia/gui/WebcamThread.py` |
| Voice recognition | `aglaia/gui/VoiceWorkerVosk.py` |
| CLI (Typer app + subcommands) | `aglaia/cli/` |
| Project database | `aglaia/storage/` (schema in `schema/*.sql`) |
| Per-user dirs, config DB, plugins | `aglaia/app_data/` |
| Plugin façade (the only public API) | `aglaia/plugin_api.py` |
| Export destinations | `aglaia/workers/destinations.py` |
| OCR textpack export | `aglaia/workers/textpack_export.py` |
| Capture shortcuts | `aglaia/gui/keybindings.py`, `KeybindingDialog.py` |
| Per-page manual tuning | `aglaia/gui/DebugViewerTab.py`, `DebugEditCanvas.py` |

## Adding a processor

See `docs/processors.md` — "Writing a new processor". One step:

1. Drop a new file in `aglaia/processors/` with an `AbstractImageProcessor`
   subclass declaring `OPTIONS` (and an optional `OPTION_CLASS`). The
   registry (`aglaia/processors/registry.py`) auto-discovers it — there is no
   `OPTION_MAP` / `PROCESSOR_REGISTRY` to edit.

## Multiprocessing constraints

`set_start_method("spawn", force=True)` is enforced by both entry scripts. Consequences:

- Everything queued must be picklable. `ImageBuffer` is (numpy + dict). Pipeline option dataclasses must be too — that's why YAML lambdas are wrapped in `TemplateEvaluator` (picklable) instead of lambdas.
- Imports happen in each worker on spawn. Avoid expensive top-level imports in any module that the processor registry imports. pyobjc / MLX only load when actually used.
- OpenCV uses its defaults; if many workers contend, consider `cv2.setNumThreads(1)` explicitly.

## Logging / debugging

- Workers log via `log_queue` (no stdout in workers — use queue tuples).
- Main process drains via `ProcessMonitor` (GUI) or an inline loop (headless CLI). Rich `Console` prints everything.
- `('timing', stem, dims, dpi, proc_name, ms, success)` events come out per step — useful for spotting slow stages. Look for `log_warning` lines.
- `--debug` flag forwards to processors that opt in (currently `PageDewarper`).

## Testing

`pytest` is configured (`[tool.pytest.ini_options]` in `pyproject.toml`, `testpaths = ["tests"]`); run the suite with `uv run pytest`. Tests live under `tests/` (processors, storage, GUI, plugins, …).

`tests/test_processing_chain.py` is the integration smoke test: it builds a 1-element Integrated chain with `SkewFinder`, feeds a synthetic skewed line, and waits for the corresponding `image_event`.

**CI runs only for a release** (#314). `ci.yml` (Linux + Windows suite) does not run on push or pull request, to save Actions minutes: `publish.yml` calls it on a version tag (`v*.*.*`) and waits for it, so a red suite does not reach PyPI. In `release.yml` each platform's build runs the suite itself before it packages anything. The local checks — `uv run pytest`, `uvx ruff check`, `mypy` — are the gate before a push. To test a branch on the runners, start CI by hand: `gh workflow run ci.yml --ref <branch>`. Add `-f macos=true` for a macOS run too: it is not part of the gate, because a macOS runner may never start.

## A/B a pipeline change (measure the output, not the objective)

`scripts/ab_pipeline.py` runs the real CLI once per variant over the committed
fixture corpus and prints a comparison. Every dewarp decision on record was
made with it — retiring the twist/spline sheet models, adopting the
principal-point DOF, sizing the spine-curl grid.

```bash
uv run python scripts/ab_pipeline.py \
    --variant "shipped:" \
    --variant "flat-camera:PageDewarper.principal_point=false" \
    --variant "no-gamma:PageDewarper.spine_gammas="
```

Each `--variant` is `label:Processor.option=value[,…]`; an empty override list
runs the pipeline as committed. Output is mean / median / worst deviation of
the output text baselines from a straight line, ms/page, and a per-page column.

**Use it whenever a change claims to improve output quality.** A green test
suite says a change didn't break anything; it says nothing about whether the
change is *better*. Four habits, each of which caught a real bug here:

1. **Score the output, not the objective.** A fit is judged by its objective,
   and the objective cannot see a bad page — a spine-curl γ at the grid edge
   beat γ = 0 on objective while producing a remap that blew the out-of-bounds
   gate. Only the rendered page tells you.
2. **Distrust a suspicious tie.** Two variants scoring *identically* is
   evidence of a bug, not of equivalence. That is how the `page_side` drop
   surfaced: `TrapezoidalCorrection` returns a fresh `ImageBuffer` and was
   dropping the meta one step before `PageDewarper` read it, so every
   binding-side feature had been silently inert — including `flat_spline`'s
   own defining features. The A/B before that fix was measuring two
   handicapped things and would have justified the wrong conclusion.
3. **Check pages in == pages out.** The harness compares `PageDetector`
   children against `PageDewarper` nodes and exits 2 on a mismatch. That
   column is how #64 surfaced — pages vanishing from slow runs with no node,
   no error and exit code 0. A quality metric averaged over the pages that
   *survived* would have looked fine.
4. **Re-measure after a refactor that should change nothing.** The
   twist/spline retirement was verified by re-running the whole corpus and
   getting the same aggregate and per-page numbers, which is a much stronger
   statement than "the tests still pass". Expect *equal*, not *bit-equal* —
   see the noise floor below.

Numbers quoted in commits and `docs/processors.md` come from this harness, so
they are reproducible — and re-runnable when you doubt them.

**How much delta to believe.** The dewarp itself is deterministic per page
since #250 (fixed curl seeds, no state carried between pages), so worker
count and completion order no longer move a result. Before that, a
worker-local warm-start ring made repeat runs drift by ~0.002 px. Treat
sub-1% differences as noise and re-run before believing one; the gaps that
decided anything here (0.92 vs 1.65 px) are far outside it.

## Geometry harness: measure trap + dewarp against ground truth

`ab_pipeline.py` scores one number — how straight the output baselines are —
and that number is saturated: it barely separates a good dewarp from a bad
one, is blind to horizontal scale, and false-alarms on dot-leader index pages.
`scripts/geometry_harness.py` (#251) measures the geometry of
`TrapezoidalCorrection` + `PageDewarper` itself. **Run it before and after any
change to either step** (#252 and later):

```bash
uv run python scripts/geometry_harness.py --json before.json     # on main
uv run python scripts/geometry_harness.py --compare before.json  # on your branch
uv run python scripts/geometry_harness.py --set PageDewarper.slope_emphasis=0 \
    --compare before.json                                        # an option A/B
uv run python scripts/geometry_harness.py --only synthetic -k curl  # a subset
```

The default command runs three parts and prints one report:

1. **Synthetic pages, ground truth in mm** (in-process, ~25 s). 13 committed
   scenes (`default_scenes()`): a text page on a known surface — spine curl,
   cylinder bow, outer-top corner lift, outer-edge press — photographed by a
   pinhole at a known pose (pitch 0–12°, yaw 0–5°, one with 1° roll), both
   bindings, justified / centred / ragged layouts. The renderer ray-casts each
   crop pixel onto the surface, so it knows the flat page position (u, v) of
   every pixel. The **real** steps `pages_bw → pages_deskew → pages_trap →
   pages_dewarp` of the pipeline YAML run on those pixels; every output pixel
   is then traced back through the transforms the steps stamped
   (`forward_transform` of their `replay_params` — the geometry replay fuses)
   to its true (u, v). After the best **similarity** (anything beyond
   rotation, uniform scale and shift is an error), the report gives RMS and
   max error in x and y over the text block, the same in its **gutter third**,
   and the share of the text block that reached the output. Each scene runs on
   fresh processors (no warm start), so the numbers are deterministic.
   The two non-cylindrical scenes (`corner_lift`, `edge_press`) are outside the
   production model's family: they measure graceful degradation.
2. **Fixture corpus** (the real CLI, ~15 s; needs a layout model — skipped
   without one, as on CI): the legacy baseline deviation (the regression gate
   for the "0.923 px" of `docs/processors.md`), plus per page the **margin
   verticality** (tilt of the justified text margins in the output),
   **horizontal-scale uniformity inside the text-line support** (`jx`, p98/p2
   of the dewarp's local x-scale over the cells covered by text lines; ≈ 1.0–1.3
   healthy), the **review flags** of #249 (T1 implausible quad, D1/D2 weak-page
   curl or stretch, D3 extreme stretch) and trap / dewarp p50 ms.

   It also reports the **glyph ruler** (#320, `aglaia/processors/glyph_ruler.py`),
   on synthetic and `--real` pages too. The same letter must have the same size
   everywhere, so look-alike letters are compared across the page. `gx` is the
   horizontal error in mm that uneven letter widths imply. `gv` is the change
   of letter size from the top of the text to its bottom, in %: what a wrong
   pitch leaves. Font-size steps (footnotes, quotations, headings) are cut into
   blocks and do not count. This is the only real-page number that sees the
   horizontal scale of the text. It is blind to a shear and to an aspect error
   (a page evenly too wide or too narrow), so read it **with** the margin tilt,
   never alone. A page with fewer than ~200 separate letters has no reading.
3. **Replay stamps.** A digest of the replay geometry rebuilt from the
   stamps committed in `tests/fixtures/geometry/replay_stamps.json` (12 trap,
   3 dewarp, from a fixture run). **An old stamp must replay bit-identically**:
   if a change moves the digest, already-processed projects will re-render
   differently. The digest is float bytes, so compare runs on one machine and
   one lockfile only.

**Real projects (opt-in).** `--real a.agl [b.agl …]` scores your own
projects with the same per-page metrics, from their **stored** outputs
(nothing is re-processed). They are opened **read-only** (`?mode=ro`) and are
never written. Pages carrying a user **manual quad** are the one exception to
"nothing re-processed": `TrapezoidalCorrection` is re-run in memory on the
stored trap input, and its automatic keystone is scored against the user's
(the user's quad is the ground truth), in mm after a similarity. The report
scores what is stored, so a page the user already corrected scores its
corrected output and carries no flag. It also lists the flagged pages and a
stamp digest per project — run `--real`
with `--json` before a change and `--compare` after it to check that the
project's old stamps still replay identically. Count ~0.3 s per page.

**A/B on raw captures (opt-in, #322).** `--real` scores what is stored; `--ab`
re-runs. It takes `--sample` (10) random raw captures per project, runs them
in memory from the first step through `--pipeline` (A) and `--ab` (B), and
compares the metrics page by page. The steps both pipelines share run once, so
both get the same detected pages. Projects are opened read-only. Needs a
layout model; ~1 min for 90 captures on 16 processes.

```bash
uv run python scripts/geometry_harness.py --ab book_curved_joint --real a.agl b.agl
# the same pipeline, one option changed
uv run python scripts/geometry_harness.py --ab book_curved_x2 \
    --ab-set PageDewarper.slope_emphasis=0 --real a.agl
```

*Measured (2026-12-22): trap + dewarp (A) against the joint step (B)*, 90
captures of 18 books, 178 pages. 163 pages (92 %) take the joint fit; the rest
fall back (no margins 5, pose 4, weak 2, focal 2, margins 1, failed 1).

| | A median | B median | A p90 | B p90 | B better | B worse |
|---|---|---|---|---|---|---|
| glyph x error, mm | 0.275 | 0.098 | 0.547 | 0.185 | 87 % | 1 % |
| glyph size change, % | 0.72 | 0.48 | 2.26 | 1.80 | 28 % | 14 % |
| margin tilt, deg | 0.27 | 0.30 | 0.98 | 1.01 | 13 % | 20 % |
| baseline deviation, px | 1.11 | 1.09 | 1.31 | 1.35 | 3 % | 5 % |
| time, ms (16 processes) | 914 | 1430 | 1265 | 2093 | | |

The fitted camera distance is 321 mm at the median (5–95 %: 221–452 mm), so
the 300 mm prior of `camera_distance_mm` is well centred.

`AGLAIA_GEOMETRY_HARNESS=1 uv run pytest tests/test_geometry_harness.py`
adds the opt-in synthetic gate (fails if the mean error rises more than 10 %
above the baseline below); the default suite only runs the harness's fast
self-tests (~2 s).

**Baseline** (2026-12-22, `main` at `bf3aa96`, `book_curved_x2`,
linux-x86_64). Synthetic, mm after similarity:

| scene | rms | max | rms x | rms y | gutter rms | trap |
|---|---|---|---|---|---|---|
| flat_frontal | 0.049 | 0.154 | 0.031 | 0.038 | 0.058 | bbox |
| flat_pitch8_yaw3 | 0.439 | 0.782 | 0.370 | 0.237 | 0.503 | bbox |
| curl_mild | 0.304 | 0.636 | 0.256 | 0.163 | 0.369 | bbox |
| curl_default | 0.368 | 0.683 | 0.308 | 0.201 | 0.447 | bbox |
| curl_strong | 0.528 | 1.702 | 0.468 | 0.246 | 0.650 | bbox |
| curl_pitch12 | **1.719** | **4.974** | 1.073 | 1.344 | 1.691 | bbox |
| curl_yaw5_roll1 | 0.387 | 0.702 | 0.324 | 0.211 | 0.454 | bbox |
| curl_left_page | 0.348 | 0.736 | 0.294 | 0.186 | 0.440 | bbox |
| bow_cylinder | 0.247 | 0.592 | 0.246 | 0.027 | 0.232 | bbox |
| corner_lift | 0.431 | 0.885 | 0.351 | 0.249 | 0.508 | bbox |
| edge_press | 0.338 | 0.677 | 0.287 | 0.179 | 0.422 | bbox |
| centred_layout | 0.648 | 1.807 | 0.413 | 0.499 | 0.657 | fallback |
| ragged_layout | 0.576 | 1.605 | 0.372 | 0.440 | 0.589 | bbox |
| **mean / worst** | **0.491** | **4.974** | | | **0.540** (mean) | |

Fixture corpus: baseline deviation mean **0.970 px**, worst 1.278 (12/12
pages, none lost); margin tilt median 0.10°, worst 1.52°; `jx` in support
median 1.11, worst 1.28; 0 review flags; p50 trap 142 ms + dewarp 552 ms
(synthetic, in-process: 115 + 388 ms).
Replay-stamp digest `e588e8e4df41950b` (15 stamps).

Read these numbers knowing two things. The fixture mean is **0.970 px here
against the 0.923 px recorded in `docs/processors.md`** on this unchanged
code. That figure came from another machine (on macOS `PageDetector` can
resolve to `apple_vision`, which crops the pages differently), so a baseline
is per machine: record your own on `main` before judging a branch. And the synthetic flat-frontal
floor (0.05 mm) is the binarizer and pixel quantisation, not geometry —
differences below ~0.02 mm on a scene are noise.

## Headless UI debugging (no display / camera)

Three layers let you inspect + drive the app without a screen, camera, or the
startup dialog — useful for CI smoke shots and agent-driven UI debugging:

1. **Logic / data corners — headless CLI.** `aglaia run <img|pdf|.agl>
   -p <pipeline> --ocr <engine> --export pdf+md --md-refine apple_fm` creates
   a project, imports, processes, OCRs and exports without Qt. Inspect the
   resulting `.agl` DB or output files. Covers import / process / pipeline swap /
   OCR engines / export.
2. **Widget visual corners — `debug/ui_shot.py <scene>`.** Renders one seeded
   widget (CaptureTab, ExportTab, the capture-mode status bar, …) to a PNG
   offscreen. `QT_QPA_PLATFORM=offscreen uv run python debug/ui_shot.py list`.
   Add a scene function for whatever widget you're debugging.
3. **Full populated GUI — `AGLAIA_UI_SHOT_DIR`.** `aglaia <project.agl>` opens
   in project mode with no startup dialog, so
   `QT_QPA_PLATFORM=offscreen AGLAIA_UI_SHOT_DIR=/tmp/s uv run aglaia gui
   project.agl` screenshots the whole window + each sidebar tab into `/tmp/s`
   then quits (`AGLAIA_UI_SHOT_TABS=pipeline,export` limits which). Faithful view
   of the real app loaded with real data.

4. **Scripted GUI flows — scenarios.** `AGLAIA_UI_SCENARIO=debug/scenarios/<x>.py`
   runs a scenario against the live `MainWindow` (it gets a `Driver` with
   `shot()`, `tab()`, `pump()`, `wait_until()`), then quits. A **fake camera**
   (`AGLAIA_FAKE_CAMERA=/path/img.jpg`) feeds a still image as the live camera,
   so even the capture → pipeline flow runs with no hardware. Run all at once:

       uv run python debug/run_scenarios.py <project.agl>   # → /tmp/ui_scenarios/<name>/

   Shipped scenarios: `tour` (every tab), `corners` (Settings, Model Downloader,
   Pipeline editor), `capture_flow` (fake camera → activate → capture → process).
   Add `debug/scenarios/<name>.py` with `def run(d): …`.

**GUI vs headless split.** Use scenarios for *visual / interaction* corners
(tabs, dialogs that `show()`, capture preview, editor render). Use the headless
CLI for corners that hit a **blocking save-dialog** or need a **verifiable
result** — export (`--export pdf+md`), OCR (`--ocr <engine>`), and changing a
**pipeline element value** (edit the YAML, run headless, check the DB/output).
The GUI pipeline editor is a deep custom-widget tree; drive value *changes* via
YAML+headless, screenshot the editor only to check it renders.

Hard limits (need real hardware): live Continuity-Camera pixels, actual Apple
Vision / Speech recognition output, true macOS compositing.

## Duck-typing helpers

- `ImageBuffer.binarize() / detectLayouts() / dewarp()` — duck-typing
  convenience methods. Prefer the processor classes; note `binarize()` is
  used by `inspect_binarization.py`, so don't delete it blindly.

## Conventions

- All numeric pixel/length quantities are in **DPI-aware millimeters** where possible (`margin_mm`, `square_size_mm`). Convert with `px = int((mm / 25.4) * dpi)`.
- Results are persisted to the SQLite-backed project (`aglaia/storage/`), not to filesystem step folders. The `NN_` step prefix (used for timing rows / pipeline-preview labels) is generated automatically — don't put it in the YAML `name:` field.
- Buffers crossing process boundaries must be `.copy()`'d (or about-to-be-finalized).
- New CLI flags should default from `DEFAULT_ARGS` and be overridable in YAML `args:` blocks.

## Useful one-liners

```bash
# Print effective pipeline definition (with templates resolved literally)
uv run python -c "from aglaia.workers.Initializer import load_pipeline_def; from pprint import pp; pp(load_pipeline_def('aglaia/config/pipelines/book_curved_x2.yaml'))"

# Dump current calibration
uv run python -c "from aglaia.workers.Calibrator import load_calibration; from pprint import pp; pp(load_calibration())"

# List doxapy binarization algorithms
uv run python -c "import doxapy; print([a for a in dir(doxapy.Binarization.Algorithms) if not a.startswith('_')])"
```
