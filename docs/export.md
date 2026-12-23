# Export

Aglaïa exports a project to a **searchable PDF** or **Markdown**. Both
read the chosen stage of each visible page from the project DB.

> **Not yet pluggable.** Unlike processors and OCR engines (drop-in
> autodiscovery, no central map), export targets are hardcoded: the allowed
> names in `cli.py` `_parse_export_arg`, the dispatch in
> `headless.py:_run_exports`, and the GUI imports in `MainWindow`. Adding a
> target means editing all three. Making exporters drop-in pluggable
> (`Exporter` base + `@register` + `<APP_DATA>/plugins/exporters/`) is
> tracked in [#1](https://github.com/yb85/aglaia/issues/1).

## PDF (`aglaia/workers/pdf_export.py`)

Each page is encoded by its own colour type, also within one book: a colour
cover keeps its colour and the text pages stay 1 bit. `build_bitonal_pdf`
handles both kinds; `build_native_pdf` makes every page a JPEG.

- **Bitonal (BW)** → `build_bitonal_pdf(rows, out, engine=...)`:
  - `"jbig2"` *(default, smallest)* — lossless JBIG2 via the in-tree
    `aglaia_jbig2` PyO3 wrapper (`encode_page_lossless`), embedded as a
    `/JBIG2Decode` image XObject.
  - `"g4"` — CCITT Group 4 fallback. Used when JBIG2 is unavailable; the
    encoder probe (`from aglaia_jbig2 import encode_page_lossless`)
    degrades gracefully to G4 if the native extension isn't built.
- **Colour / gray** → JPEG (`/DCTDecode`).

Compression mode (`PDFprocessor.create_pdf_from_db`): `"jbig2"` / `"g4"` /
`"native"` / `"auto"`. `jbig2` / `g4` name the codec of the BW pages;
colour and grey pages are JPEGs in both. `auto` is `jbig2` (G4 if it is not
installed). `native` embeds every row as a JPEG regardless of type.

An **invisible OCR text layer** (Helvetica, WinAnsi, render mode 3) is
overlaid per page when OCR results exist, so the PDF is selectable /
searchable while showing the scanned image. PDF object assembly + the
text layer go through `pikepdf` (qpdf); page rendering for previews uses
`pypdfium2` (PDFium).

How the layer is laid out (`pdf_export.ocr_text_lines` / `inject_ocr_layer`):

- **Line engines** (Apple Vision, Surya, …) — one run per recognised line,
  font height 0.8 × the line box, squeezed horizontally (`Tz`) to its width.
- **Mistral** stores a page as one full-page line holding the whole
  Markdown. Its real geometry is `meta.mistral_page.blocks`, in the pixel
  frame of the image *sent* to Mistral (`mistral_page.dimensions`), so each
  block is rescaled to the page frame. Inside a block, the lines are
  **measured on the page image** (`aglaia/workers/ocr_line_geometry.py`,
  #238): a horizontal ink projection gives each line's band, its leftmost
  and rightmost ink give its width (a short last line or an indent gets a
  short box), and the block's words go to the lines in proportion to each
  line's ink width — a break is off by about one word at most on justified
  text. Measured on 40 pages of a real book: line-edge error 1.06 mm median /
  9.96 mm p90 before, ≈ 0.04 mm after. Where the image shows no line
  structure (no ink, more lines than words), the old estimate stays: at
  least the Markdown lines and at least `√(chars · 0.4 · h / w)` lines of
  even length, each the block's width. Markdown markers (`#`, `**`, list
  bullets) are stripped. Only pages with Mistral blocks decode their image
  for this.
- The OCR list is aligned to the **pages actually built**: a colour row that
  cannot be decoded is skipped.

**The export fails rather than ship a layer it could not write** (#149).
With the layer requested, `create_pdf_from_db` raises `OcrLayerError`
(`expected`, `written`, `missing` 1-based page numbers, each named by the
scan the list shows — `271 (scan 149 A)`, #159) and deletes the
file when no page matches a completed OCR run of the selected engine, or
when a page with OCR text got no text on it. A page with no OCR run is not
owed a layer and is not an error. A run stored with a 0 × 0 frame (a batch
imported after its node was replaced, #159) is placed in Mistral's own
`dimensions` frame rather than counted as missing. The GUI shows the message in the status
bar; `--headless` prints `! PDF export failed: …` and counts a failure.

Verification: `tests/workers/test_pdf_ocr_layer.py` reads the text with
`get_text_bounded()` (clipped to the page box, like PyMuPDF and
`pdftotext`). An unbounded read passes on text drawn off the page.

### Match page size (#225)

By default each PDF page is the size of its own image, so a book's page size
jumps from page to page. **Match page size** (PDF card toggle, or
`pdf:match=1` / `textpack:match=1` on the CLI) gives the book one page size
(`aglaia/workers/page_geometry.py`):

- `W` = the largest physical width, `H` = the largest physical height
  (pixels / dpi), **taken independently** — they may come from two different
  pages — over the pages **not excluded**.
- Every non-excluded page gets a `W × H` MediaBox; its image is drawn at its
  own physical size at an offset, through the `cm` matrix of the content
  stream. **No pixel is added**: the image XObject is byte-identical to the
  toggle-off export, so file size and image quality do not change.
- **Exclude list** — pages that keep their own size and are drawn as before (a
  plate, a fold-out). Written in the labels the GUI shows: the scan number
  ("Scan 011" → `11`) plus the page letter of a split scan (`A`, `B`, case
  ignored): `11a` is page A of scan 11, a bare `22` every page of scan 22,
  `40b-45a` an inclusive range in reading order (from the first page the start
  names to the last page the end names). Commas separate entries, spaces are
  ignored. A syntax error disables Export in the GUI and stops the CLI; a
  label that names no exported page fails the export (`ExcludeListError`)
  rather than resize the page it meant to keep.
- **Inspect** (#228) — the PDF card's *Inspect…* button plots every page's
  width × height, marks the pages that set `W` and `H`, and toggles a page in
  the exclude list on click (`page_geometry.page_points` / `matched_size` /
  `toggle_page`, pure). The plot adds a page by appending its label and
  removes only an entry that names that page alone; a page inside a typed
  range (or a bare number covering a split scan) is refused with the entry
  that covers it, so what the user typed is never rewritten. Right-click opens the page
  in the debug viewer (#233).
- **Errors** carry a code (`ExcludeListError.code`, `.params`): the GUI says
  them in the user's language (`ExportTab.exclude_error_text`), the CLI prints
  the English `str()`.
- **Alignment** — vertical `auto | top | center | bottom` (default `auto`),
  horizontal `left | center | right` (default `center`): plain alignment of
  the image inside `W × H`. `auto` is the text-block heuristic
  ([below](#auto-vertical-placement-226)).
- **The OCR layer follows the image.** `inject_ocr_layer` maps the text boxes
  onto the image's *placed* rect, read back from the page's `cm` before
  `/Im0 Do` (`pdf_export.image_rect`), not onto the MediaBox. So it holds for
  every path that builds a PDF — both builders, the textpack's `source.pdf`,
  a send to a destination — and for excluded pages (rect = page).
- Other consumers of OCR coordinates do not read PDF page coordinates: the
  Markdown export works in the OCR page frame (image pixels), and the
  textpack's raw Mistral output is in the frame of the image sent to Mistral.
  Neither changes with this option — but a tool that maps the textpack's raw
  Mistral blocks onto `source.pdf` pages by the MediaBox would be off by the
  offset when it is on.

#### Auto vertical placement (#226)

`valign=auto` lines the text blocks up from page to page
(`aglaia/workers/page_auto_align.py`, pure: `plan_vertical_offsets(pages,
page_h)`). A heuristic, not a measurement.

- **Input per page**: the text box — the union of the OCR line boxes when an
  OCR run exists (lines of fewer than two characters dropped; a Mistral page
  with no block geometry does not count), else the image's ink (gray < 110,
  2 × 2 opening against specks, 3 % border ignored) — and, when the page
  detector cut the page out of a scan, where its text started in that scan
  (`parent_crop_xywh` of the `PageDetector` ancestor node, at that node's
  dpi).
- **Classes**: *empty* (no box, or under 2 % of the page high), *full* (text
  height ≥ 0.85 × the 75th percentile of text heights), then against the
  local top reference: *chapter head* (starts more than max(10 % of that
  height, 3 tol) below it), *short* (starts within 3 tol of it), *unknown*.
  Classification runs in the scan frame when most pages know their origin —
  a page cut tight to its text starts at its image top whatever it looked
  like on paper — else in the image frame.
- **Top reference**: the text tops of full + short pages as a
  piecewise-constant series over reading order. Tolerance `tol` = max(4 pt,
  1.2 % of the median page height ≈ 3 mm); an off value is an outlier and
  keeps its run's offset; a new run starts only when 3 consecutive values
  agree on a new level (the book moved). A first value that opens a run of
  one joins the next run.
- **Magnets**: full / short pages put their run's top on one output line `T`
  (the median of where the run's top lands with the page centred). Pages
  that start low (*chapter head*) sit on a magnetic grid. Text that runs down
  to where a full page ends (within the same max(10 %, 3 tol) margin) puts its
  bottom on the output bottom line when that is stable (60 % of the full pages
  end within `tol` of the median), else keeps the run's offset plus the drop it
  had in the scan. Text that ends earlier (a title page, a copyright page) has
  its centre pulled to the nearest of ¼, ½, ¾ of the full text block
  (`CENTRE_MAGNETS`), so a book's title pages all sit at one height. The top and the foot
  have priority: text within 10 % of either goes there even when a quarter is
  nearer. Empty / unknown pages copy the next
  decided page's offset, else the previous one's.
- **No crop**: the gap is clamped to `[0, H − h]`; a page clamped by more
  than 5 % of `H` is centred instead. Horizontal placement is the chosen
  `halign`.
- A summary goes to stderr: `[pdf_export] auto valign (classified in the
  scan frame): 1 top run(s) [p1-278@12.2]; chapter=4 full=207 short=58
  unknown=9; bottom unused; clamped 0, centred 1`.

Limits. Placing by the scan position is not done: the crop jitters by a few
mm between facing pages (measured 4 mm IQR on a real book, against 0.2 mm for
image-frame tops). An image already as tall as the page cannot move (a
chapter head in a page-sized image is centred, counted). `H` is the tallest
page: one mis-cropped page as tall as two makes every page tall — exclude it.
The ink fallback sees a page number or a running head as text.

One options object, `page_geometry.MatchPageSize`, carries the choice from
the PDF card (`ExportTab.match_page_options()`) or the export spec
(`cli.match_page_from_params`) to `create_pdf_from_db(match_page=…)` and
`write_textpack(match_page=…)`, which resolve it to a `Layout` for
`build_native_pdf` / `build_bitonal_pdf`. A destination plugin never builds a
PDF — it is handed the file these wrote — so a send gets the same pages.

> The macOS, Windows and Linux apps all ship the JBIG2 encoder. A source
> install has it only when synced with `--extra jbig2` (it compiles the Rust
> crate, so it needs `cargo`), and the PyPI package never does. See [distribution.md](https://github.com/yb85/aglaia/blob/main/docs/distribution.md);
> the encoder is credited in [../ABOUT.md](../ABOUT.md).

## Markdown

`write_markdown` turns OCR text into free-flowing Markdown (headings,
paragraphs, dehyphenation, footnotes, lists, cross-page merge). Full
heuristics in [markdown_export.md](./markdown_export.md).

## OCR textpack

`aglaia/workers/textpack_export.py` (#148). One archive for corpus: the
searchable PDF, its text page by page, and the raw OCR response — the format
corpus reads (`docs/OCR-TEXTPACK.md` in yb85/corpus; reference writer
`corpus/cloud_ocr.py`). Names and keys are corpus's contract: do not vary them.

```
<stem>_OCR.textpack                (zip, written to .partiel then renamed)
└── <stem>_OCR.textbundle/
    ├── info.json                  TextBundle v2 + "corpus" block
    ├── text.md                    <!-- page N --> before each PDF page
    └── assets/
        ├── source.pdf             searchable PDF — fixed name, ZIP_STORED
        └── mistral-<job>.jsonl    raw batch output, byte for byte, per job
```

- **`<stem>`** — the original PDF's stem when every scan comes from one
  imported PDF (`scans.source_ref = <file>#<page>`); otherwise the project
  slug. `corpus.scan_source` is that file name (or the slug).
- **One pass, no drift.** `create_pdf_from_db(..., layer=…)` reports the OCR
  result it laid on each PDF page; `text.md` is rendered from that exact list
  (`md_export.markdown_pages`: same Mistral post-processing and line
  renderers as the Markdown export, but no cross-page paragraph merge, so page
  N of `text.md` is page N of `source.pdf`). A page without OCR still gets its
  marker, with no text.
- **Refusals.** An OCR layer that cannot be written raises `OcrLayerError`
  (#149) — corpus must not receive an unsearchable `source.pdf`. A Mistral
  batch job whose raw output is not stored raises `TextpackError`; run
  `aglaia run <file>.agl --check-ocr` to backfill it (#147).
- **`info.json`** — `version: 2`, `type: net.daringfireball.markdown`,
  `transient: false`, `creatorIdentifier: cc.bibli.corpus.ocr`,
  `cc.bibli.corpus.ocr: {version, stem}`, and `corpus`:
  `scan_source`, `zlib_id` (when given), `double_page` (a scan split into
  several layouts), `date`, and `ocr` — the provenance keys of the reference
  writer: `engine` (`mistral-ocr` for Mistral, else the engine name), `model`,
  `mode` (`batch` / `sync` / `local`), `jobs`, `requests` (`[]`), `pages`,
  `page_numbers` (`null`: every page of `source.pdf`), `pages_document`,
  `tokens` (`null`), `billed_pages` (sum of `usage_info.pages_processed` in the
  raw outputs), `cost_usd` + `cost_basis` (batch $2/1000 on billed pages),
  `submitted_at` / `completed_at` (ISO 8601), `source_sha256` (of the
  original PDF when still on disk), `tool` (`aglaia <version>`), `raw_assets`.

Surfaces: the Export tab's **OCR textpack** card (enabled with OCR, uses the
JBIG2 toggle and the OCR-layer selector); a destination plugin that accepts
`textpack` offers it in its *Export as* picker (send-to-corpus); CLI
`--export textpack[:g4|jbig2|native|auto][:ocr=ENGINE][:zlib=ID]`, with
`--send-to` handing the archive on.

## What gets exported

Only **visible** pages of **non-deleted** scans: queries filter
`scans.deleted_at IS NULL AND branches.trashed_at IS NULL`. Per-page
visibility is the eye toggle (see [gui.md](./gui.md)); each page exports
its currently-chosen stage.
