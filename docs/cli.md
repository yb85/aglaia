# CLI reference

Aglaïa is a subcommand CLI:

```
aglaia [--version] <command> [options] [arguments]
```

`gui` is the **default command** — running `aglaia` with no command (or with a
project path as the first argument) opens the GUI:

```bash
aglaia                 # → aglaia gui            (start window)
aglaia ~/book.agl      # → aglaia gui ~/book.agl (open that project)
```

Commands: [`gui`](#gui), [`run`](#run), [`ocr`](#ocr), [`setup`](#setup),
[`list`](#list), [`plugins`](#plugins), [`server`](#server),
[`version`](#version), and `skill` (print the agent skill file that documents
this CLI). `aglaia --help` and `aglaia <command> --help` print the live
usage.

> `aglaia` is a console script (`pip install aglaia`); from source use
> `uv run aglaia …`. Entry path: `aglaia/__main__.py:run` → `aglaia/cli:run`
> (a Typer app); the commands live in `aglaia/cli/commands/`. The internal
> config layer they build (`CliConfig`, the `--ocr`/`--export` spec parsers) is
> documented in [configuration.md](configuration.md); the implementation plan is
> [subcommand-cli.md](https://github.com/yb85/aglaia/blob/main/docs/subcommand-cli.md).

## Shared options

These apply to both `gui` and `run`:

| Option | Meaning |
|---|---|
| `-p`, `--pipeline NAME\|PATH` | Pipeline name (e.g. `book_curved_x2`) or a `.yaml` path. A bare name is looked up in `<APP_DATA>/pipelines/` first, then in the bundled `aglaia/config/pipelines/`. The bundled files are seeded into the first dir so they can be edited, so an edit wins; every name `aglaia list pipelines` prints resolves. |
| `--workers N` | Pipeline worker processes (overrides config). `0` = auto. |
| `--force-proc` | Reprocess every active scan on open (wipe branches/intermediates). |

## `gui`

```
aglaia gui [PROJECT] [options]
```

Launch the capture GUI (the default command). With no `PROJECT` it opens the
start window; with a `.agl` / PDF / image it opens or ingests that. Falls back to
headless if Qt isn't installed.

| Option | Meaning |
|---|---|
| `PROJECT` | A `.agl` project to open (optional). |
| `--camera-id N` | Capture camera index. |
| `--diagnose-memory` | `tracemalloc` snapshots in the GUI process. |
| shared | `-p/--pipeline`, `--workers`, `--force-proc`. |

```bash
aglaia gui ~/scans/my-book.agl
aglaia gui --camera-id 1 -p book_curved_x2
```

## `run`

```
aglaia run PATHS… [options]
```

Headless batch: ingest → pipeline → (OCR) → (export), no Qt. `run` is **always
headless** — there is no `--headless` flag. `PATHS` is one `.agl` project to
(re)process, **or** one or more PDFs, **or** one or more images to ingest into a
new project.

| Option | Meaning |
|---|---|
| `--ocr ENGINE[:opt…]` | Run OCR. **Requires a value** — use `--ocr auto` for the default (Apple Vision → Surya). e.g. `--ocr surya:lang=fr-FR`, `--ocr mistral:batch`, `--ocr 'openai:base_url="http://localhost:8000/v1":model=NAME'` (any OpenAI-compatible server — [ocr.md](ocr.md#openai-compatible-endpoint-openai)). |
| `--ocr-lang CODES` | `+`-joined BCP-47 codes (e.g. `fr-FR+en-US`) or `auto`. |
| `--export SPECS` | `+`-joined export specs, e.g. `pdf:g4+md`. `textpack[:profile][:ocr=ENGINE][:zlib=ID]` writes the OCR textpack for corpus ([export.md](export.md#ocr-textpack)). `pdf` and `textpack` take **match page size**: `match=1[:exclude="11a,40b-45a"][:valign=auto\|top\|center\|bottom][:halign=left\|center\|right]` ([export.md](export.md#match-page-size-225)). `pdf:layer=auto\|on\|off` — the OCR text layer (`auto`: on when the project has OCR). `md` and `textpack` take `footnotes=numeric\|alphabetic\|off` and `headers=wrap\|inline` (unset → the Markdown card's stored settings). Unknown keys stop the run (#236). |
| `--md-refine BACKEND` | On-device LLM backend for Markdown cleanup, e.g. `apple_fm`. |
| `--project-name NAME` | Name for a new project (default: from the input filename). |
| `--parent-dir DIR` | Parent folder for a new project. |
| `--input-dpi N\|force:N\|auto` | **Images**: DPI for files with none embedded (default 120; `force:N` overrides every input). **PDFs**: the true DPI of the scanned page images — each page renders at the native density of its image and is stamped N. `auto` estimates the DPI from the body-text x-height (±20 %; [gui.md](gui.md#estimating-a-scanned-pdfs-dpi)), for PDFs and images alike; it falls back to the page box (PDFs) or 120 (images) with a warning when there is no text to measure. Without the option a scanned PDF is estimated when its box looks like a placeholder (72/96 points per pixel, or a page under 7 cm or over 45 cm) and read from the box otherwise; a born-digital PDF renders at N (default 200), box trusted. Each PDF prints the DPI chosen, how (given / estimated / page box) and the implied page size. See [Scanned PDFs](#scanned-pdfs-the-input-dpi). |
| `--check-ocr` | Poll + import pending Mistral batch OCR jobs for the project (the raw output JSONL is stored in the `.agl`; jobs imported without it are backfilled), then exit. |
| `--send-to SLUG[+SLUG…]` | After the exports, hand the written files to these export plugins (`aglaia list destinations` shows what is installed). Each plugin gets every file whose format it accepts. A plugin that is missing or unconfigured **fails the run** and names the fix (`aglaia plugins install …` / `aglaia plugins config …`): a batch that "succeeded" without sending is the expensive kind of success. |
| shared | `-p/--pipeline`, `--workers`, `--force-proc`. |

After the pipeline, the run lists the pages a step flagged for review (#249;
[imagebuffer.md](imagebuffer.md#review-flags)) — `Flagged for review: N
page(s)`, then one line per page, `scan 66 B: trap:shear, dewarp:stretch_weak`.
It is information, not an error: a flagged page is exported like any other and
the exit code is unchanged.

```bash
# Open an existing project, run the full pipeline, OCR (FR+EN), export both
aglaia run ~/scans/book.agl -p full \
  --ocr auto --ocr-lang fr-FR+en-US --export pdf:g4+md

# Ingest a PDF into a new project and export a searchable PDF
aglaia run ~/scans/book.pdf --project-name book --ocr auto --export pdf:g4

# Poll a previously-submitted Mistral batch and import results
aglaia run ~/scans/book.agl --check-ocr
```

### Scanned PDFs: the input DPI

A scanned PDF places each page image in a page box that often comes from a
producer default (72 or 96 points per pixel), so a 3 000 px scan claims a 104 cm
page. Import keeps every native pixel and stamps the **true** DPI; the factor
`k = true DPI ÷ box density` is stored per scan (`scans.source_scale`) so the
Fix-input-DPI tab can render the page again.

```bash
# The book was scanned at 400 dpi: say so
aglaia run ~/scans/book.pdf --input-dpi 400 --export pdf:g4
#   book.pdf: 400 dpi (given) — page 19.1 × 26.7 cm

# Don't know: estimate it from the text size
aglaia ocr ~/scans/book.pdf --input-dpi auto --export md
#   book.pdf: 312 dpi (estimated, confidence 0.83) — page 24.4 × 34.2 cm
```

### Option-spec format

`--ocr` and `--export` entries share one **option-spec format** (`parse_spec` in
`aglaia/workers/cli.py`): `name[:token|key=value][:…]`. `:` and `=` are reserved
(quote a value to use them literally). Positional `token`s are flags (e.g.
`pdf:g4` selects the G4 profile, `mistral:batch` selects batch mode); `key=value`
pairs are params (e.g. `apple:lang=fr-FR`). OCR engines receive params via
`OcrEngine.configure(params)`; for PDF the profile is the first token (or
`profile=`); `md:refine=apple_fm` mirrors `--md-refine`. See [ocr.md](ocr.md) and
[export.md](export.md).

Match page size on a PDF or textpack export (#225):

```bash
aglaia run ~/scans/book.agl --export 'pdf:g4:match=1:exclude="11a,40b-45a":valign=auto:halign=center'
```

Every Export-tab option has a key (#236):

| Target | Keys |
|---|---|
| `pdf` | profile (first token: `auto\|g4\|jbig2\|native`), `ocr=ENGINE`, `layer=auto\|on\|off`, `match`, `exclude`, `valign`, `halign` |
| `textpack` | profile, `ocr=ENGINE`, `zlib=ID`, `match`, `exclude`, `valign`, `halign`, `footnotes`, `headers` |
| `md` | `refine=BACKEND`, `ocr=ENGINE`, `footnotes=numeric\|alphabetic\|off`, `headers=wrap\|inline` |

`layer=auto` (the default) adds the OCR text layer whenever the project has
one — not only when `--ocr` runs in the same command, as before. A key a
target does not take, a stray token (`md:g4`) or a bad value stops the run
before anything is processed:

```bash
aglaia run book.agl --export 'pdf:jbig2:layer=on+md:footnotes=off:headers=inline'
```

Quote the exclude list (and the whole spec, for the shell): its commas and
dashes are fine bare, but quoting keeps it one value. A bad `match`, `valign`,
`halign` or exclude-list syntax stops the run before anything is processed; a
label naming no exported page fails that export (`! PDF export failed: …`).
`--send-to` hands over the file written with these options.

## `ocr`

```
aglaia ocr PATHS… [options]
```

OCR documents that **don't need processing** — born-digital PDFs, flat scans —
without the geometric pipeline (no dewarp / binarize / page-split). Each page is
ingested as the raw colour image and OCR'd directly, then exported. Headless, no
Qt, no processing chain. `PATHS` is one or more PDFs/images to OCR into a new
project, **or** one `.agl` to re-OCR an existing project (or, with `--check-ocr`,
poll its pending Mistral batch jobs).

Same options as `run` **minus** `-p/--pipeline`, `--workers`, `--force-proc`
(there is nothing to process): `--ocr` (defaults to `auto` if omitted — OCR is
the point), `--ocr-lang`, `--export`, `--md-refine`, `--project-name`,
`--parent-dir`, `--input-dpi`, `--check-ocr`, `--send-to` — plus one of its
own, `--ocr-dpi`, which overrides the DPI each page is downsampled to before
inference.

```bash
# OCR a clean PDF straight to a searchable PDF + Markdown
aglaia ocr ~/scans/clean.pdf --project-name clean --export pdf:g4+md

# OCR a folder of page images with a specific engine + language
aglaia ocr ~/pages/*.png --ocr surya --ocr-lang fr-FR --export md
```

**Exit status** (`run`): `1` when a page failed in the pipeline. The run lists
the missing pages, still does the OCR and the exports of the others, and then
exits with `1`. Pages flagged for review are not failures. Opening the project
again with `aglaia run project.agl` retries a scan that has no finished page.

**Exit status** (`run` and `ocr`): non-zero when OCR left any page pending —
a page whose engine failed, or one a whole-document engine (Cloud OCR) dropped
because the upload went over the provider's cap (`meta.truncated`). Those pages
are recorded failed, not done, so running OCR again continues them; the run
prints how many came back. Exports still run on what did.

When to use `ocr` vs `run`: reach for `run` when the photos need straightening,
page-splitting, or binarizing; reach for `ocr` when the input is already a clean
page and you only want text out.

## `setup`

```
aglaia setup
```

Interactive first-run setup (CLI-only installs): language, models, defaults.

## `list`

```
aglaia list {pipelines|ocr|exports|destinations}
```

List available pipelines, OCR engines, export formats (`pdf`, `md`,
`textpack`), or installed export destinations with their state (`ready`, or
the settings each still needs).

`list pipelines` reads `<APP_DATA>/pipelines/` — the same directory `-p NAME`
searches first — so every name it prints can be passed to `-p`. It marks a
shipped pipeline that you changed when the app has, or may have, a newer version
([pipeline.md](pipeline.md#the-users-copies-and-upgrades)).

```bash
aglaia list pipelines
aglaia list ocr
aglaia list exports
```

## `plugins`

```
aglaia plugins list [--kind KIND]
aglaia plugins search TERM
aglaia plugins install SLUG_OR_PATH [--kind KIND]
aglaia plugins update [SLUG | --all]
aglaia plugins toggle SLUG [--on|--off]
aglaia plugins remove SLUG
aglaia plugins config SLUG [KEY=VALUE…]
```

Manage plugins without the GUI, in the three kinds a plugin can have:
`processors` (pipeline steps), `ocr` (engines) and `destinations` (where a
finished export goes). `install` takes a registry slug or a local archive;
`update` replaces a plugin in place when the registry has a newer version;
`config` reads and writes its settings, secrets included — the secret goes to
the OS keychain, never to a file. Nothing ships inside the app, so a fresh
install has no plugins at all. See [plugin-store.md](plugin-store.md) and
[destinations.md](destinations.md).

```bash
aglaia plugins install send-to-corpus
aglaia plugins config send-to-corpus base_url=https://corpus.example.org
aglaia run ~/scans/book.agl --ocr mistral:batch --export textpack \
  --send-to send-to-corpus
```

## `server`

```
aglaia server [--host HOST] [--port 4674] [--public-url URL]
```

Run the long-running HTTP job server (needs the `server` extra:
`pip install "aglaia[server]"`). Submit an `.aglbundle` (from aglaia-bridge) or a
PDF and get back a searchable PDF (+ Markdown when OCR is on). Full reference:
[server.md](server.md).

| Option | Meaning |
|---|---|
| `--host HOST` | Bind address (default `127.0.0.1`; use `0.0.0.0` to accept LAN/remote clients). |
| `--port PORT` | Port to listen on (default `4674`). |
| `--public-url URL` | Public base URL for download links in emails, e.g. `https://scan.example.com`. |

On start it prints the bound URL and the admin-panel URL (with the secret).

## `version`

```
aglaia version       # or: aglaia --version
```

Print the Aglaïa version and exit.

## `skill`

```
aglaia skill
```

Prints the **agent skill** — `aglaia/assets/SKILL.md` — to stdout: what each
command is for, which to use in which circumstance, the questions to ask a user
before running anything, DPI arithmetic, engines, exports, plugins, recipes and
gotchas. It is written for an AI agent driving the CLI (Claude Code, etc.), and
printing it from the installed binary means the agent gets the version that
matches the commands it will run. For this repository's own Claude Code
sessions, `.claude/skills/aglaia-cli/SKILL.md` is a symlink to the asset — one
file, nothing to keep in sync. A test walks the Typer app and fails if any
command or long option is missing from the document.

## What changed from the old flat CLI

The old single-command form (`aglaia <workspace_dir> --headless …`) is gone.
Mapping:

| Old | New |
|---|---|
| `aglaia <dir>` (capture GUI) | `aglaia gui <dir>` (or just `aglaia <dir>`) |
| `aglaia <path> --headless …` | `aglaia run <path> …` |
| `aglaia --setup` | `aglaia setup` |
| `aglaia --pipeline-list` | `aglaia list pipelines` |
| `aglaia --ocr-list` | `aglaia list ocr` |
| `aglaia --export-list` | `aglaia list exports` |
| bare `--ocr` (default engine) | `--ocr auto` (the flag now requires a value) |
