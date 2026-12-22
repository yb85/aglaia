# OCR engines

OCR runs **off-chain** (after the pipeline), driven by `OcrWorker`
(`aglaia/workers/OcrWorker.py`). Engines live in `aglaia/workers/ocr/` behind a
common interface, selectable per document from the OCR tab.

## Engine interface (`aglaia/workers/ocr/engine.py`)

Subclass `OcrEngine`:

```python
class OcrEngine:
    name: str            # registry key
    display: str         # UI label
    description: str     # ≤80-char tagline for the picker
    available: bool      # True once deps loaded

    def recognize(self, image_rgb, languages, *, src_dpi=None) -> OcrResult: ...
    def recognize_batch(self, images_rgb, languages, *, src_dpis=None): ...  # optional
```

`OcrResult` is a JSON-serialisable dict (`engine`, `languages`, `page_w/h`,
`lines[]` with `text` / `bbox` / `confidence` / optional `quad`, `meta`)
and lands in `ocr_runs.result_json`.

Registration is by decorator — `@register` adds the class to
`ENGINE_REGISTRY`; `get_engine(name)` instantiates it. The OCR tab is
populated straight from the registry, so a [drop-in OCR
plugin](./processors.md) appears automatically.

## Bundled engines

| Engine (`name`) | Where | Notes |
|---|---|---|
| **apple_docs** | on-device | structured document OCR — recovers page (headings, blocks, reading order); the right choice for **Markdown** |
| **apple_vision** | on-device | line-based `VNRecognizeTextRequest`, Latin-first, **no page** — good for the searchable-**PDF** text layer, not for Markdown structure; **default** |
| **openai** | any OpenAI-compatible server (local or hosted) | the **maintained** VLM engine: any model, set by URL + name — see [below](#openai-compatible-endpoint-openai) |
| **surya** | on-device | Qwen-VL served via `mlx-vlm`; `whole_doc`. **Frozen** — bug fixes only, see `openai` |
| **glm** | on-device | VLM served via `mlx-vlm`. **Frozen** — bug fixes only, see `openai` |
| **unlimited** | on-device | Baidu Unlimited-OCR (MLX port, in-process); whole-doc, per-page (window=1), DPI-independent. **Not offered to users yet** — the q4 weights it needs are unpublished, so the card reads *(missing)* on every machine but a developer's. Registered and benchmarked (see [ocr-benchmark](ocr-benchmark.md)); left out of the user-facing engine list until the model ships. |
| **mistral_cloud** | cloud | Mistral Document AI over HTTPS; reads any script; footnote + header/footer post-processing |

## OpenAI-compatible endpoint (`openai`)

`aglaia/workers/ocr/openai_endpoint.py` (#244). New document VLMs appear faster
than Aglaïa can wrap each one, so this engine takes the model out of the code:
point it at any server that speaks the OpenAI `/v1/chat/completions` API —
vLLM, SGLang, LM Studio, Ollama, llama.cpp `llama-server`, or a hosted
provider (OpenRouter, a cloud vendor's OpenAI-compatible route) — and name the
model. A new model is a settings change, not a release.

**It is the VLM OCR engine maintained from now on.** `surya`, `glm` and
`unlimited` stay available but are frozen: no new model wrappers, bug fixes
only. Removing them is a later issue, once `openai` covers their models.

It subclasses `OpenAiCompatVlmOcr` (`openai_compat.py`) and keeps its page
loop, DPI downsample, prompt + language hint and output parsing. It replaces
only the server: `_serve()` returns the configured endpoint instead of
starting a `LocalVlmServer`, and `_chat_completion()` adds the key, the
headers, the timeout and error translation.

### Settings

Declared as `Field`s (`CONFIG_FIELDS` / `SECRET_FIELDS`) and stored like a
destination plugin's: config in `<APP_DATA>/plugins/data/builtin-ocr-openai/`,
secrets in the OS keychain (plaintext `.env` fallback, as for every plugin).
The GUI draws the form with the generic plugin settings dialog, opened from
**Settings…** on the engine's OCR card (the tab detects any engine that
declares `CONFIG_FIELDS`, not this name). **Test connection** calls
`GET …/models` and checks that the model is listed; it sends no page.

| Key | Meaning |
|---|---|
| `base_url` * | API root, e.g. `http://localhost:8000/v1`. `http://host:port`, `…/v1` and `…/v1/chat/completions` are all accepted. |
| `model` * | Model name as the server knows it (its `/v1/models`). |
| `prompt` | Sent with each page; the OCR languages are appended. Default: transcribe to Markdown. |
| `system_prompt` | Optional system turn; left out when empty. |
| `output` | `auto` (detect HTML) · `markdown` · `html`. Markdown may carry `<\|ref\|>…<\|det\|>` grounding boxes, which become the PDF text layer; without them a page gets one page-spanning line. |
| `temperature` | Default `0`. |
| `max_tokens` | Default 8192; `0` leaves it out (put `max_completion_tokens` in `extra_body` for APIs that want it). |
| `timeout_s` | Per page, default 600. |
| `extra_body` | JSON object merged into every request, last — e.g. `{"top_k": 1, "repetition_penalty": 1.1, "chat_template_kwargs": {…}}`. `repetition_penalty` is not sent by default: the OpenAI API refuses it. |
| `api_key` (secret) | Sent as `Authorization: Bearer …`. `AGLAIA_OPENAI_API_KEY` in the environment wins. |
| `extra_headers` (secret values) | Any extra header a gateway needs (`HTTP-Referer`, `X-Title`, an access-proxy token). An explicit `Authorization` header replaces the bearer key. |

The output is cleaned before parsing: a leading `<think>…</think>` block and a
single enclosing code fence (```` ```markdown … ``` ````) are removed — general
chat models add both.

### Command line

Every key above except the two secrets can be given in the `--ocr` spec, for
this run only (it overrides what is stored). URLs contain `:`, so quote them:

```bash
aglaia ocr ~/pages/*.png --export md \
  --ocr 'openai:base_url="http://localhost:8000/v1":model=zai-org/GLM-OCR'
# hosted: key read from another variable, one extra header as JSON
aglaia ocr book.pdf --export md --ocr \
  "openai:base_url='https://openrouter.ai/api/v1':model=VENDOR/MODEL:api_key_env=OPENROUTER_API_KEY:headers='{\"X-Title\":\"Aglaia\"}'"
```

`api_key_env=NAME` reads the key from that variable; `headers=` takes a JSON
object; `timeout=` is accepted for `timeout_s`. With no stored settings and no
spec, the engine is unavailable and the CLI says which keys are missing.

### Errors

Connection refused, HTTP 401/403 (credentials) and 404 (URL or model) **end the
batch** with one clear message (`EndpointError`, through the base class's
`_fatal_errors`): every later page would fail the same way. A 400, 429, 5xx, a
timeout or an unreadable answer fails **that page only** (logged, empty
result). The key is never logged.

### Choosing a model

The engine sends one page image per request, as the other VLM engines do, so
any vision model the server accepts can run. Results depend on the model and
its prompt: check the model's own serving notes for the prompt it was trained
on, and put it in `prompt`. Models that emit the `<|ref|>…<|det|>` grounding
grammar (the DeepSeek-OCR lineage the base class already parses) give a
positioned PDF text layer; the others give text only. The CI tests use a stub
server — no model has been benchmarked through this engine yet
(see [ocr-benchmark](ocr-benchmark.md) for the frozen engines).

## Footnote lift (`aglaia/workers/ocr/md_postprocess.py`)

Applied at **markdown export** time, not at OCR import — re-exporting a project
reflects the current toggles and code without re-running (paid) OCR.

A footnote is recognised by an **intersection**: superscript refs in the body
(`$^{7}$`, `¹⁷⁰`, or numeric `(7)`) ∩ line-start entries in the footer
(`7. …`). The intersection is what keeps a stray citation from being lifted;
pairing is windowed ±1 page, because note numbers reset per page and a global
set would link page 2's "1" to page 500's "1".

**Same-line definitions** (`mistral_same_line`, default off). Critical editions
pack several notes onto one physical line:

    (12) premier. (13) second. (14) troisième.

Every marker after the first never sits at a line start, so it never enters the
entry set and is **never classified as a footnote at all** — its ref stays a
bare `(13)` in the body and its text stays glued to note 12. With the toggle
on, markers found inside a line that already *starts* with an entry marker also
count as entries, and such a line is split at each of them.

Two deliberate limits, both to avoid inventing footnotes:

- only markers already in that page's ref∩entry mapping cut a line, so a
  citation inside a note (`voir Migne (3) col. 44`) never splits it;
- the bare `N.` form never cuts mid-line — hopelessly ambiguous against dates,
  verse references and enumerations (`voir Jn 3. 16`). Only superscript and
  parenthesised markers cut.

Off by default because it changes how a page is segmented and only some books
are typeset this way. Backported from the iOS port (issue #70).

## Shared DPI + confidence knobs

Both live in `engine.py` (one place for picker, env, and DB key):

- **OCR DPI** — `resolve_ocr_dpi()`: env `AGLAIA_OCR_DPI` → config
  `ocr_dpi` → default (≈150). Every engine downsamples the page to this
  before inference (`downsample_to_dpi`).
- **Confidence gate** — `resolve_confidence_gate()` (env
  `AGLAIA_OCR_CONFIDENCE_GATE` → config `ocr_confidence_gate`, default
  0.7): per-line Vision confidence below which `apple_docs` offloads the
  line to its complement engine.

## Cloud key storage

`mistral_cloud` needs an API key. Stored in the OS keychain via `keyring`
(macOS Keychain / Windows Credential Locker / Linux Secret Service), with
a `0600` plaintext `<APP_DATA>/.env` fallback when no keychain is reachable
(`aglaia/app_data/secrets.py`). The key never touches the project DB or the
config DB.

**Both `mistralai` and `keyring` are base dependencies** (#139). They were
in the `cloud` extra, which the usual dev syncs leave out — so a source
checkout could have the Cloud card visible and no SDK behind it, or an SDK and
no keychain, with the key landing in the plaintext `.env`. Cloud OCR and secret
storage are features of every build: a card that raises `ImportError` the first
time it is clicked is broken, not optional, and a packaging choice is not
allowed to decide whether a password is encrypted. `--extra cloud` survives as
an empty alias so existing commands keep working.

`secrets.keychain_backend()` still separates `(False, "not_installed")` — now
a damaged environment rather than a missing extra — from `(False,
"no_backend")`, a real absence of any store (headless Linux with no Secret
Service). The GUI names which one rather than blaming the OS keychain
(#107).

## Mistral batch OCR (async, cheaper)

The Cloud OCR card has a **batch toggle** (persisted; config key
`mistral_batch`). With it on, *Run OCR* submits a [Mistral Batch
API](https://docs.mistral.ai/studio-api/batch-processing) job
(`POST /v1/batch/jobs`, endpoint `/v1/ocr`) instead of OCR'ing
synchronously — ~50 % cheaper, processed asynchronously.

Flow (`aglaia/workers/ocr/mistral_batch.py`, `MistralBatchWorker`,
`OcrWorker(batch=True)`):

1. **Submit** — the selected branches' OCR runs are created (left
   *pending*), the pages assembled into capped PDF(s) reusing
   `MistralCloudEngine`'s 1000-page / 50 MB chunking (one batch job per
   chunk), uploaded as a JSONL batch input, and `batch.jobs.create(...)` is
   called with `metadata = {app: aglaia, aglaia_project: <full .agl path>,
   aglaia_chunk}`. Job ids + the page→run mapping (`run_ids` JSON) are
   stored in the project DB table `mistral_batch_jobs` (migration 0011).
2. **Pending** — while any job is pending the card disables Run and shows
   *“Batch job pending — submitted N ago”* with **Check result** and
   **Cancel** (confirm).
3. **Check result** — polls each pending job; for `SUCCESS`, downloads the
   output JSONL (`fetch_output`), **stores it byte for byte in the project**
   (`mistral_batch_outputs`, migration 0014, `MistralBatchRepo.store_output`
   — #147), parses the stored bytes (`pages_from_output`) and writes each
   page's markdown back to its OCR run via
   `ocr_repo.finish` (dims from `ocr_runs → nodes → images`), then marks the
   job imported. A batch can land **after its branch was reprocessed**: the
   node it ran on is gone, so the dims fall back to Mistral's own
   `dimensions` (never a 0 × 0 frame), and `finish` keeps the run **stale** —
   it computes `is_stale` (node gone, or not the branch's `chosen_node_id`)
   instead of clearing it, and a stale run does not replace the current
   layer (#159). `FAILED`/`TIMEOUT_EXCEEDED`/`CANCELLED` fail the runs. It is
   re-clickable: the poll runs in a `MistralBatchWorker` QThread handed to
   `MainWindow._track_worker(…, attr="_batch_worker")`, which clears the
   owning attribute when the thread ends. Leaving it set left a
   `deleteLater`-freed husk there, and `isRunning()` on a husk raises rather
   than returning False — so one click on a not-yet-ready job disabled the
   button for the whole session (#111). `_worker_alive` is the guard that
   treats "already deleted" as "not running".
4. **Jobs tab** — *View → Mistral OCR jobs…* (or the card's **Jobs** pill):
   a zebra table of every Aglaïa job on the account (`batch.jobs.list`,
   newest first); the job's `aglaia_project` metadata is a clickable link
   that opens that project (close-current confirm). A **finished** job
   (`SUCCESS`, `FAILED`, `TIMEOUT_EXCEEDED`, `CANCELLED`) carries a trash
   button that **dismisses** it: the Mistral Batch API is create / get /
   list / cancel with **no delete**, so the job itself is permanent account
   history and the button can only stop showing it. Being a view filter it
   is reversible — the count says how many are hidden, and *Show dismissed*
   brings them back with an undo button each. Dismissing also drops the
   project's own `mistral_batch_jobs` row, which is what makes a job
   "pending" for **Check result**; leaving it would keep asking about a job
   the user has just finished with. A live job (`RUNNING` / `QUEUED` /
   `CANCELLATION_REQUESTED`) gets no button: there is nothing to clear yet,
   and one beside a running row would read as *cancel*, which it is not.
   Hidden ids live in the app-data config DB
   (`KEY_MISTRAL_JOBS_DISMISSED`) — per user, not per project.

The key and the SDK are the same as for the synchronous path — both are base
dependencies (see above); only the submit / poll / fetch calls differ.

**Raw output.** A job id is not a durable record of a paid OCR — Mistral
does not promise to keep output files — and the OCR textpack ships the raw
output as `assets/mistral-<job>.jsonl`. So the project keeps it:
`MistralBatchRepo(conn).output(job_id)` returns the bytes exactly as
`client.files.download` returned them, `.outputs()` lists them with
`sha256` / `size` / `output_file_id` / `completed_at`. Re-importing replaces
the row (idempotent). Dismissing a job in the Jobs tab keeps its output.
`aglaia run <file>.agl --check-ocr` also **backfills** jobs imported
before #147 (`missing_outputs()`): one file download per job, no new OCR.

## Engine→GUI logging

Engines emit diagnostics via `engine_log(text, level)`. `OcrWorker` **and**
`MistralBatchWorker` install a sink (`set_engine_log_sink`) routing them to
the GUI Log tab; outside the GUI they print to stdout.

**A cloud run says what it is doing, step by step.** It is minutes of nothing
visible over someone else's network, so every stage is a log line, not just a
toast: the engine, languages and mode at the start; the pages counted; the
document assembled and uploaded (with its size and the file id); "reading it
now — this is the long part"; the answer and how long it took. For a batch:
the jobs submitted, then on each check the job's status as Mistral reports
it, the download with its size, and the import result. The status bar and the
toasts keep their short version; the log keeps the whole run, which is what a
user comparing two runs a week apart needs.
