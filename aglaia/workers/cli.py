# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Aglaïa command-line plumbing.

Single ``argparse`` schema shared between the GUI entry script
(``aglaia.py``) and the headless batch runner. The parser is
intentionally minimal — anything that's a *runtime preference* (theme,
default thumb size, default OCR engine) lives in the per-user config
DB; CLI flags are reserved for *per-invocation* choices.

Examples:

    # Open a project file
    aglaia ~/scans/myproject.agl

    # New project from PDFs, run OCR, export both PDF (G4) and Markdown
    aglaia ~/scans/source/*.pdf --ocr --ocr-lang fr-FR+en-US \
           --export pdf:g4+md --headless

    # New project from images, default engine and language
    aglaia ~/scans/page-*.png --ocr -p full

The positional arguments are auto-classified:

* exactly one ``.agl`` (or legacy ``.scanproj.sqlite``) file → open existing project
* one or more ``.pdf`` files          → new project from PDFs
* one or more image files             → new project from images
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
# Canonical + legacy project file suffixes — files ending in any of
# these open as a project. Source of truth is aglaia.storage.
from aglaia.storage import (
    PROJECT_EXT as _PROJECT_EXT,
    LEGACY_PROJECT_EXT as _LEGACY_PROJECT_EXT,
    slug_from_project_file as _slug_from_project_file,
)
PROJECT_SUFFIXES = (_PROJECT_EXT, _LEGACY_PROJECT_EXT)
# Back-compat alias — older code reaches for the legacy single suffix.
PROJECT_SUFFIX = _LEGACY_PROJECT_EXT

OCR_ENGINE_CHOICES = ["auto", "apple", "surya"]
EXPORT_PDF_PROFILES = ["auto", "g4", "jbig2", "native"]


@dataclass
class Spec:
    """A parsed ``name[:tok|key=value][:…]`` spec (see ``parse_spec``)."""
    name: str
    tokens: list[str] = field(default_factory=list)
    params: dict[str, str] = field(default_factory=dict)


@dataclass
class ExportTask:
    kind: str             # "pdf" | "md" | "textpack"
    profile: Optional[str] = None  # for pdf / textpack: auto|g4|jbig2|native
    tokens: list[str] = field(default_factory=list)   # bare tokens from the spec
    params: dict[str, str] = field(default_factory=dict)  # key=value from the spec


@dataclass
class CliConfig:
    paths: list[Path] = field(default_factory=list)

    # Source classification (set by `classify_inputs`).
    source: str = "none"          # "project" | "pdfs" | "images" | "none"
    project_file: Optional[Path] = None
    inputs: list[Path] = field(default_factory=list)

    pipeline: Optional[str] = None        # name (config/pipelines/<name>.yaml) or path
    workers: Optional[int] = None
    input_dpi: Optional[float] = None
    # False → input_dpi only fills in inputs with NO embedded DPI (images
    # lacking DPI metadata). True ("force:" prefix) → override every input.
    input_dpi_force: bool = False
    # True ("auto") → estimate the DPI from the pages' x-height (#217/#219).
    input_dpi_auto: bool = False
    camera_id: Optional[int] = None

    do_ocr: bool = False
    ocr_engine: str = "auto"              # auto | apple | surya | <registered engine>
    ocr_languages: list[str] = field(default_factory=list)  # empty == "auto"
    ocr_params: dict[str, str] = field(default_factory=dict)  # engine spec key=value
    ocr_batch: bool = False               # `--do-ocr mistral:batch` → submit a
                                          # Mistral batch job (vs `:stream`/sync)
    check_ocr: bool = False               # `--check-ocr <project>` → poll +
                                          # import pending Mistral batch jobs

    exports: list[ExportTask] = field(default_factory=list)
    md_refine: Optional[str] = None       # on-device LLM backend for MD cleanup
    send_to: list[str] = field(default_factory=list)  # destination plugin slugs, after the exports

    headless: bool = False
    project_name: Optional[str] = None    # only honoured for new projects
    parent_dir: Optional[Path] = None

    diagnose_memory: bool = False
    force_proc: bool = False

    # Informational list-and-exit flags.
    list_pipelines: bool = False
    list_ocr: bool = False
    list_exports: bool = False
    list_destinations: bool = False

    # Interactive first-run setup (CLI-only installs).
    setup: bool = False

    def has_inputs(self) -> bool:
        return self.source != "none"


def build_ocr_fields(ocr: Optional[str], ocr_lang: str) -> dict[str, object]:
    """Translate the `--ocr ENGINE[:opt…]` + `--ocr-lang` pair into the
    CliConfig OCR fields. Shared by the `run` and `ocr` commands (and any
    other surface that takes an engine spec)."""
    ocr_spec = parse_spec(ocr) if ocr is not None else None
    ocr_languages = _parse_lang_arg(ocr_lang)
    if not ocr_languages and ocr_spec and "lang" in ocr_spec.params:
        # `--ocr surya:lang=fr-FR+en-US` is shorthand for `--ocr-lang`.
        ocr_languages = _parse_lang_arg(ocr_spec.params["lang"])
    return {
        "do_ocr": ocr_spec is not None,
        "ocr_engine": ocr_spec.name if ocr_spec else "auto",
        "ocr_languages": ocr_languages,
        "ocr_params": {k: v for k, v in (ocr_spec.params.items() if ocr_spec else ())
                       if k != "lang"},
        # `mistral:batch` (token) submits a batch job; `:stream`/none is sync.
        "ocr_batch": bool(ocr_spec and "batch" in ocr_spec.tokens),
    }


def run_list_commands(cfg: "CliConfig") -> bool:
    """Handle the `--*-list` flags: print to stdout and return True (the
    caller should exit). Returns False when no list flag was set."""
    if not (cfg.list_pipelines or cfg.list_ocr or cfg.list_exports
            or cfg.list_destinations):
        return False
    if cfg.list_pipelines:
        from aglaia.app_data import pipelines_dir
        from aglaia.app_data.pipeline_copies import newer_shipped
        notes = {"newer": "  (changed by you; the app has a newer version)",
                 "maybe": "  (changed by you; the app may have a newer version)"}
        kept = False
        print("Pipelines:")
        for p in sorted(pipelines_dir().glob("*.yaml")):
            name = p.stem
            try:
                import yaml as _yaml
                name = (_yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("name") or p.stem
            except Exception:
                pass
            newer = newer_shipped(p)
            kept = kept or newer is not None
            print(f"  {p.stem:24} {name}{notes.get(newer, '')}")
        if kept:
            print("To use the app's version, rename or delete your file in "
                  f"{pipelines_dir()}")
    if cfg.list_ocr:
        print("OCR engines:")
        try:
            import aglaia.workers.ocr  # noqa: F401 — side-effect registers engines
            from aglaia.workers.ocr.engine import ENGINE_REGISTRY
            for name, cls in sorted(ENGINE_REGISTRY.items()):
                avail = "" if getattr(cls, "available", False) else " (unavailable)"
                desc = getattr(cls, "description", "") or ""
                print(f"  {name:14} {desc}{avail}")
        except Exception as e:  # noqa: BLE001
            print(f"  (could not load OCR engines: {e})")
    if cfg.list_exports:
        print("Export formats (use with --export):")
        print(f"  pdf            PDF profiles: {'|'.join(EXPORT_PDF_PROFILES)} "
              "(e.g. pdf:g4)")
        print("                 one page size: pdf:match=1[:exclude=\"11a,40b-45a\"]"
              "[:valign=auto|top|center|bottom][:halign=left|center|right]")
        print("                 OCR text layer: pdf:layer=auto|on|off "
              "(auto = on when the project has OCR)")
        print("  md             Markdown; md:refine=<backend> for on-device LLM cleanup")
        print("                 md:footnotes=numeric|alphabetic|off  "
              "md:headers=wrap|inline (also on textpack)")
        print("  textpack       OCR textpack for corpus: source.pdf + text.md + raw OCR "
              "(e.g. textpack:g4:zlib=913898)")
    if cfg.list_destinations:
        print("Destinations (where an export can be sent):")
        try:
            from aglaia.workers import destinations as _dest
            loaded = _dest.load_all()
            if not loaded:
                print("  (none installed)")
            for name, d in sorted(loaded.items()):
                missing = d.missing_settings()
                state = ("ready" if not missing
                         else "needs: " + ", ".join(missing))
                print(f"  {name:18} {d.description}")
                print(f"  {'':18} accepts {', '.join(d.accepts)} — {state}")
        except Exception as e:  # noqa: BLE001
            print(f"  (could not load destinations: {e})")
    return True


def _parse_input_dpi(raw: Optional[str]) -> tuple[Optional[float], bool, bool]:
    """Parse ``--input-dpi`` → (dpi, force, auto).

    Accepts ``N``, ``force:N`` or ``auto``. For PDFs, N is the true DPI of
    the page images (scale model, #217); ``auto`` estimates it from the
    body-text x-height (#219)."""
    if raw is None:
        return (None, False, False)
    s = str(raw).strip()
    if s.lower() == "auto":
        return (None, False, True)
    force = False
    if s.lower().startswith("force:"):
        force = True
        s = s[len("force:"):].strip()
    try:
        v = float(s)
    except ValueError:
        v = float("nan")
    if not (0 < v < float("inf")):
        raise SystemExit(
            f"--input-dpi: expected a positive number, 'force:<number>' or "
            f"'auto', got {raw!r}")
    return (v, force, False)


def _parse_lang_arg(raw: str) -> list[str]:
    """Split a '+'-joined language list. ``"auto"`` (default) → empty
    list, which downstream code interprets as 'engine picks'."""
    if not raw or raw.lower() == "auto":
        return []
    return [tok.strip() for tok in raw.split("+") if tok.strip()]


def _split_top(s: str, sep: str) -> list[str]:
    """Split ``s`` on single-char ``sep`` at the top level, honouring
    ``'…'`` / ``"…"`` quotes (which protect ``sep`` and are stripped from
    the output). Used for the reserved ``:`` and ``+`` separators so a
    value can contain them when quoted, e.g. ``opt="a:b"``."""
    out: list[str] = []
    buf: list[str] = []
    quote: Optional[str] = None
    for ch in s:
        if quote is not None:
            if ch == quote:
                quote = None
            else:
                buf.append(ch)
        elif ch in ("'", '"'):
            quote = ch
        elif ch == sep:
            out.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    out.append("".join(buf))
    return out


def parse_spec(entry: str) -> Spec:
    """Parse one ``name[:arg][:arg]…`` spec — the standard option format
    for engines and exporters. ``:`` separates the name from its args and
    args from each other; each arg is either a bare **token** or a
    **key=value** pair (``=`` separates key from value). Both ``:`` and
    ``=`` are reserved; quote an arg (``'…'`` / ``"…"``) to use them
    literally in a value. The name is lower-cased; token/value case is
    preserved (language codes etc. are case-sensitive).

    Examples::

        pdf:g4                       → Spec('pdf', ['g4'], {})
        pdf:profile=jbig2            → Spec('pdf', [], {'profile': 'jbig2'})
        surya:lang=fr-FR:beam=4      → Spec('surya', [], {'lang': 'fr-FR', 'beam': '4'})
        md:refine=apple_fm           → Spec('md', [], {'refine': 'apple_fm'})
    """
    fields = _split_top(entry, ":")
    name = fields[0].strip().lower()
    tokens: list[str] = []
    params: dict[str, str] = {}
    for f in fields[1:]:
        f = f.strip()
        if not f:
            continue
        if "=" in f:
            k, v = f.split("=", 1)
            params[k.strip()] = v.strip()
        else:
            tokens.append(f)
    return Spec(name=name, tokens=tokens, params=params)


def match_page_from_params(params: dict[str, str]):
    """``match=1:exclude="11a,40b-45a":valign=auto:halign=center`` → a
    `page_geometry.MatchPageSize`, or None when ``match`` is off/absent (#225).
    Raises ValueError on a bad value."""
    from aglaia.workers.page_geometry import MatchPageSize
    on = str(params.get("match", "0")).strip().lower()
    if on in ("", "0", "false", "no", "off"):
        return None
    if on not in ("1", "true", "yes", "on"):
        raise ValueError(f"match must be 1 or 0, not {on!r}")
    return MatchPageSize(exclude=params.get("exclude", ""),
                         valign=params.get("valign", "auto").lower(),
                         halign=params.get("halign", "center").lower())


#: Every key a target takes — the Export tab's options, one key each (#236).
#: Anything else is a typo, refused before the run.
_MATCH_KEYS = frozenset({"match", "exclude", "valign", "halign"})
_MD_KEYS = frozenset({"footnotes", "headers"})
EXPORT_KEYS: dict[str, frozenset[str]] = {
    "pdf": frozenset({"profile", "ocr", "layer"}) | _MATCH_KEYS,
    "textpack": frozenset({"profile", "ocr", "zlib"}) | _MATCH_KEYS | _MD_KEYS,
    "md": frozenset({"refine", "ocr"}) | _MD_KEYS,
}
_FOOTNOTES = ("numeric", "alphabetic", "off")
_HEADERS = {"wrap": True, "inline": False}
_LAYER = ("auto", "on", "off")


def md_settings_from_params(params: dict[str, str]):
    """``footnotes=numeric|alphabetic|off`` / ``headers=wrap|inline`` → the
    `(footnotes, wrap_headers, same_line)` tuple `md_export` takes, the unset
    parts from the stored Markdown-card settings; None when neither is given
    (the writer then reads the stored settings itself). ValueError on a bad
    value."""
    fn = params.get("footnotes")
    hd = params.get("headers")
    if fn is None and hd is None:
        return None
    if fn is not None and fn.lower() not in _FOOTNOTES:
        raise ValueError(f"footnotes must be one of {'|'.join(_FOOTNOTES)}, "
                         f"not {fn!r}")
    if hd is not None and hd.lower() not in _HEADERS:
        raise ValueError(f"headers must be one of {'|'.join(_HEADERS)}, "
                         f"not {hd!r}")
    from aglaia.workers.ocr.md_postprocess import mistral_settings
    s_fn, s_hd, same_line = mistral_settings()
    return (fn.lower() if fn is not None else s_fn,
            _HEADERS[hd.lower()] if hd is not None else s_hd,
            same_line)


def _check_options(entry: str, spec, max_tokens: int) -> None:
    """Unknown keys, stray tokens and bad values stop the run up front."""
    allowed = EXPORT_KEYS[spec.name]
    unknown = sorted(set(spec.params) - allowed)
    if unknown:
        raise SystemExit(
            f"Unknown option(s) {', '.join(unknown)} in --export {entry!r}. "
            f"{spec.name} takes: {', '.join(sorted(allowed))}.")
    if len(spec.tokens) > max_tokens:
        raise SystemExit(
            f"Unexpected value(s) {', '.join(spec.tokens[max_tokens:])} in "
            f"--export {entry!r}: use key=value.")
    layer = spec.params.get("layer")
    if layer is not None and layer.lower() not in _LAYER:
        raise SystemExit(f"Bad layer in --export {entry!r}: one of "
                         f"{'|'.join(_LAYER)}.")
    try:
        md_settings_from_params(spec.params)
    except ValueError as e:
        raise SystemExit(f"Bad Markdown option in --export {entry!r}: {e}")
    if _MATCH_KEYS & set(spec.params):
        _check_match(entry, spec.params)


def _check_match(entry: str, params: dict[str, str]) -> None:
    try:
        match_page_from_params(params)
    except ValueError as e:
        raise SystemExit(f"Bad match-page-size option in --export {entry!r}: {e}")


def _parse_export_arg(raw: Optional[str]) -> list[ExportTask]:
    """Parse a '+'-joined list of export specs. Each spec follows the
    standard ``name[:token|key=value]…`` format (see ``parse_spec``):

        pdf            pdf:g4         pdf:profile=jbig2
        md             md:refine=apple_fm
        pdf:g4+md
        pdf:match=1:exclude="11a,40b-45a":valign=auto:halign=center
        pdf:layer=off   md:footnotes=off:headers=inline

    Unknown targets, PDF profiles, option keys and values raise SystemExit
    (#236): every key a target takes is in `EXPORT_KEYS`."""
    if not raw:
        return []
    out: list[ExportTask] = []
    for entry in _split_top(raw, "+"):
        entry = entry.strip()
        if not entry:
            continue
        spec = parse_spec(entry)
        if spec.name in EXPORT_KEYS:
            _check_options(entry, spec, max_tokens=0 if spec.name == "md" else 1)
        if spec.name == "md":
            out.append(ExportTask(kind="md", tokens=spec.tokens, params=spec.params))
            continue
        if spec.name == "textpack":
            # `textpack[:g4|jbig2|native|auto][:ocr=ENGINE][:zlib=ID]` — the
            # OCR textpack for corpus (#148): source.pdf + text.md + raw OCR.
            prof = (spec.tokens[0] if spec.tokens
                    else spec.params.get("profile", "auto")).lower()
            if prof not in EXPORT_PDF_PROFILES:
                raise SystemExit(
                    f"Unknown PDF profile in --export textpack: {prof!r}. "
                    f"Choices: {EXPORT_PDF_PROFILES}"
                )
            out.append(ExportTask(kind="textpack", profile=prof,
                                  tokens=spec.tokens, params=spec.params))
            continue
        if spec.name == "pdf":
            prof = (spec.tokens[0] if spec.tokens
                    else spec.params.get("profile", "auto")).lower()
            if prof not in EXPORT_PDF_PROFILES:
                raise SystemExit(
                    f"Unknown PDF profile in --export: {prof!r}. "
                    f"Choices: {EXPORT_PDF_PROFILES}"
                )
            out.append(ExportTask(kind="pdf", profile=prof,
                                  tokens=spec.tokens, params=spec.params))
            continue
        raise SystemExit(
            f"Unknown export target: {spec.name!r}. "
            "Use pdf[:profile], md or textpack[:profile]."
        )
    return out


def classify_inputs(cfg: CliConfig) -> None:
    """Decide whether the positional args open a project, ingest PDFs,
    or ingest images. Mixed types raise SystemExit."""
    if not cfg.paths:
        return
    abs_paths = [p.resolve() for p in cfg.paths]
    proj = [p for p in abs_paths if any(p.name.endswith(s) for s in PROJECT_SUFFIXES)]
    pdfs = [p for p in abs_paths if p.suffix.lower() == ".pdf"]
    imgs = [p for p in abs_paths if p.suffix.lower() in IMAGE_SUFFIXES]

    other = set(abs_paths) - (set(proj) | set(pdfs) | set(imgs))
    if other:
        raise SystemExit(
            "Unsupported input file(s): " + ", ".join(str(p) for p in sorted(other))
        )

    if proj:
        if len(proj) > 1 or pdfs or imgs:
            raise SystemExit(
                "When opening a project, pass exactly one .agl "
                "file and no other inputs."
            )
        cfg.source = "project"
        cfg.project_file = proj[0]
        return
    if pdfs and imgs:
        raise SystemExit("Cannot mix PDF and image inputs in the same run.")
    if pdfs:
        cfg.source = "pdfs"
        cfg.inputs = pdfs
        return
    if imgs:
        cfg.source = "images"
        cfg.inputs = imgs


def resolve_pipeline_path(pipeline_arg: Optional[str]) -> Optional[Path]:
    """Map a ``--pipeline`` argument to a YAML path.

    Accepts either a bare name or a direct path. Returns None when the
    argument is unset so the caller can apply its own default.

    A bare name is looked up in the USER pipelines dir first
    (``<APP_DATA>/pipelines``), then in the bundle. That order is the whole
    point of `seed_pipelines`: the bundled files are copied there so they can
    be edited, and an edit has to win. Searching the bundle first meant the
    CLI silently ran the shipped copy of a pipeline the user had changed —
    and, for a project whose pipeline carries a plugin step the bundled one
    does not, rebuilt every scan without that step while the banner printed
    the same name for both (#161).
    """
    if not pipeline_arg:
        return None
    p = Path(pipeline_arg).expanduser()
    if p.is_file():
        return p.resolve()
    searched: list[Path] = []
    for directory in _pipeline_search_dirs():
        searched.append(directory)
        candidate = directory / f"{pipeline_arg}.yaml"
        if candidate.is_file():
            return candidate.resolve()
    where = " or ".join(str(d) for d in searched)
    raise SystemExit(
        f"--pipeline: not found as a path, or as a name in {where}: "
        f"{pipeline_arg!r}"
    )


def _pipeline_search_dirs() -> list[Path]:
    """Where a bare ``--pipeline`` name is looked for, in order: the user's
    pipelines dir, then the bundle. The bundle is kept as a fallback so a
    name still resolves when APP_DATA cannot be written (CI, a read-only
    home) — seeding is best-effort there."""
    dirs: list[Path] = []
    try:
        from aglaia.app_data import pipelines_dir
        dirs.append(pipelines_dir())
    except Exception:  # noqa: BLE001 — no APP_DATA is not a reason to fail
        pass
    try:
        from aglaia.app_data import bundled_pipelines_dir
        bundled = bundled_pipelines_dir()
        if bundled not in dirs:
            dirs.append(bundled)
    except Exception:  # noqa: BLE001
        pass
    return dirs


def default_project_name(cfg: CliConfig) -> str:
    """When the user omits --project-name, derive one from the first
    input file's stem. PDFs → file stem. Images → parent dir name."""
    if cfg.project_name:
        return cfg.project_name
    if cfg.source == "pdfs" and cfg.inputs:
        return cfg.inputs[0].stem
    if cfg.source == "images" and cfg.inputs:
        # All images in one folder → use the folder name.
        return cfg.inputs[0].parent.name or cfg.inputs[0].stem
    if cfg.source == "project" and cfg.project_file:
        return _slug_from_project_file(cfg.project_file)
    return "project"


def effective_workers(cli_value: Optional[int]) -> int:
    """CLI flag wins; otherwise the preference stored in the app-data config
    DB; otherwise auto. 0 (or any non-positive value) is PRESERVED and means
    AUTO — the chain derives the count from the CPU budget at start time (see
    aglaia.worker_count.resolve_workers)."""
    if cli_value is not None:
        return int(cli_value)
    try:
        from aglaia.app_data import db as app_db
        with app_db.session() as conn:
            app_db.bootstrap(conn)
            return int(app_db.get(conn, app_db.KEY_WORKERS, 0))
    except Exception:
        return 0


def default_parent_dir(cfg: CliConfig) -> Path:
    """Best-effort parent directory when --parent-dir is unset. Falls
    back to the input file's own parent so the project file lands next
    to its source material."""
    if cfg.parent_dir:
        return cfg.parent_dir.expanduser().resolve()
    if cfg.source in ("pdfs", "images") and cfg.inputs:
        return cfg.inputs[0].parent.resolve()
    if cfg.source == "project" and cfg.project_file:
        return cfg.project_file.parent.resolve()
    from aglaia.app_data import default_documents_dir
    return default_documents_dir()
