# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Generic OCR over any OpenAI-compatible ``/chat/completions`` endpoint (#244).

New document VLMs ship faster than Aglaïa can wrap each one. This engine takes
the model out of the code: the user points it at a server — a local vLLM,
LM Studio, Ollama or llama.cpp, or a hosted provider — and names the model.
A new model is a settings change, not a release. It is the VLM OCR engine
that is maintained from now on; ``surya`` / ``glm`` / ``unlimited`` stay
available but frozen.

It reuses `OpenAiCompatVlmOcr` for the page loop, the DPI downsample, the
prompt + language hint and the output parsing (``<|ref|>…<|det|>`` grounding,
HTML → Markdown). What it replaces is the server: no ``LocalVlmServer``, no
weights — a user-supplied endpoint, with an API key and any extra HTTP
headers a gateway needs.

Settings are declared as `Field`s and stored like a destination plugin's
(config in its own SQLite file, secrets in the OS keychain), so the generic
settings dialog (`gui/PluginsTab.PluginSettingsDialog`) draws the form. The CLI
spec overrides them for one run: ``--ocr openai:base_url="http://…/v1":model=…``.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import numpy as np

from aglaia.app_data.plugin_ctx import Field, FieldSettings, build_context

from .engine import OcrLine, register
from .engine import engine_log as _log
from .openai_compat import (
    OpenAiCompatVlmOcr,
    html_to_markdown,
    parse_grounded_markdown,
)

#: Namespace of the stored settings (``<APP_DATA>/plugins/data/<SLUG>/``,
#: keychain service ``aglaia.plugin``). "builtin-" so no registry plugin
#: can plausibly claim it.
SLUG = "builtin-ocr-openai"
#: API key from the environment — for headless / server use, where nothing
#: was typed into the settings dialog. Wins over the stored key.
ENV_API_KEY = "AGLAIA_OPENAI_API_KEY"

DEFAULT_PROMPT = (
    "Transcribe this document page to Markdown. Keep the reading order, "
    "headings, lists, tables and footnotes. Output only the transcription."
)
DEFAULT_TIMEOUT_S = 600
DEFAULT_MAX_TOKENS = 8192
USER_AGENT = "Aglaia/1.0 (+https://aglaia.bibli.cc)"

#: Keys `configure()` takes from the CLI spec. Everything else is ignored, as
#: the OcrEngine contract asks.
SPEC_KEYS = (
    "base_url", "model", "prompt", "system_prompt", "output", "temperature",
    "max_tokens", "timeout_s", "extra_body", "headers", "api_key_env",
)

_FENCE = re.compile(r"^\s*```[A-Za-z0-9_+-]*[ \t]*\n(?P<body>.*?)\n?```\s*$", re.DOTALL)
_THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
_HTML_HINT = re.compile(r"<(?:p|div|table|tr|td|h[1-6]|br|span|li|ul|ol)\b", re.IGNORECASE)


class EndpointError(RuntimeError):
    """A failure that ends the whole batch: the server is unreachable, the
    credentials are refused, the URL or model is unknown, or a setting is
    invalid. Every later page would fail the same way."""


# ── URLs ──────────────────────────────────────────────────────────────

def _api_root(base_url: str) -> str:
    """``…/v1`` for any of the forms people paste: ``http://h:8000``,
    ``http://h:8000/v1``, ``…/v1/chat/completions``. A root that ends in
    another path (``https://openrouter.ai/api/v1``) is kept as given."""
    u = (base_url or "").strip().rstrip("/")
    for tail in ("/chat/completions", "/models"):
        u = u.removesuffix(tail)
    path = urllib.parse.urlparse(u).path
    if path in ("", "/"):
        u += "/v1"
    return u


def chat_url(base_url: str) -> str:
    return _api_root(base_url) + "/chat/completions"


def models_url(base_url: str) -> str:
    return _api_root(base_url) + "/models"


def _is_local(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1") or host.endswith(".localhost")


def _open(req: urllib.request.Request, timeout: float):
    """Open a request. Remote hosts go IPv4-first (see `aglaia/net.py`);
    localhost stays on the default stack, where ``::1`` may be the only
    listener. An HTTP error or a timeout is never retried: the request was
    sent, and a second POST of a page image is a second bill."""
    if _is_local(req.full_url):
        return urllib.request.urlopen(req, timeout=timeout)
    from aglaia import net as _net
    try:
        return _net.ipv4_opener().open(req, timeout=timeout)
    except (urllib.error.HTTPError, TimeoutError):
        raise
    except OSError:
        return urllib.request.urlopen(req, timeout=timeout)


def _error_text(e: urllib.error.HTTPError) -> str:
    """The server's own error message, short. OpenAI-style bodies put it in
    ``error.message``; anything else is cut to 200 characters."""
    try:
        raw = e.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        return e.reason or ""
    try:
        err = json.loads(raw).get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])[:300]
        if isinstance(err, str):
            return err[:300]
    except Exception:  # noqa: BLE001
        pass
    return raw.strip()[:200] or str(e.reason or "")


# ── output cleanup ────────────────────────────────────────────────────

def clean_output(raw: str) -> str:
    """Strip what general-purpose chat models wrap a transcription in: a
    leading ``<think>…</think>`` block, and a single enclosing code fence
    (```` ```markdown … ``` ````). A fence INSIDE the text is content."""
    text = _THINK.sub("", raw or "", count=1)
    m = _FENCE.match(text)
    if m:
        text = m.group("body")
    return text.strip()


def looks_like_html(text: str) -> bool:
    t = text.lstrip()
    return t.startswith("<") and "<|ref|>" not in t and bool(_HTML_HINT.search(t))


def _json_object(raw: str, what: str) -> dict[str, Any]:
    raw = (raw or "").strip()
    if not raw:
        return {}
    try:
        got = json.loads(raw)
    except json.JSONDecodeError as e:
        raise EndpointError(f"openai: {what} is not valid JSON ({e.msg}).") from None
    if not isinstance(got, dict):
        raise EndpointError(f"openai: {what} must be a JSON object, like {{\"key\": 1}}.")
    return got


# ── the engine ────────────────────────────────────────────────────────

@register
class OpenAiEndpointOcr(FieldSettings, OpenAiCompatVlmOcr):
    name = "openai"
    display = "OpenAI-compatible API"
    description = "Any VLM behind an OpenAI-compatible API — local or hosted."

    # A server round-trip per page: no live OCR. Not `cloud` — the endpoint
    # may be on this machine, and there is no list price to estimate with.
    supports_live = False
    cloud = False
    # No local server to load: the "loading the model on first run" hint of
    # the served VLMs would be false here.
    served_vlm = False
    # `repetition_penalty` is not an OpenAI parameter — the OpenAI API itself
    # rejects it. A server that takes it gets it through `extra_body`.
    repetition_penalty = 0.0

    CONFIG_FIELDS = (
        Field("base_url", "Endpoint URL", required=True,
              placeholder="http://localhost:8000/v1",
              help="The API root, usually ending in /v1. "
                   "…/chat/completions is added."),
        Field("model", "Model", required=True,
              placeholder="zai-org/GLM-OCR",
              help="The model name as the server knows it (see its /v1/models)."),
        Field("prompt", "Prompt", default=DEFAULT_PROMPT,
              help="Sent with each page. The OCR languages are appended."),
        Field("system_prompt", "System prompt", default="",
              help="Optional. Left out of the request when empty."),
        Field("output", "Output format", kind="choice", default="auto",
              choices=("auto", "markdown", "html"),
              help="auto detects HTML. Markdown may carry <|ref|>/<|det|> "
                   "grounding boxes, which become the PDF text layer."),
        Field("temperature", "Temperature", default="0",
              help="0 = deterministic, best for OCR."),
        Field("max_tokens", "Max tokens per page", kind="int",
              default=DEFAULT_MAX_TOKENS,
              help="0 = leave it to the server (some APIs want "
                   "max_completion_tokens in the extra body instead)."),
        Field("timeout_s", "Timeout per page (s)", kind="int",
              default=DEFAULT_TIMEOUT_S),
        Field("extra_body", "Extra request body (JSON)", default="",
              placeholder='{"top_k": 1, "repetition_penalty": 1.1}',
              help="Merged into every request; wins over the fields above."),
    )
    SECRET_FIELDS = (
        Field("api_key", "API key", kind="secret",
              help=f"Sent as 'Authorization: Bearer …'. Optional for a local "
                   f"server. {ENV_API_KEY} in the environment wins."),
        Field("extra_headers", "Extra HTTP headers", kind="headers",
              help="For a gateway or provider that needs more than a key "
                   "(e.g. HTTP-Referer, X-Title, an access-proxy token)."),
    )

    _fatal_errors = (EndpointError,)

    def __init__(self) -> None:
        # Not super().__init__(): that probes local weights this engine has
        # none of.
        self._max_tokens = DEFAULT_MAX_TOKENS
        self._backend_override = None
        self._overrides: dict[str, str] = {}
        try:
            self.ctx = build_context(
                SLUG, wants_secrets=True,
                log=lambda m: _log(f"[{self.name}] {m}"))
        except Exception as e:  # noqa: BLE001 — unreadable store: CLI may still configure
            _log(f"[{self.name}] settings store unavailable: {e}", level="warning")
            self.ctx = None
        self._refresh_available()

    # ── settings ──────────────────────────────────────────────────────
    def setting(self, key: str) -> str:
        """One setting as a string: the CLI spec first, then the stored
        value, then the field's default."""
        if key in self._overrides:
            return self._overrides[key]
        v = self.conf(key)
        return "" if v is None else str(v)

    def _int_setting(self, key: str, default: int) -> int:
        raw = self.setting(key).strip()
        try:
            return int(float(raw)) if raw else default
        except ValueError:
            raise EndpointError(f"openai: {key} must be a number, not {raw!r}.") from None

    def _refresh_available(self) -> None:
        missing = [k for k in ("base_url", "model") if not self.setting(k).strip()]
        self.available = not missing
        self.unavailable_reason = "" if not missing else (
            f"set {' and '.join(missing)} — in the OCR tab (Settings…) or on the "
            f"command line: --ocr openai:base_url=\"http://…/v1\":model=NAME")

    def configure(self, params: dict[str, str]) -> None:
        """CLI spec keys (`SPEC_KEYS`) override the stored settings for this
        run only. ``timeout`` is accepted for ``timeout_s``. Unknown keys are
        ignored."""
        for k, v in params.items():
            k = "timeout_s" if k == "timeout" else k
            if k in SPEC_KEYS:
                self._overrides[k] = str(v)
        self._refresh_available()

    def _api_key(self) -> str:
        env_name = self._overrides.get("api_key_env", "").strip()
        if env_name:
            return os.environ.get(env_name, "")
        return os.environ.get(ENV_API_KEY, "") or self.secret("api_key")

    def request_headers(self) -> dict[str, str]:
        """Every header sent: content type, user agent, the stored extra
        headers, the CLI ``headers=`` JSON, and the bearer key — unless one of
        the extra headers is already an ``Authorization``."""
        h = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
        h.update(self.headers("extra_headers"))
        h.update({str(k): str(v) for k, v in
                  _json_object(self._overrides.get("headers", ""), "headers").items()})
        key = self._api_key()
        if key and not any(k.lower() == "authorization" for k in h):
            h["Authorization"] = f"Bearer {key}"
        return h

    @property  # type: ignore[override]
    def prompt(self) -> str:  # the base reads `self.prompt`
        return self.setting("prompt").strip() or DEFAULT_PROMPT

    # ── OpenAiCompatVlmOcr hooks ──────────────────────────────────────
    def warmup(self, languages: list[str] | None = None) -> None:
        """Nothing to load: the server is someone else's."""

    def _serve(self) -> tuple[str, str, str]:
        self._refresh_available()
        if not self.available:
            raise EndpointError(f"openai: not set up — {self.unavailable_reason}.")
        return self.setting("base_url").strip(), self.setting("model").strip(), "endpoint"

    def _chat_body(
        self, model_name: str, image_rgb: np.ndarray, prompt: str | None = None,
    ) -> dict:
        body = super()._chat_body(model_name, image_rgb, prompt)
        raw_t = self.setting("temperature").strip()
        try:
            body["temperature"] = float(raw_t) if raw_t else 0.0
        except ValueError:
            raise EndpointError(
                f"openai: temperature must be a number, not {raw_t!r}.") from None
        max_tokens = self._int_setting("max_tokens", DEFAULT_MAX_TOKENS)
        if max_tokens > 0:
            body["max_tokens"] = max_tokens
        else:
            body.pop("max_tokens", None)
        system = self.setting("system_prompt").strip()
        if system:
            body["messages"].insert(0, {"role": "system", "content": system})
        body.update(_json_object(self.setting("extra_body"), "the extra request body"))
        return body

    def _chat_completion(
        self, base_url: str, model_name: str, image_rgb: np.ndarray,
        prompt: str | None = None,
    ) -> str:
        url = chat_url(base_url)
        body = self._chat_body(model_name, image_rgb, prompt)
        timeout = self._int_setting("timeout_s", DEFAULT_TIMEOUT_S) or DEFAULT_TIMEOUT_S
        req = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"),
            headers=self.request_headers(), method="POST")
        try:
            with _open(req, timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            msg = _error_text(e)
            if e.code in (401, 403):
                raise EndpointError(
                    f"openai: the endpoint refused the credentials (HTTP {e.code}) "
                    f"— check the API key and headers. Server: {msg}") from None
            if e.code == 404:
                raise EndpointError(
                    f"openai: not found (HTTP 404) — check the URL {url} and the "
                    f"model {model_name!r}. Server: {msg}") from None
            # 400 (this image), 429 (rate limit), 5xx: this page only.
            raise RuntimeError(f"HTTP {e.code} from the endpoint: {msg}") from None
        except urllib.error.URLError as e:
            raise EndpointError(
                f"openai: cannot connect to {base_url} — {e.reason}.") from None
        except TimeoutError:
            raise RuntimeError(
                f"no answer within {timeout} s (raise the timeout for dense pages)."
            ) from None
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise RuntimeError("the endpoint did not answer with JSON.") from None
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError(
                f"unexpected answer from the endpoint: {str(payload)[:200]}") from None
        if isinstance(content, list):  # content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return content or ""

    def parse_output(self, raw: str, w: int, h: int) -> tuple[str, list[OcrLine]]:
        text = clean_output(raw)
        mode = (self.setting("output").strip().lower() or "auto")
        if mode == "html" or (mode == "auto" and looks_like_html(text)):
            text = html_to_markdown(text)
        return parse_grounded_markdown(
            text, w, h, coord_scale=self.coord_scale, fallback_full_page=True)

    # ── settings dialog: "Test connection" ────────────────────────────
    def check(self):
        """List the server's models and look for ours. Sends no page."""
        from aglaia.plugin_api import CheckResult

        missing = [f.label for f in self.CONFIG_FIELDS
                   if f.required and not self.setting(f.key).strip()]
        if missing:
            return CheckResult(False, f"Fill in: {', '.join(missing)}.", kind="config")
        base, model = self.setting("base_url").strip(), self.setting("model").strip()
        url = models_url(base)
        try:
            headers = {k: v for k, v in self.request_headers().items()
                       if k != "Content-Type"}
            with _open(urllib.request.Request(url, headers=headers), 20) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except EndpointError as e:
            return CheckResult(False, str(e).removeprefix("openai: "), kind="config")
        except urllib.error.HTTPError as e:
            kind = "auth" if e.code in (401, 403) else (
                "config" if e.code == 404 else "server")
            return CheckResult(
                False, f"HTTP {e.code} from {url}: {_error_text(e)}",
                detail={"status": e.code}, kind=kind)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            return CheckResult(False, f"Cannot connect to {base}: {reason}", kind="network")
        except (json.JSONDecodeError, UnicodeDecodeError):
            return CheckResult(False, f"{url} did not answer with JSON — is this "
                                      f"the API root?", kind="config")
        ids = [str(m.get("id")) for m in (payload.get("data") or [])
               if isinstance(m, dict) and m.get("id")]
        if ids and model not in ids:
            shown = ", ".join(ids[:8]) + (" …" if len(ids) > 8 else "")
            return CheckResult(
                False, f"Connected, but the server does not list {model!r}. "
                       f"It serves: {shown}", kind="config")
        return CheckResult(True, f"Connected — {model} is available.")

    def summary_line(self) -> str:
        """``model · host`` for the OCR card, or "" when not set up."""
        if not self.available:
            return ""
        host = urllib.parse.urlparse(_api_root(self.setting("base_url"))).netloc
        return f"{self.setting('model').strip()} · {host or self.setting('base_url')}"
