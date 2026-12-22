"""#244: the generic OpenAI-compatible endpoint OCR engine. A stub HTTP server
on localhost stands in for the endpoint — no network, no model."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest


@pytest.fixture()
def app_data(tmp_path, monkeypatch):
    monkeypatch.setenv("AGLAIA_APP_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("AGLAIA_OPENAI_API_KEY", raising=False)
    return tmp_path


def _lower(headers) -> dict:
    """HTTP header names are case-insensitive; urllib title-cases them."""
    return {k.lower(): v for k, v in headers.items()}


class _Stub:
    """Records each request; answers with `reply` (status, JSON body)."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.reply: tuple[int, dict] = (200, {"choices": [{"message": {"content": "Hello"}}]})
        self.models: tuple[int, dict] = (200, {"data": [{"id": "ocr-model"}]})
        stub = self

        class H(BaseHTTPRequestHandler):
            def _answer(self, status: int, body: dict) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                stub.requests.append({"path": self.path, "headers": _lower(self.headers),
                                      "body": json.loads(self.rfile.read(n))})
                self._answer(*stub.reply)

            def do_GET(self):
                stub.requests.append({"path": self.path, "headers": _lower(self.headers)})
                self._answer(*stub.models)

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture()
def stub():
    s = _Stub()
    yield s
    s.close()


def _engine(app_data, **params):
    from aglaia.workers.ocr.openai_endpoint import OpenAiEndpointOcr
    e = OpenAiEndpointOcr()
    if params:
        e.configure(params)
    return e


PAGE = np.full((120, 90, 3), 255, np.uint8)


# ── registration / availability ──────────────────────────────────────
def test_registered_and_unavailable_until_set_up(app_data):
    from aglaia.workers.ocr import ENGINE_REGISTRY, get_engine
    assert "openai" in ENGINE_REGISTRY
    e = get_engine("openai")
    assert not e.available
    assert "base_url" in e.unavailable_reason and "model" in e.unavailable_reason


def test_stored_settings_make_it_available(app_data):
    e = _engine(app_data)
    e.ctx.config.set("base_url", "http://h:8000/v1")
    e.ctx.config.set("model", "m")
    from aglaia.workers.ocr.openai_endpoint import OpenAiEndpointOcr
    fresh = OpenAiEndpointOcr()
    assert fresh.available and fresh.summary_line() == "m · h:8000"


def test_cli_spec_overrides_the_stored_settings(app_data):
    e = _engine(app_data)
    e.ctx.config.set("model", "stored")
    e.configure({"base_url": "http://x/v1", "model": "cli", "unknown": "ignored"})
    assert e.available and e.setting("model") == "cli"


# ── URL forms ─────────────────────────────────────────────────────────
@pytest.mark.parametrize("given, want", [
    ("http://h:8000", "http://h:8000/v1/chat/completions"),
    ("http://h:8000/", "http://h:8000/v1/chat/completions"),
    ("http://h:8000/v1", "http://h:8000/v1/chat/completions"),
    ("http://h:8000/v1/chat/completions", "http://h:8000/v1/chat/completions"),
    ("https://openrouter.ai/api/v1", "https://openrouter.ai/api/v1/chat/completions"),
])
def test_chat_url(given, want):
    from aglaia.workers.ocr.openai_endpoint import chat_url
    assert chat_url(given) == want


# ── the request ───────────────────────────────────────────────────────
def test_request_carries_settings_key_headers_and_extra_body(app_data, stub):
    e = _engine(app_data, base_url=stub.url, model="ocr-model",
                system_prompt="You are an OCR engine.", temperature="0.2",
                max_tokens="1234",
                extra_body='{"top_k": 1, "chat_template_kwargs": {"x": true}}',
                headers='{"X-Title": "Aglaia"}')
    e.ctx.secrets.set("api_key", "sk-test")
    e.ctx.secrets.set("extra_headers.HTTP-Referer", "https://aglaia.bibli.cc")
    e.ctx.config.set("extra_headers", json.dumps(["HTTP-Referer"]))

    [res] = e.recognize_batch([PAGE], ["fr-FR"])

    [req] = stub.requests
    assert req["path"] == "/v1/chat/completions"
    h = req["headers"]
    assert h["authorization"] == "Bearer sk-test"
    assert h["http-referer"] == "https://aglaia.bibli.cc"
    assert h["x-title"] == "Aglaia"
    b = req["body"]
    assert b["model"] == "ocr-model"
    assert b["temperature"] == 0.2 and b["max_tokens"] == 1234
    assert b["top_k"] == 1 and b["chat_template_kwargs"] == {"x": True}
    assert "repetition_penalty" not in b  # not an OpenAI parameter
    assert b["messages"][0] == {"role": "system", "content": "You are an OCR engine."}
    user = b["messages"][1]["content"]
    assert user[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert "French" in user[0]["text"]  # language hint appended to the prompt
    assert res["meta"]["markdown"] == "Hello" and res["meta"]["backend"] == "endpoint"


def test_env_key_wins_and_explicit_authorization_header_is_kept(app_data, stub, monkeypatch):
    monkeypatch.setenv("AGLAIA_OPENAI_API_KEY", "sk-env")
    e = _engine(app_data, base_url=stub.url, model="m")
    e.ctx.secrets.set("api_key", "sk-stored")
    assert e.request_headers()["Authorization"] == "Bearer sk-env"
    e.configure({"headers": '{"Authorization": "Token abc"}'})
    assert e.request_headers()["Authorization"] == "Token abc"


def test_no_key_no_authorization_header(app_data, stub):
    e = _engine(app_data, base_url=stub.url, model="m")
    assert "Authorization" not in e.request_headers()


def test_max_tokens_zero_leaves_it_to_the_server(app_data, stub):
    e = _engine(app_data, base_url=stub.url, model="m", max_tokens="0")
    e.recognize_batch([PAGE], [])
    assert "max_tokens" not in stub.requests[0]["body"]


# ── output parsing ────────────────────────────────────────────────────
def test_grounded_output_gives_boxed_lines(app_data, stub):
    stub.reply = (200, {"choices": [{"message": {"content":
        "<|ref|>Title<|/ref|><|det|>[[0,0,500,100]]<|/det|>"}}]})
    e = _engine(app_data, base_url=stub.url, model="m")
    [res] = e.recognize_batch([PAGE], [])
    [line] = res["lines"]
    assert line["text"] == "Title" and line["bbox"][2] > 0
    assert res["meta"]["markdown"] == "Title"


def test_fenced_markdown_and_think_block_are_unwrapped(app_data, stub):
    stub.reply = (200, {"choices": [{"message": {"content":
        "<think>reasoning</think>\n```markdown\n# Chapter\n\nText.\n```"}}]})
    e = _engine(app_data, base_url=stub.url, model="m")
    [res] = e.recognize_batch([PAGE], [])
    assert res["meta"]["markdown"] == "# Chapter\n\nText."
    [line] = res["lines"]  # no grounding → one page-spanning line
    assert line["bbox"][:2] == (0, 0)


def test_html_output_is_converted(app_data, stub):
    stub.reply = (200, {"choices": [{"message": {"content": "<p>Line one.</p><p>Two.</p>"}}]})
    e = _engine(app_data, base_url=stub.url, model="m")
    [res] = e.recognize_batch([PAGE], [])
    assert "Line one." in res["meta"]["markdown"] and "<p>" not in res["meta"]["markdown"]


# ── errors ────────────────────────────────────────────────────────────
def test_auth_failure_ends_the_batch_with_a_clear_message(app_data, stub):
    from aglaia.workers.ocr.openai_endpoint import EndpointError
    stub.reply = (401, {"error": {"message": "Invalid API key"}})
    e = _engine(app_data, base_url=stub.url, model="m")
    with pytest.raises(EndpointError, match="refused the credentials.*Invalid API key"):
        e.recognize_batch([PAGE, PAGE], [])
    assert len(stub.requests) == 1  # stopped at the first page


def test_server_error_fails_only_that_page(app_data, stub):
    stub.reply = (500, {"error": {"message": "boom"}})
    e = _engine(app_data, base_url=stub.url, model="m")
    res = e.recognize_batch([PAGE, PAGE], [])
    assert [r["lines"] for r in res] == [[], []]
    assert len(stub.requests) == 2


def test_unreachable_server_ends_the_batch(app_data):
    from aglaia.workers.ocr.openai_endpoint import EndpointError
    e = _engine(app_data, base_url="http://127.0.0.1:9/v1", model="m")
    with pytest.raises(EndpointError, match="cannot connect"):
        e.recognize_batch([PAGE], [])


def test_bad_extra_body_is_a_setting_error(app_data, stub):
    from aglaia.workers.ocr.openai_endpoint import EndpointError
    e = _engine(app_data, base_url=stub.url, model="m", extra_body="{not json")
    with pytest.raises(EndpointError, match="not valid JSON"):
        e.recognize_batch([PAGE], [])


def test_not_set_up_raises_instead_of_calling(app_data):
    from aglaia.workers.ocr.openai_endpoint import EndpointError
    with pytest.raises(EndpointError, match="not set up"):
        _engine(app_data).recognize_batch([PAGE], [])


# ── "Test connection" ─────────────────────────────────────────────────
def test_check_finds_the_model(app_data, stub):
    e = _engine(app_data, base_url=stub.url, model="ocr-model")
    r = e.check()
    assert r.ok, r.message
    assert stub.requests[0]["path"] == "/v1/models"


def test_check_reports_a_missing_model_and_bad_credentials(app_data, stub):
    e = _engine(app_data, base_url=stub.url, model="other")
    r = e.check()
    assert not r.ok and r.kind == "config" and "ocr-model" in r.message
    stub.models = (401, {"error": {"message": "no"}})
    r = e.check()
    assert not r.ok and r.kind == "auth"


def test_check_without_settings_says_what_is_missing(app_data):
    r = _engine(app_data).check()
    assert not r.ok and r.kind == "config" and "Endpoint URL" in r.message


def test_api_key_is_never_logged(app_data, stub, capsys):
    stub.reply = (401, {"error": {"message": "nope"}})
    e = _engine(app_data, base_url=stub.url, model="m")
    e.ctx.secrets.set("api_key", "sk-secret-value")
    with pytest.raises(Exception) as ei:
        e.recognize_batch([PAGE], [])
    assert "sk-secret-value" not in str(ei.value)
    assert "sk-secret-value" not in capsys.readouterr().out
