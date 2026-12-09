# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The plugin index is signed with minisign and refused when it does not
verify (#129, docs/plugin-store.md §3).

Signatures are produced here in minisign's exact format from a throwaway
Ed25519 key, so the verifier is tested against the format, not against
itself.
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import json
import os
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from aglaia.app_data import minisign


def _keypair(key_id: bytes | None = None):
    sk = Ed25519PrivateKey.generate()
    kid = key_id or os.urandom(8)
    pk = sk.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    pub = ("untrusted comment: minisign public key\n"
           + base64.b64encode(b"Ed" + kid + pk).decode() + "\n")
    return sk, kid, pub


def _sign(sk, kid, message: bytes, *, trusted="timestamp:1 file:index.json",
          prehash=True) -> str:
    alg = b"ED" if prehash else b"Ed"
    signed = hashlib.blake2b(message, digest_size=64).digest() if prehash else message
    sig = sk.sign(signed)
    gsig = sk.sign(sig + trusted.encode())
    return ("untrusted comment: signature from minisign secret key\n"
            + base64.b64encode(alg + kid + sig).decode() + "\n"
            + f"trusted comment: {trusted}\n"
            + base64.b64encode(gsig).decode() + "\n")


# ── the verifier ────────────────────────────────────────────────────────────

def test_a_good_signature_verifies_and_returns_the_trusted_comment():
    sk, kid, pub = _keypair()
    msg = b'{"plugins": []}'
    assert minisign.verify(msg, _sign(sk, kid, msg), pub) == \
        "timestamp:1 file:index.json"


def test_the_legacy_unhashed_form_verifies_too():
    sk, kid, pub = _keypair()
    msg = b"index"
    minisign.verify(msg, _sign(sk, kid, msg, prehash=False), pub)


def test_a_bare_base64_public_key_line_is_accepted():
    sk, kid, pub = _keypair()
    minisign.verify(b"x", _sign(sk, kid, b"x"), pub.splitlines()[1])


def test_altered_content_is_refused():
    sk, kid, pub = _keypair()
    sig = _sign(sk, kid, b'{"plugins": []}')
    with pytest.raises(minisign.SignatureError, match="does not match"):
        minisign.verify(b'{"plugins": [{"slug": "evil"}]}', sig, pub)


def test_another_key_is_refused_and_named():
    sk, kid, _ = _keypair()
    _, _, other_pub = _keypair()
    with pytest.raises(minisign.SignatureError, match="another key"):
        minisign.verify(b"x", _sign(sk, kid, b"x"), other_pub)


def test_same_key_id_but_different_key_is_refused():
    kid = b"\x01" * 8
    sk, _, _ = _keypair(kid)
    _, _, impostor_pub = _keypair(kid)
    with pytest.raises(minisign.SignatureError, match="does not match"):
        minisign.verify(b"x", _sign(sk, kid, b"x"), impostor_pub)


def test_an_altered_trusted_comment_is_refused():
    sk, kid, pub = _keypair()
    lines = _sign(sk, kid, b"x").splitlines()
    lines[2] = "trusted comment: timestamp:9999999999"
    with pytest.raises(minisign.SignatureError, match="trusted comment"):
        minisign.verify(b"x", "\n".join(lines), pub)


@pytest.mark.parametrize("junk", ["", "not a signature", "a\nb\nc\nd"])
def test_garbage_is_a_signature_error_not_a_crash(junk):
    _, _, pub = _keypair()
    with pytest.raises(minisign.SignatureError):
        minisign.verify(b"x", junk, pub)


# ── fetch_index with signing on ─────────────────────────────────────────────

INDEX = json.dumps({"plugins": [
    {"slug": "good-one", "kind": "destinations", "name": "Good",
     "version": "1.0.0"}]})
EVIL = json.dumps({"plugins": [
    {"slug": "evil-one", "kind": "destinations", "name": "Evil",
     "version": "6.6.6"}]})


@pytest.fixture()
def reg(tmp_path, monkeypatch):
    monkeypatch.setenv("AGLAIA_APP_DATA_DIR", str(tmp_path / "appdata"))
    import aglaia.app_data as ad
    import aglaia.app_data.plugin_ctx as pc
    import aglaia.app_data.plugin_registry as r
    importlib.reload(ad)
    importlib.reload(pc)
    importlib.reload(r)
    return r


def _serve(monkeypatch, files: dict[str, str]):
    """Fake the registry: `files` maps a file name to its text; a missing
    name answers 404."""
    import httpx

    class _R:
        def __init__(self, text):
            self.status_code = 200 if text is not None else 404
            self.text = text or ""

    class _C:
        def __enter__(self): return self
        def __exit__(self, *a): return False

        def get(self, url, **kw):
            return _R(files.get(url.rsplit("/", 1)[-1]))

    monkeypatch.setattr(httpx, "Client", lambda **kw: _C())


def test_a_signed_index_is_accepted_and_marked_signed(reg, monkeypatch):
    sk, kid, pub = _keypair()
    monkeypatch.setattr(reg, "INDEX_PUBLIC_KEY", pub)
    _serve(monkeypatch, {"index.json": INDEX,
                         "index.json.minisig": _sign(sk, kid, INDEX.encode())})
    idx = reg.fetch_index()
    assert idx.signed is True and not idx.error
    assert [e.slug for e in idx.entries] == ["good-one"]


def test_a_tampered_index_is_refused_and_not_cached(reg, monkeypatch):
    sk, kid, pub = _keypair()
    monkeypatch.setattr(reg, "INDEX_PUBLIC_KEY", pub)
    _serve(monkeypatch, {"index.json": EVIL,
                         "index.json.minisig": _sign(sk, kid, INDEX.encode())})
    idx = reg.fetch_index()
    assert idx.entries == []
    assert "signature was refused" in idx.error
    assert not reg._cache_path().exists()


def test_a_missing_signature_is_refused(reg, monkeypatch):
    _, _, pub = _keypair()
    monkeypatch.setattr(reg, "INDEX_PUBLIC_KEY", pub)
    _serve(monkeypatch, {"index.json": INDEX})
    idx = reg.fetch_index()
    assert idx.entries == [] and "404" in idx.error


def test_a_refused_index_falls_back_to_the_last_verified_copy(reg, monkeypatch):
    sk, kid, pub = _keypair()
    monkeypatch.setattr(reg, "INDEX_PUBLIC_KEY", pub)
    good_sig = _sign(sk, kid, INDEX.encode())
    _serve(monkeypatch, {"index.json": INDEX, "index.json.minisig": good_sig})
    reg.fetch_index()                                   # caches the good pair

    _serve(monkeypatch, {"index.json": EVIL, "index.json.minisig": good_sig})
    idx = reg.fetch_index()
    assert [e.slug for e in idx.entries] == ["good-one"]
    assert "signature was refused" in idx.error and "last copy" in idx.error
    assert idx.signed is True


def test_an_unsigned_cache_is_not_trusted_once_signing_is_on(reg, monkeypatch):
    """A copy cached before signing existed, or edited on disk, is refused."""
    cache = reg._cache_path()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(EVIL, encoding="utf-8")
    _, _, pub = _keypair()
    monkeypatch.setattr(reg, "INDEX_PUBLIC_KEY", pub)

    import httpx

    def _boom(**kw):
        raise httpx.ConnectError("no network")
    monkeypatch.setattr(httpx, "Client", _boom)
    idx = reg.fetch_index()
    assert idx.entries == []


def test_without_a_key_the_index_is_accepted_unsigned(reg, monkeypatch):
    monkeypatch.setattr(reg, "INDEX_PUBLIC_KEY", "")
    _serve(monkeypatch, {"index.json": INDEX})
    idx = reg.fetch_index()
    assert idx.signed is False
    assert [e.slug for e in idx.entries] == ["good-one"]


# ── Interop with the real minisign binary ──
# tests/fixtures/minisign holds a throwaway key pair's public half and two
# signatures made by `minisign` 0.12 itself (pre-hashed default and legacy -l).

_REAL = Path(__file__).parent / "fixtures" / "minisign"


@pytest.mark.parametrize("sig", ["m.json.minisig", "legacy.minisig"])
def test_a_signature_made_by_minisign_verifies(sig):
    from aglaia.app_data.minisign import verify
    verify((_REAL / "m.json").read_bytes(), (_REAL / sig).read_text(),
           (_REAL / "t.pub").read_text())


def test_a_minisign_signature_over_other_bytes_is_refused():
    from aglaia.app_data.minisign import SignatureError, verify
    with pytest.raises(SignatureError):
        verify((_REAL / "m.json").read_bytes() + b" ",
               (_REAL / "m.json.minisig").read_text(), (_REAL / "t.pub").read_text())


def test_the_shipped_key_is_a_minisign_key():
    from aglaia.app_data import plugin_registry
    from aglaia.app_data.minisign import parse_public_key
    key_id, _ = parse_public_key(plugin_registry.INDEX_PUBLIC_KEY)
    assert key_id[::-1].hex().upper() == "A139FDE8B178D01C"
