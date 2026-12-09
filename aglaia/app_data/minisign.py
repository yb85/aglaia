# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Verify a minisign signature — the format of the plugin index's
`index.json.minisig` (docs/plugin-store.md §3).

Only verification lives here: signing is an offline release step done with
the stock `minisign` tool, so the app never holds or parses a secret key.

Format (https://jedisct1.github.io/minisign/):

    public key, line 2:  base64( "Ed" | key_id[8] | ed25519_pk[32] )
    signature file:      untrusted comment: …
                         base64( alg[2] | key_id[8] | sig[64] )
                         trusted comment: …
                         base64( global_sig[64] )

`alg` is "ED" (the message pre-hashed with BLAKE2b-512, minisign's default)
or "Ed" (legacy, the raw message). `global_sig` signs `sig | trusted comment`,
so the trusted comment cannot be altered either.
"""

from __future__ import annotations

import base64
import binascii
import hashlib


class SignatureError(ValueError):
    """The signature is malformed, made by another key, or does not verify."""


def _b64(text: str, what: str) -> bytes:
    try:
        return base64.b64decode(text.strip(), validate=True)
    except (binascii.Error, ValueError):
        raise SignatureError(f"the {what} is not valid base64") from None


def parse_public_key(text: str) -> tuple[bytes, bytes]:
    """`(key_id, raw_ed25519_key)` from a minisign public key — the full
    `.pub` file, or just its base64 line."""
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if lines and lines[0].startswith("untrusted comment:"):
        lines = lines[1:]
    if len(lines) != 1:
        raise SignatureError("the public key is not a minisign public key")
    raw = _b64(lines[0], "public key")
    if len(raw) != 42 or raw[:2] != b"Ed":
        raise SignatureError("the public key is not a minisign Ed25519 key")
    return raw[2:10], raw[10:]


def verify(message: bytes, signature: str, public_key: str) -> str:
    """Check `signature` (the `.minisig` text) over `message` with
    `public_key`. Returns the trusted comment; raises `SignatureError`."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PublicKey,
    )

    key_id, pk_raw = parse_public_key(public_key)
    lines = signature.strip().splitlines()
    if len(lines) != 4 or not lines[0].startswith("untrusted comment:") \
            or not lines[2].startswith("trusted comment: "):
        raise SignatureError("the signature file is not in minisign format")
    sig_blob = _b64(lines[1], "signature")
    if len(sig_blob) != 74:
        raise SignatureError("the signature has the wrong length")
    alg, sig_key_id, sig = sig_blob[:2], sig_blob[2:10], sig_blob[10:]
    if sig_key_id != key_id:
        raise SignatureError(
            "the signature was made by another key "
            f"({sig_key_id[::-1].hex().upper()}, expected "
            f"{key_id[::-1].hex().upper()})")
    if alg == b"ED":
        signed = hashlib.blake2b(message, digest_size=64).digest()
    elif alg == b"Ed":
        signed = message
    else:
        raise SignatureError("the signature uses an unknown algorithm")
    trusted = lines[2][len("trusted comment: "):]
    global_sig = _b64(lines[3], "trusted-comment signature")

    pk = Ed25519PublicKey.from_public_bytes(pk_raw)
    try:
        pk.verify(sig, signed)
    except InvalidSignature:
        raise SignatureError(
            "the signature does not match the content") from None
    try:
        pk.verify(global_sig, sig + trusted.encode("utf-8"))
    except InvalidSignature:
        raise SignatureError(
            "the trusted comment has been altered") from None
    return trusted
