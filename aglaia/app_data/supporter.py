# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The key a supporter gets with the thank-you message: it hides the tip
buttons. Only its hash is here, as this source is public."""

from __future__ import annotations

import hashlib
import unicodedata

_KEY_SHA256 = "dcf24c98853b5f6da7cdc1394a717232855e5fb587ca217da7f657c1de9f3ab4"


def _digest(text: str) -> str:
    """Of the letters and digits alone: a mail program may change the dash,
    the case or the spaces, and a person may add the accent."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", text).upper()
                    if c.isascii() and c.isalnum())
    return hashlib.sha256(b"aglaia-supporter:" + plain.encode()).hexdigest()


def is_supporter_key(text: str) -> bool:
    return _digest(text) == _KEY_SHA256
