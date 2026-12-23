# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Marks a string for translation where Qt is not imported.

`scripts/i18n_extract.sh` finds the literal `QT_TRANSLATE_NOOP(context, text)`
calls; the GUI translates the text when it shows it."""


def QT_TRANSLATE_NOOP(context: str, text: str) -> str:  # noqa: N802 — Qt naming
    return text
