# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

from enum import IntEnum

class Status(IntEnum):
    PENDING = 0
    SUCCESS = 1
    WARNING = 2
    ERROR = 3
    REVIEW = 4

STATUS_COLORS = {
    Status.PENDING: "gray",
    Status.SUCCESS: "green",
    Status.WARNING: "yellow",
    Status.ERROR: "red",
    Status.REVIEW: "purple"
}


# ── review flags (#249) ─────────────────────────────────────────────────────
# A geometric step that produced its output but doubts it says so: it sets its
# own node to Status.REVIEW and adds reasons to `meta["review_reasons"]`, a
# list of stable `"<step>:<check>"` codes ("trap:shear", "dewarp:stretch_weak",
# …). The list describes the PAGE, so it rides downstream like any label and
# each step only ever rewrites its own prefix: re-running a step replaces its
# reasons and keeps the others'. The output pixels are never changed by a
# flag — a REVIEW page is exported exactly as a SUCCESS one; the flag is there
# so the user can find it (GUI badge + filter, the list at the end of
# `aglaia run`).
REVIEW_REASONS = "review_reasons"


def flag_for_review(meta: dict, reasons, *, owner: str,
                    inherited: "dict | None" = None) -> list:
    """Replace `owner`'s reasons in ``meta["review_reasons"]`` by
    ``reasons`` (bare check names, prefixed here) and set the step's status
    to REVIEW when there is at least one. ``inherited`` is the input's meta
    when the step returns a FRESH buffer (its list is the page's so far);
    default: ``meta`` itself, for a step that works in place. Returns the
    merged list."""
    src = meta if inherited is None else inherited
    prefix = owner + ":"
    kept = [r for r in (src.get(REVIEW_REASONS) or [])
            if not str(r).startswith(prefix)]
    own = [prefix + str(r) for r in reasons]
    merged = kept + [r for r in own if r not in kept]
    if merged or REVIEW_REASONS in src:
        meta[REVIEW_REASONS] = merged
    if own:
        meta["status"] = int(Status.REVIEW)
    return merged
