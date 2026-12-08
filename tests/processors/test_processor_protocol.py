# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The processor protocol: what the host reads off a processor CLASS instead
of keying a table by its name (docs/processors-review.md §4)."""
from aglaia.processors.abstraction import AbstractImageProcessor, ReplayTrait
from aglaia.processors.registry import processor_classes
from aglaia.workers.oplog import format_op


class _Plain(AbstractImageProcessor):
    """A processor that declares nothing beyond the bare minimum."""
    def process(self, buffer):
        return buffer


# ── #142: summary(meta) ───────────────────────────────────────────────

def test_summary_defaults_to_empty_so_the_line_is_the_size_chain():
    assert _Plain.summary({"roi": [[0, 0]]}) == ""
    line = format_op("pipeline.Plain", 12.0, color=False, size_chain="(10×20@300)",
                     summary=_Plain.summary({}))
    assert line.rstrip().endswith("(10×20@300)  12ms")


def test_summary_is_printed_after_the_timing():
    line = format_op("pipeline.X", 12.0, color=False, size_chain="(1×1)",
                     summary="fallback: too few spans", n=3)
    assert "12ms  fallback: too few spans  n=3" in line


def test_summary_brackets_do_not_break_rich_markup():
    line = format_op("pipeline.X", 1.0, color=True, summary="a [b] c")
    assert "\\[b]" in line


def test_every_registered_processor_summarises_any_meta_without_raising():
    for name, cls in processor_classes().items():
        assert isinstance(cls.summary({}), str), name


def test_dewarper_summary_reads_its_meta():
    from aglaia.processors.PageDewarper import PageDewarper
    assert "too few spans" in PageDewarper.summary(
        {"fallback_reason": "too few spans (3 < 6)"})
    assert PageDewarper.summary({"success": True}) == ""


# ── #142: the debug strip band is keyed by trait ──────────────────────

def test_debug_strip_band_follows_the_trait_not_the_name():
    from aglaia.gui import DebugViewerTab as dv
    for cls in processor_classes().values():
        trait = cls.REPLAY_TRAIT
        if trait is None:
            continue
        assert trait.value in dv._BAND_HUES and trait.value in dv._BAND_LIGHT
    assert set(dv._BAND_HUES) == {t.value for t in ReplayTrait}
    # Consecutive rows of one band alternate; unknown → zebra fallback.
    assert dv._band_for("coordinate", 0) != dv._band_for("coordinate", 1)
    assert dv._band_for(None, 0) in (dv.COLOR_BG_ZEBRA_EVEN, dv.COLOR_BG_ZEBRA_ODD)
    assert dv._trait_of("SkewFinder") == "coordinate"
    assert dv._trait_of("NoSuchProcessor") is None
