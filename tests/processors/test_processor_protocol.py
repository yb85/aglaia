# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The processor protocol: what the host reads off a processor CLASS instead
of keying a table by its name (docs/processors-review.md §4)."""
import ast
import inspect
import pathlib

import pytest

from aglaia.meta_schema import kind_of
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


# ── #140: REQUIRES_META / PROVIDES_META / OPTIONAL_META ──────────────

#: Host plumbing — written/read by the chain, the replay and manual.py for
#: every step, so no processor declares them.
PLUMBING = {"replay_kind", "replay_params", "status", "manual", "manual_dropped",
            "manual_overrides", "manual_overrides_all", "gpu"}

#: Helpers that take a meta dict and touch one known key.
HELPER_READS = {("_erase", "get"): "erase", ("_tm", "cached_char_height"): "char_h_frac"}
HELPER_WRITES = {("_erase", "add"): "erase", ("_erase", "carry"): "erase"}
KEY_CONSTS = {("_erase", "META_KEY"): "erase", ("_tm", "META_KEY"): "char_h_frac"}


def _is_meta(n) -> bool:
    return ((isinstance(n, ast.Attribute) and n.attr == "meta")
            or (isinstance(n, ast.Name) and n.id == "meta"))


def _key(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, str):
        return n.value
    if (isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)):
        return KEY_CONSTS.get((n.value.id, n.attr))
    return None


def scan_meta(src: str) -> tuple[set[str], set[str]]:
    """(reads, writes) of ImageBuffer.meta keys in a module's source."""
    reads: set[str] = set()
    writes: set[str] = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Subscript) and _is_meta(node.value):
            if (k := _key(node.slice)) is not None:
                (writes if isinstance(node.ctx, (ast.Store, ast.Del)) else reads).add(k)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            f = node.func
            if _is_meta(f.value):
                if f.attr in ("get", "pop", "setdefault") and node.args:
                    if (k := _key(node.args[0])) is not None:
                        (writes if f.attr == "setdefault" else reads).add(k)
                elif f.attr == "update":
                    for a in node.args:
                        if isinstance(a, ast.Dict):
                            writes |= {k for k in map(_key, a.keys) if k}
                    writes |= {kw.arg for kw in node.keywords if kw.arg}
            elif isinstance(f.value, ast.Name) and node.args and any(
                    _is_meta(a) for a in node.args[:1]):
                h = (f.value.id, f.attr)
                if h in HELPER_READS:
                    reads.add(HELPER_READS[h])
                if h in HELPER_WRITES:
                    writes.add(HELPER_WRITES[h])
        elif (isinstance(node, ast.Compare) and len(node.ops) == 1
              and isinstance(node.ops[0], (ast.In, ast.NotIn))
              and _is_meta(node.comparators[0])):
            if (k := _key(node.left)) is not None:
                reads.add(k)
    return reads, writes


def _builtin_processors():
    out = []
    for name, cls in processor_classes().items():
        mod = inspect.getmodule(cls)
        if mod is None or not mod.__name__.startswith("aglaia.processors."):
            continue
        out.append(pytest.param(cls, pathlib.Path(mod.__file__), id=name))
    return out


def test_the_scan_sees_meta_traffic():
    """Guard against a scan that matches nothing and passes vacuously."""
    from aglaia.processors import TrapezoidalCorrection as T
    r, w = scan_meta(pathlib.Path(T.__file__).read_text("utf-8"))
    assert {"page_side", "roi"} <= r and {"char_h_frac", "trapezoid_success"} <= w
    assert len(_builtin_processors()) >= 7


@pytest.mark.parametrize("cls,path", _builtin_processors())
def test_meta_declarations_match_the_source(cls, path):
    reads, writes = scan_meta(path.read_text("utf-8"))
    host = PLUMBING | {k for k in reads | writes if k.startswith("_")}
    provides = cls.declared_meta("provides")
    may_read = provides | cls.declared_meta("requires") | cls.declared_meta("optional")
    assert writes - host <= provides, (
        f"{cls.__name__} writes {sorted(writes - host - provides)} "
        f"without declaring them in PROVIDES_META")
    assert reads - host <= may_read, (
        f"{cls.__name__} reads {sorted(reads - host - may_read)} without "
        f"declaring them in REQUIRES_META / OPTIONAL_META")


@pytest.mark.parametrize("cls,path", _builtin_processors())
def test_declared_keys_are_in_the_schema(cls, path):
    for which in ("provides", "requires", "optional"):
        for key in cls.declared_meta(which):
            assert kind_of(key) is not None, f"{cls.__name__}: {which} {key!r}"


def test_a_dict_declaration_still_counts_as_its_keys():
    class _Old(_Plain):
        PROVIDES_META = {"stamps_found": "how many"}
    assert _Old.declared_meta("provides") == {"stamps_found"}
    assert _Plain.declared_meta("requires") == frozenset()


def test_shipped_pipelines_meet_their_requirements():
    import yaml

    from aglaia.processors.registry import get_processor
    from aglaia.workers.Initializer import unmet_meta_requirements
    pipes = sorted(pathlib.Path("aglaia/config/pipelines").glob("*.yaml"))
    assert pipes
    for p in pipes:
        steps = [(s.get("name", s["processor"]), s["processor"],
                  get_processor(s["processor"]).processor_cls)
                 for s in yaml.safe_load(p.read_text("utf-8"))["pipeline"]]
        assert unmet_meta_requirements(steps) == [], p.name


def test_a_requirement_must_be_provided_upstream_not_downstream():
    from aglaia.workers.Initializer import unmet_meta_requirements

    class _Needs(_Plain):
        REQUIRES_META = {"page_side"}

    class _Gives(_Plain):
        PROVIDES_META = {"page_side"}

    assert unmet_meta_requirements([("a", "Gives", _Gives), ("b", "Needs", _Needs)]) == []
    assert unmet_meta_requirements([("b", "Needs", _Needs), ("a", "Gives", _Gives)]) == [
        ("b", "Needs", "page_side")]


def test_the_chain_refuses_an_unmet_requirement_before_the_run(tmp_path, monkeypatch):
    """End to end, same door as MissingProcessorError: a step needing a key
    only a LATER step provides is refused at build."""
    import multiprocessing
    from types import SimpleNamespace

    from aglaia.processors.SkewFinder import SkewFinder
    from aglaia.workers import Initializer
    from aglaia.workers.Initializer import (
        MissingProcessorError,
        UnmetMetaRequirementError,
    )
    monkeypatch.setattr(SkewFinder, "REQUIRES_META", {"page_side"})
    yaml_path = tmp_path / "p.yaml"
    yaml_path.write_text(
        "name: test\npipeline:\n"
        "  - name: deskew\n    processor: SkewFinder\n"
        "  - name: split\n    processor: PageDetector\n", encoding="utf-8")
    args = SimpleNamespace(
        pipeline=yaml_path, workers=1, debug=False, options={"paths": {}},
        db_path=str(tmp_path / "p.agl"), workspace_dir=tmp_path,
        max_pages=None, dpi=300)
    with pytest.raises(UnmetMetaRequirementError) as got:
        Initializer.create_processing_chain(
            args, multiprocessing.Queue(), db_path=str(tmp_path / "p.agl"))
    assert isinstance(got.value, MissingProcessorError)
    assert got.value.unmet == [("deskew", "SkewFinder", "page_side")]
    assert "page_side" in str(got.value) and "deskew" in got.value.processors[0]
