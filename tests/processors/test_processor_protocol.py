# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The processor protocol: what the host reads off a processor CLASS instead
of keying a table by its name (docs/processors-review.md §4)."""
import ast
import copy
import inspect
import pathlib

import cv2
import numpy as np
import pytest

from aglaia import meta_schema as ms
from aglaia.ImageBuffer import ImageBuffer, ImageType
from aglaia.Status import Status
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
        {"fallback_reason": "too few spans (3 < 6)", "success": False,
         "status": int(Status.WARNING)})
    assert PageDewarper.summary({"success": True}) == ""


def test_dewarper_summary_ignores_an_upstream_fallback_reason():
    """A successful dewarp after a failed keystone inherits its reason."""
    from aglaia.processors.PageDewarper import PageDewarper
    keystone = {"fallback_reason": "too few baselines", "trapezoid_success": False}
    assert PageDewarper.summary({**keystone, "success": True,
                                 "status": int(Status.SUCCESS)}) == ""
    assert PageDewarper.summary({**keystone, "success": False,
                                 "status": int(Status.ERROR)}) == "failed"


# ── #142: the debug strip band is keyed by trait ──────────────────────

def test_debug_strip_band_follows_the_trait_not_the_name():
    # The macOS CI job syncs without the `gui` extra: no PySide6 there.
    pytest.importorskip("PySide6")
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


def test_a_step_dropped_for_bad_options_provides_nothing(tmp_path, monkeypatch):
    """A provider whose options fail to build is not in the chain, so a later
    step needing its key must be refused at build."""
    import dataclasses
    import multiprocessing
    from types import SimpleNamespace

    from aglaia.processors import registry as _registry
    from aglaia.processors.DPIfixer import DPIfixer, DPIfixerOption
    from aglaia.processors.SkewFinder import SkewFinder
    from aglaia.workers import Initializer
    from aglaia.workers.Initializer import UnmetMetaRequirementError
    monkeypatch.setattr(DPIfixer, "PROVIDES_META", {"page_side"})
    monkeypatch.setattr(SkewFinder, "REQUIRES_META", {"page_side"})
    yaml_path = tmp_path / "p.yaml"
    yaml_path.write_text(
        "name: test\npipeline:\n"
        "  - name: dpi\n    processor: DPIfixer\n"
        "  - name: deskew\n    processor: SkewFinder\n", encoding="utf-8")

    @dataclasses.dataclass
    class _BadOpt(DPIfixerOption):
        def __post_init__(self):
            raise ValueError("bad options")
    real = _registry.get_processor
    monkeypatch.setattr(_registry, "get_processor", lambda n: (
        dataclasses.replace(real(n), option_cls=_BadOpt) if n == "DPIfixer"
        else real(n)))
    args = SimpleNamespace(
        pipeline=yaml_path, workers=1, debug=False, options={"paths": {}},
        db_path=str(tmp_path / "p.agl"), workspace_dir=tmp_path,
        max_pages=None, dpi=300)
    with pytest.raises(UnmetMetaRequirementError) as got:
        Initializer.create_processing_chain(
            args, multiprocessing.Queue(), db_path=str(tmp_path / "p.agl"))
    assert got.value.unmet == [("deskew", "SkewFinder", "page_side")]


# ── #139: the base class carries coordinate meta through every warp ──

FIX = pathlib.Path(__file__).parent / "fixtures" / "dewarp_input_0.pkl"


def _text_page(w=1200, h=1600):
    img = np.full((h, w), 255, np.uint8)
    for i in range(22):
        y = 80 + i * 56 + 24
        for x in range(80, w - 150, 92):
            cv2.rectangle(img, (x, y), (x + 70, y + 8), 0, cv2.FILLED)
    return img


def _dpi_case():
    from aglaia.processors.DPIfixer import DPIfixer, DPIfixerOption
    buf = ImageBuffer(np.full((400, 300), 220, np.uint8), ImageType.GRAY, dpi=150.0)
    return DPIfixer(DPIfixerOption(min_dpi=300, max_dpi=300)), buf


def _skew_case():
    from aglaia.processors.SkewFinder import SkewFinder, SkewFinderOption
    buf = ImageBuffer(_text_page(600, 800), ImageType.BW, dpi=300.0)
    buf.meta["manual_overrides"] = {"skew_deg": 4.0}     # a known rotation
    return SkewFinder(SkewFinderOption()), buf


def _trap_case():
    from aglaia.processors.TrapezoidalCorrection import (TrapezoidalCorrection,
                                                         TrapezoidalOption)
    img = _text_page()
    h, w = img.shape
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[60, 0], [w - 60, 30], [w, h], [0, h - 30]])
    img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h),
                              flags=cv2.INTER_NEAREST, borderValue=255)
    buf = ImageBuffer(img, ImageType.BW, dpi=300.0)
    return TrapezoidalCorrection(TrapezoidalOption(min_line_count=4)), buf


def _dewarp_case():
    import pickle
    from aglaia.processors.PageDewarper import DewarpOption, PageDewarper
    with open(FIX, "rb") as f:
        m = pickle.load(f)
    img = cv2.imdecode(np.frombuffer(m["buf_png"], np.uint8), cv2.IMREAD_UNCHANGED)
    buf = ImageBuffer(img.copy(), m["type"], dpi=m["dpi"], filestem=m["filestem"])
    buf.meta = {k: v for k, v in m["meta"].items()
                if k in ("page_side", "char_h_frac")}
    return PageDewarper(DewarpOption()), buf


def _rectify_case():
    """The dewarp's page through the joint step (#257): whichever way it
    goes (joint, or the trap → dewarp pair), the carried geometry must be
    its one stamped transform."""
    from aglaia.processors.PageRectifier import PageRectifier, RectifierOption
    _, buf = _dewarp_case()
    return PageRectifier(RectifierOption()), buf


#: One input per built-in COORDINATE processor that makes it actually warp.
COORD_CASES = {"DPIfixer": _dpi_case, "SkewFinder": _skew_case,
               "TrapezoidalCorrection": _trap_case, "PageDewarper": _dewarp_case,
               "PageRectifier": _rectify_case}


def _with_geometry(buf):
    h, w = buf.buffer.shape[:2]
    buf.meta["roi"] = [[30.0, 40.0], [w - 50.0, 35.0], [w - 40.0, h - 60.0],
                       [25.0, h - 30.0]]
    buf.meta["erase"] = [[[w * .2, h * .2], [w * .35, h * .2], [w * .35, h * .3],
                          [w * .2, h * .3]]]
    return buf


def test_every_builtin_coordinate_processor_has_a_case():
    coord = {n for n, c in processor_classes().items()
             if c.REPLAY_TRAIT is ReplayTrait.COORDINATE
             and inspect.getmodule(c).__name__.startswith("aglaia.processors.")}
    assert coord == set(COORD_CASES)


@pytest.mark.parametrize("name", sorted(COORD_CASES))
def test_carried_coordinates_are_the_replay_transform_of_the_input(name):
    """Forward and replay share one geometry: what run() leaves in roi/erase
    is exactly the class's own transform applied to the input's."""
    proc, buf = COORD_CASES[name]()
    buf = _with_geometry(buf)
    h, w = buf.buffer.shape[:2]
    before = copy.deepcopy(dict(buf.meta))
    out = proc.run(buf)
    params = out.meta.get("replay_params")
    assert params is not None, f"{name} did not warp on its test input"
    warp = type(proc).replay_transform(params, (w, h))
    expected = ms.carry_geometric(before, warp, (w, h))
    assert out.meta["roi"] == expected["roi"]
    assert out.meta["erase"] == expected["erase"]
    assert out.meta["roi"] != before["roi"]


@pytest.mark.parametrize("name", sorted(COORD_CASES))
def test_a_newly_declared_coordinate_key_is_carried_with_no_processor_code(name):
    """Declare a key nobody has heard of; every COORDINATE step moves it
    exactly as it moves roi / erase."""
    ms.declare_meta("zz_probe_poly", ms.MetaKind.POLYGON)
    ms.declare_meta("zz_probe_polys", ms.MetaKind.POLYGONS)
    try:
        proc, buf = COORD_CASES[name]()
        buf = _with_geometry(buf)
        buf.meta["zz_probe_poly"] = copy.deepcopy(buf.meta["roi"])
        buf.meta["zz_probe_polys"] = copy.deepcopy(buf.meta["erase"])
        out = proc.run(buf)
        assert out.meta["zz_probe_poly"] == out.meta["roi"]
        assert out.meta["zz_probe_polys"] == out.meta["erase"]
    finally:
        ms.META_SCHEMA.pop("zz_probe_poly", None)
        ms.META_SCHEMA.pop("zz_probe_polys", None)


def test_a_fresh_output_inherits_the_pages_meta():
    """TrapezoidalCorrection builds a fresh buffer; page_side and friends ride
    along without an allow-list, records and plumbing do not."""
    proc, buf = _trap_case()
    buf.meta.update({"page_side": "left", "blank_page": False,
                     "column_quad": [[0, 0], [1, 0], [1, 1]],
                     "replay_kind": "rotate", "replay_params": {"x": 1}})
    out = proc.run(buf)
    assert out is not buf
    assert out.meta["page_side"] == "left" and out.meta["blank_page"] is False
    assert out.meta["replay_kind"] == "perspective"
    assert out.meta.get("column_quad") != [[0, 0], [1, 0], [1, 1]]


def test_no_warp_means_coordinates_ride_unchanged():
    from aglaia.processors.DPIfixer import DPIfixer, DPIfixerOption
    buf = _with_geometry(ImageBuffer(np.full((40, 30), 9, np.uint8),
                                     ImageType.GRAY, dpi=300.0))
    before = copy.deepcopy(buf.meta["roi"])
    out = DPIfixer(DPIfixerOption(min_dpi=100, max_dpi=600)).run(buf)
    assert out.meta["roi"] == before


def test_a_dewarp_passthrough_moves_coordinates_by_its_padding():
    from aglaia.processors.PageDewarper import PageDewarper
    from aglaia.processors.replay_transform import AffineTransform
    t = PageDewarper.forward_transform(None, (100, 200), (140, 240))
    assert isinstance(t, AffineTransform)
    assert t.map_points(np.float32([[1, 2]])).tolist() == [[21.0, 22.0]]
    assert PageDewarper.forward_transform(None, (100, 200), (100, 200)) is None


def test_a_plugin_coordinate_step_gets_the_carry_for_free():
    """A COORDINATE plugin that implements only process() + replay_transform."""
    from aglaia.processors.replay_transform import AffineTransform

    class Shift(AbstractImageProcessor):
        REPLAY_TRAIT = ReplayTrait.COORDINATE

        @classmethod
        def replay_transform(cls, params, in_wh):
            return AffineTransform.translation(params["dx"], 0, in_wh)

        def process(self, buffer):
            buffer.buffer = np.roll(buffer.buffer, 5, axis=1)
            buffer.meta["replay_kind"] = "shift"
            buffer.meta["replay_params"] = {"dx": 5}
            return buffer

    buf = _with_geometry(ImageBuffer(np.zeros((100, 100), np.uint8),
                                     ImageType.GRAY, dpi=300.0))
    out = Shift(None).run(buf)
    assert out.meta["roi"][0] == [35.0, 40.0]
    assert out.meta["erase"][0][0] == [25.0, 20.0]


@pytest.mark.parametrize("empty", [None, []])
@pytest.mark.parametrize("name", ["SkewFinder", "TrapezoidalCorrection"])
def test_a_roi_the_step_writes_itself_is_not_overwritten_by_an_empty_input(name, empty):
    """Input `roi: None` / `[]` → the step writes a fresh full-frame roi; the
    carry must neither pop it nor write the empty input value back."""
    proc, buf = COORD_CASES[name]()
    buf.meta["roi"] = empty
    out = proc.run(buf)
    roi = out.meta.get("roi")
    assert roi, f"{name} lost the roi it wrote (got {roi!r})"
    assert len(roi) == 4


def test_a_trapezoid_fallback_keeps_the_roi_it_writes():
    from aglaia.processors.TrapezoidalCorrection import (TrapezoidalCorrection,
                                                         TrapezoidalOption)
    buf = ImageBuffer(np.full((300, 200), 255, np.uint8), ImageType.BW, dpi=300.0)
    buf.meta["roi"] = None
    out = TrapezoidalCorrection(TrapezoidalOption()).run(buf)
    assert out.meta["trapezoid_success"] is False
    assert out.meta["roi"] == [[0.0, 0.0], [199.0, 0.0], [199.0, 299.0], [0.0, 299.0]]


class _BrokenWarp(AbstractImageProcessor):
    REPLAY_TRAIT = ReplayTrait.COORDINATE

    def process(self, buffer):
        buffer.meta["replay_kind"] = "broken"
        buffer.meta["replay_params"] = {"x": 1}
        return buffer


def test_a_raising_replay_transform_drops_coordinates_not_the_page(capsys):
    class Raises(_BrokenWarp):
        @classmethod
        def replay_transform(cls, params, in_wh):
            raise RuntimeError("boom")

    buf = _with_geometry(ImageBuffer(np.zeros((50, 50), np.uint8),
                                     ImageType.GRAY, dpi=300.0))
    buf.meta["page_side"] = "left"
    out = Raises(None).run(buf)
    assert "roi" not in out.meta and "erase" not in out.meta
    assert out.meta["page_side"] == "left"
    Raises(None).run(_with_geometry(ImageBuffer(np.zeros((50, 50), np.uint8),
                                                ImageType.GRAY, dpi=300.0)))
    assert capsys.readouterr().out.count("could not build its warp") == 1


def test_a_warp_whose_mapper_fails_drops_coordinates_not_the_page():
    class NoMapper:
        def polygon_mapper(self, hw):
            raise ValueError("no grid")

    class BadMapper(_BrokenWarp):
        @classmethod
        def replay_transform(cls, params, in_wh):
            return NoMapper()

    buf = _with_geometry(ImageBuffer(np.zeros((50, 50), np.uint8),
                                     ImageType.GRAY, dpi=300.0))
    out = BadMapper(None).run(buf)
    assert "roi" not in out.meta and "erase" not in out.meta


@pytest.mark.parametrize("name", ["DPIfixer", "TrapezoidalCorrection"])
def test_the_parent_crop_rides_through_a_childs_warp_unchanged(name):
    proc, buf = COORD_CASES[name]()
    buf.meta["parent_crop_xywh"] = [10, 20, 300, 400]
    out = proc.run(buf)
    assert out.meta.get("replay_params") is not None
    assert out.meta["parent_crop_xywh"] == [10, 20, 300, 400]


# ── #216: a geometric record never crosses a warp ──

def test_a_record_is_dropped_by_an_in_place_warp():
    """SkewFinder rotates in place: an upstream `line_boxes` / `column_quad`
    describes the unrotated page and must not reach the next step."""
    proc, buf = _skew_case()
    buf.meta["line_boxes"] = [[10, 10, 200, 30]]
    buf.meta["column_quad"] = [[0, 0], [10, 0], [10, 10], [0, 10]]
    out = proc.run(buf)
    assert out.meta.get("replay_params") is not None, "SkewFinder did not warp"
    assert "line_boxes" not in out.meta
    assert "column_quad" not in out.meta


def test_a_record_survives_a_step_that_does_not_warp():
    """No warp, no change of frame: the record still describes the page."""
    from aglaia.processors.DPIfixer import DPIfixer, DPIfixerOption
    buf = ImageBuffer(np.full((400, 300), 220, np.uint8), ImageType.GRAY, dpi=300.0)
    buf.meta["line_boxes"] = [[10, 10, 200, 30]]
    out = DPIfixer(DPIfixerOption(min_dpi=100, max_dpi=600)).run(buf)
    assert out.meta.get("line_boxes") == [[10, 10, 200, 30]]


def test_a_record_the_step_writes_is_kept():
    """TrapezoidalCorrection writes its own column_quad and H."""
    proc, buf = _trap_case()
    out = proc.run(buf)
    assert out.meta.get("column_quad")
    assert out.meta.get("H") is not None


def test_line_source_meta_without_line_boxes_falls_back_to_connectivity():
    """No shipped step writes line_boxes: `meta` must not fail the page on an
    empty line set."""
    from aglaia.processors.TrapezoidalCorrection import (TrapezoidalCorrection,
                                                         TrapezoidalOption)
    _, buf = _trap_case()
    proc = TrapezoidalCorrection(TrapezoidalOption(min_line_count=4,
                                                   line_source="meta"))
    out = proc.run(buf)
    assert out.meta.get("line_source") == "connectivity"
    assert out.meta.get("replay_params") is not None
