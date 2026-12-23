"""Replay reads the source back from the project: its colours must be the
chain's (RGB), not OpenCV's (BGR). A red cover came out blue."""
import json

import cv2
import numpy as np

from aglaia.processors.Binarizer import Binarizer
from aglaia.processors.replay_transform import ReplayContext
from aglaia.storage.db import open_db
from aglaia.storage.persister import encode_image
from aglaia.storage.repo import (
    BranchRepo,
    ImageRepo,
    NodeRepo,
    PipelineRepo,
    ScanRepo,
)
from aglaia.workers.Replay import replay_branch

RED = (200, 30, 40)


def test_a_red_page_stays_red(tmp_path):
    db = open_db(str(tmp_path / "p.agl"))
    pv = PipelineRepo(db).upsert("name: t\npipeline: []\n", "t", 0)
    scan = ScanRepo(db).create("import", pv)
    blob, fmt, w, h = encode_image(np.full((120, 90, 3), RED, np.uint8), "COLOR")
    img = ImageRepo(db).insert(blob, fmt, "COLOR", w, h, 300.0)
    parent = None
    for step, proc in ((0, None), (1, "SkewFinder")):
        parent = NodeRepo(db).insert(
            scan_id=scan, parent_id=parent, pipeline_version_id=pv, step_idx=step,
            step_name=None, processor_name=proc, branch_label=None, depth=step,
            filestem=f"n{step}", image_id=img)
    db.execute("UPDATE nodes SET meta_json = ? WHERE id = ?", (json.dumps({
        "replay_kind": "rotate",
        "replay_params": {"angle_deg": 1.0, "center_xy": [45, 60], "wh": [90, 120]}}), parent))
    BranchRepo(db).upsert(scan, "", parent)
    out, _meta = replay_branch(db, scan, "")
    assert np.abs(out[60, 45].astype(int) - RED).max() < 6


def test_binarizing_in_replay_weighs_the_colours_as_rgb(monkeypatch):
    """Grey levels, hence BW pages, are those of the forward pass."""
    seen = []
    real = cv2.cvtColor
    monkeypatch.setattr(cv2, "cvtColor", lambda *a, **k: seen.append(real(*a, **k)) or seen[-1])
    page = np.full((120, 90, 3), RED, np.uint8)
    page[40:60, 20:70] = 0
    Binarizer.apply_replay(page, np.full((120, 90), 255, np.uint8),
                           {"method": "wolf++", "window": 31, "k": 0.25},
                           ReplayContext(dpi=300.0))
    assert np.array_equal(seen[0], real(page, cv2.COLOR_RGB2GRAY))
