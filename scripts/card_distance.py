#!/usr/bin/env python3
# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Camera distance and focal length from photographs of two bank cards (#391).

The card DPI dialog does the same with the live camera. See
`aglaia/workers/CardDistance.py` for the method.

    uv run python scripts/card_distance.py photo.jpg --height 53.98
    uv run python scripts/card_distance.py table.jpg raised.jpg --height 85.6

- One photograph with a card on the table and a raised one, or two photographs
  (the card on the table first) with the same camera position, zoom and focus.
- `--height` is the difference between the TOP faces of the two cards. A card
  standing on its long side gives 53.98 mm, on its short side 85.60 mm.
- Do not crop the photograph. Lens distortion is not modelled.
- Look at the wireframe before you use the result.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aglaia.workers.CardDistance import S, measure, side_hidden


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="+", type=Path)
    ap.add_argument("--height", type=float, default=S,
                    help="height of the raised card above the table card, in mm "
                         "(default: a card standing on its long side, %(default)s)")
    ap.add_argument("--dpi", type=float,
                    help="dpi set in Aglaïa, when it differs from the measured one")
    ap.add_argument("--overlay", type=Path, default=Path("card_distance.jpg"),
                    help="picture with the wireframe of the cards found, to check "
                         "before you use the result (default: %(default)s)")
    args = ap.parse_args(argv)
    if len(args.photos) > 2:
        ap.error("one or two photographs")
    if args.height <= 0:
        ap.error("--height must be positive")
    images = []
    for p in args.photos:
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            ap.error(f"cannot read {p}")
        images.append(im)
    try:
        r, table, raised = measure(images, args.height)
    except ValueError as e:
        print(f"Error: {e}.", file=sys.stderr)
        return 1

    # With two photographs, the wireframe goes on both, side by side.
    pictures = [im.copy() for im in images]
    for out, cards in ((pictures[0], ((table, (0, 160, 0)),)),
                       (pictures[-1], ((raised, (0, 0, 220)),))):
        width = max(2, out.shape[1] // 600)
        for card, colour in cards:
            cv2.polylines(out, [np.round(card.quad).astype(np.int32)], True, colour, 1)
            for (p, q), ok in zip(np.round(card.ends).astype(int), card.used):
                if ok:   # thick: the visible part, used in the fit
                    cv2.line(out, p.tolist(), q.tolist(), colour, 2 * width)
    if not cv2.imwrite(str(args.overlay), np.hstack(pictures)):
        print(f"Error: cannot write {args.overlay}.", file=sys.stderr)
        return 1

    print(f"Wireframe to check: {args.overlay}\n")
    print(f"Distance to the table   {r.distance_mm:7.0f} mm  ± {2 * r.distance_sd_mm:.0f} (95 %)")
    print(f"Focal length            {r.focal_px:7.0f} px")
    print(f"Scale at the table      {r.dpi:7.1f} dpi")
    print(f"Camera tilt             {r.camera_tilt_deg:7.1f}°")
    print(f"Raised card tilt        {r.raised_tilt_deg:7.1f}°")
    print(f"Side residual (RMS)     {r.rms_px:7.2f} px, {r.sides_used} sides of 8")
    print(f"Plain size ratio gives  {r.ratio_distance_mm:7.0f} mm")
    hidden = [n for n, c in (("table", table), ("raised", raised))
              if side_hidden(c)]
    if hidden:
        print(f"Warning: a side of the {' and the '.join(hidden)} card is mostly hidden. "
              "Check the overlay, or take the photograph again.")
    if r.rms_px > 3.0:
        print("Warning: the cards do not fit the model. Check --height, the overlay "
              "and the lens distortion.")
    dpi = args.dpi or r.dpi
    print(f"\nPage rectifier step, for a capture at {dpi:.0f} dpi:\n"
          f"  camera_distance_mm: {r.focal_px * 25.4 / dpi:.0f}\n"
          f"  focal_prior_sd: 0.05\n"
          f"The distance stays valid when the zoom changes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
