# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Synthetic book pages for the DPI-estimate tests (#217–#219).

Body text in 11 pt STIX General (a Times-like face shipped inside matplotlib,
so it exists on every CI runner; x-height 0.45 em, close to the 0.47 em the
estimator assumes), on an A5 page with ordinary margins.
"""

from __future__ import annotations

import os
import random

import numpy as np

WORDS = ("lorem ipsum dolor sit amet consectetur adipiscing elit sed do "
         "eiusmod tempor incididunt ut labore et dolore magna aliqua enim ad "
         "minim veniam quis nostrud exercitation ullamco laboris nisi aliquip "
         "ex ea commodo consequat duis aute irure in reprehenderit voluptate "
         "velit esse cillum fugiat nulla pariatur excepteur sint occaecat "
         "cupidatat non proident sunt culpa qui officia deserunt mollit anim "
         "id est laborum").split()

PAGE_IN = (5.83, 8.27)  # A5


def font_path() -> str:
    import matplotlib
    return os.path.join(matplotlib.get_data_path(), "fonts", "ttf",
                        "STIXGeneral.ttf")


def text_page(dpi: float, *, seed: int = 0, size_pt: float = 11.0,
              page_in: tuple[float, float] = PAGE_IN) -> np.ndarray:
    """An RGB page of body text at `dpi`, margins ~12 % per side."""
    from PIL import Image, ImageDraw, ImageFont
    W, H = int(page_in[0] * dpi), int(page_in[1] * dpi)
    im = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(font_path(), size=max(1, round(size_pt / 72 * dpi)))
    rnd = random.Random(seed)
    mx, my = int(0.12 * W), int(0.1 * H)
    lead = size_pt * 1.25 / 72 * dpi
    y = float(my)
    while y + lead < H - my:
        line, x = [], mx
        while True:
            w = rnd.choice(WORDS)
            if d.textlength(" ".join(line + [w]), font=font) > W - 2 * mx:
                break
            line.append(w)
        d.text((mx, y), " ".join(line), font=font, fill=0)
        y += lead
    return np.asarray(im.convert("RGB"))


def blank_page(dpi: float, page_in: tuple[float, float] = PAGE_IN) -> np.ndarray:
    return np.full((int(page_in[1] * dpi), int(page_in[0] * dpi), 3), 255, np.uint8)
