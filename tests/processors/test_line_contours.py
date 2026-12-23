# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/
"""`geometry.line_contours` is page_dewarp's `get_contours`, minus its loop."""

import cv2
import numpy as np
from page_dewarp.contours import get_contours

from aglaia.processors.geometry import line_contours


def test_same_contours_as_the_library():
    mask = np.zeros((400, 600), np.uint8)
    for k in range(8):
        y = 30 + 45 * k
        cv2.ellipse(mask, (150 + 10 * k, y), (110, 3), 0.3 * k - 1, 0, 360, 255, -1)
        cv2.rectangle(mask, (330, y), (330 + 25 * k, y + 9), 255, -1)
    ref, got = get_contours("t", mask, mask), line_contours(mask)
    assert len(ref) == len(got) > 8
    for a, b in zip(ref, got):
        assert a.rect == b.rect and a.angle == b.angle
        assert a.local_xrng == b.local_xrng
        assert np.array_equal(a.point0, b.point0) and np.array_equal(a.point1, b.point1)
        assert np.array_equal(a.mask, b.mask) and np.array_equal(a.contour, b.contour)
