"""#238: text lines measured on the page image inside a Mistral block."""

import numpy as np

from aglaia.workers.ocr_line_geometry import distribute, find_bands, lines_in_block


def _page(lines, w=600, line_h=20, gap=12, top=30, ink=0, paper=255):
    """A synthetic page: one solid ink bar per line, `lines` = [(x0, x1)]."""
    h = top * 2 + len(lines) * (line_h + gap)
    g = np.full((h, w), paper, np.uint8)
    y = top
    for x0, x1 in lines:
        g[y:y + line_h, x0:x1] = ink
        y += line_h + gap
    return g


def test_bands_count_and_positions():
    g = _page([(50, 550)] * 5)
    bands = find_bands(g < 128)
    assert len(bands) == 5
    assert bands[0] == (30, 50)
    assert all(b - a == 20 for a, b in bands)


def test_an_accent_row_joins_its_line_and_touching_lines_split():
    g = _page([(50, 550)] * 3)
    g[26:28, 100:110] = 0                    # an accent above line 1
    g[50:62, 300:302] = 0                    # a descender bridging lines 1–2
    bands = find_bands(g < 128)
    assert len(bands) == 3


def test_line_widths_follow_the_ink():
    """Indented first line, full lines, a short last line."""
    g = _page([(90, 550), (50, 550), (50, 550), (50, 230)])
    text = " ".join(f"w{i:02d}" for i in range(40))
    out = lines_in_block(text, (40, 20, 560, g.shape[0] - 20), g)
    assert out is not None and len(out) == 4
    (_, b0), (_, b1), _, (t3, b3) = out
    assert abs(b0[0] - 90) <= 1 and abs(b1[0] - 50) <= 1
    assert abs(b3[2] - 230) <= 1                  # the short last line is short
    assert len(t3.split()) < len(out[1][0].split())
    assert " ".join(t for t, _ in out).split() == text.split()   # nothing lost


def test_frame_scale_maps_back():
    g = _page([(50, 550)] * 2)
    out = lines_in_block("a b c d", (20, 10, 290, g.shape[0] / 2 - 5), g,
                         scale=(2.0, 2.0))
    assert out and abs(out[0][1][0] - 25) <= 1    # 50 px / 2


def test_no_ink_or_more_lines_than_words_falls_back():
    g = np.full((200, 300), 255, np.uint8)
    assert lines_in_block("a b", (0, 0, 300, 200), g) is None
    g2 = _page([(10, 290)] * 6, w=300)
    assert lines_in_block("one two", (0, 0, 300, g2.shape[0]), g2) is None


def test_distribute_by_width_share():
    words = ["aaaa"] * 30
    assert [len(s.split()) for s in distribute(words, [100, 100, 50])] == [12, 12, 6]
