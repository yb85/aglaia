"""#232: QColor cannot parse a CSS ``rgba(...)`` palette token — it yields an
invalid colour, painted black (invisible on the dark theme). Paint code must
go through ``colors.qcolor()`` for those tokens."""

import importlib.util
import re
from pathlib import Path

# Loaded by path: `aglaia.gui` imports MainWindow (PySide6), absent on the
# macOS CI job; colors.py itself needs only `os`.
GUI = Path(__file__).resolve().parents[1] / "aglaia" / "gui"
_spec = importlib.util.spec_from_file_location("_colors", GUI / "colors.py")
colors = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(colors)


def test_no_rgba_token_is_fed_to_qcolor():
    tokens = sorted({k for pal in (colors._DARK, colors._LIGHT)
                     for k, v in pal.items() if str(v).strip().startswith("rgba(")})
    assert tokens, "palette has rgba tokens to guard"
    pat = re.compile(r"\bQColor\(\s*(" + "|".join(tokens) + r")\s*\)")
    bad = [f"{p.relative_to(GUI)}:{n}"
           for p in GUI.rglob("*.py")
           for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
           if pat.search(line)]
    assert not bad, f"use colors.qcolor() for rgba tokens: {bad}"
