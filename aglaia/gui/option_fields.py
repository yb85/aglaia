# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The fields that edit a processor's options, for the pipeline editor and the
step cards of the project window."""

from __future__ import annotations

from typing import Any, Callable

from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QLineEdit, QSizePolicy,
    QSpinBox, QWidget,
)

from aglaia.gui.step_names import tr_block_text
from aglaia.gui.widgets import Switch
from aglaia.processors import registry


def _decimals(number: float) -> int:
    """Decimals a spin box needs to show `number` without rounding."""
    return len(f"{number:.6f}".rstrip("0").split(".")[1])


def option_editor(spec, value: Any, on_change: Callable[[Any], None]) -> QWidget:
    """The field for one `ParamSpec`. `on_change(value)` runs at each edit."""
    if value is None:
        value = spec.default
    if spec.kind == "bool":
        w = Switch()
        w.setChecked(bool(value))
        w.toggled.connect(lambda v: on_change(bool(v)))
        return w
    template = isinstance(value, str) and value.startswith("t:")
    if spec.kind == "enum" and not template:
        w = QComboBox()
        w.addItems([str(c) for c in (spec.choices or [])])
        w.setCurrentText(str(value))
        w.currentTextChanged.connect(on_change)
    elif spec.kind == "bounded_int" and not template:
        w = QSpinBox()
        w.setRange(int(spec.minimum or 0),
                   int(999999 if spec.maximum is None else spec.maximum))
        w.setValue(int(value))
        w.valueChanged.connect(lambda v: on_change(int(v)))
    elif spec.kind == "bounded_float" and not template:
        w = QDoubleSpinBox()
        step = 0.1 if spec.step is None else float(spec.step)
        w.setDecimals(max(_decimals(step), _decimals(float(value))))
        w.setRange(float(spec.minimum or 0.0),
                   float(1e9 if spec.maximum is None else spec.maximum))
        w.setSingleStep(step)
        w.setValue(float(value))
        w.valueChanged.connect(lambda v: on_change(float(v)))
    else:   # "string", and a "t:" template in any field
        w = QLineEdit(str(value))
        w.textChanged.connect(on_change)
    w.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    w.setMinimumHeight(28)
    return w


def main_fields(step: dict) -> list[tuple[str, str, Any]]:
    """`(option, plain name, ParamSpec)` of a step's main options, whether its
    present values show them or not."""
    proc = str(step.get("processor") or "")
    specs = registry.option_specs().get(proc, {})
    return [(k, tr_block_text(label) or k, specs[k])
            for k, label in registry.main_options(proc).items()]


def value_text(value: Any) -> str:
    if isinstance(value, bool):
        return tr_block_text("on") if value else tr_block_text("off")
    return f"{value:g}" if isinstance(value, float) else str(value)


def main_values(step: dict) -> list[tuple[str, str]]:
    """`(plain name, value)` of the main options a step shows."""
    options = step.get("options") or {}
    specs = registry.option_specs().get(str(step.get("processor") or ""), {})
    out = []
    for key, label, spec in main_fields(step):
        if spec.visible(options, specs):
            value = options.get(key)
            out.append((label, value_text(spec.default if value is None else value)))
    return out
