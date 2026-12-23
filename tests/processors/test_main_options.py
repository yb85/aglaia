"""The short list of options each step card shows (`MAIN_OPTIONS`, #376)."""
import itertools

import pytest

from aglaia.processors import registry

# The shipped processors; a plugin of the developer's own may be installed.
SHIPPED = [n for n, i in registry.all_processors().items()
           if i.processor_cls.__module__.startswith("aglaia.processors.")]


@pytest.mark.parametrize("name", SHIPPED)
def test_each_processor_names_at_most_eight_visible_options(name):
    specs = registry.option_specs()[name]
    declared = registry.get_processor(name).processor_cls.MAIN_OPTIONS
    main = registry.main_options(name)
    assert main and main == declared, "an option of MAIN_OPTIONS does not exist"
    assert all(main.values())
    choices = {k: (s.choices or [False, True]) for k, s in specs.items()
               if k in main and s.kind in ("enum", "bool")}
    for combo in itertools.product(*choices.values()):
        values = dict(zip(choices, combo))
        shown = [k for k in main if specs[k].visible(values, specs)]
        assert 1 <= len(shown) <= 8


def test_the_page_step_shows_what_to_do_with_an_empty_page():
    assert "blank_page" in registry.main_options("PageDetector")


def test_the_binarizer_shows_the_window_of_its_method_only():
    specs = registry.option_specs()["Binarizer"]
    shown = [k for k in registry.main_options("Binarizer")
             if specs[k].visible({"method": "sauvola"}, specs)]
    assert shown == ["method", "window_mm_sauvola", "k_sauvola", "morpho_close"]


def test_a_processor_without_a_list_shows_its_first_plain_options(monkeypatch):
    info = registry.get_processor("PageDetector")
    monkeypatch.setattr(info.processor_cls, "MAIN_OPTIONS", {})
    main = registry.main_options("PageDetector")
    assert len(main) == 4 and not any(info.options[k].advanced for k in main)
