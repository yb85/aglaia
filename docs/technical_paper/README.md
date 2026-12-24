# Technical paper on the page rectifier

A self-contained description of `PageRectifier` and `lm_solver`.

| File | Content |
|---|---|
| `page_rectifier.typ` / `.pdf` | the paper |
| `symbols.typ` / `.pdf` | the symbol sheet |
| `refs.bib` | references |
| `common.typ` | shared layout |
| `fig/record.py` | runs the real step on the synthetic scenes of `scripts/geometry_harness.py`, checks the solver against a dense solve and finite differences, writes `fig/data/` (not versioned) |
| `fig/figures.py` | figures of the synthetic pages |
| `fig/photo.py` | figures of the photograph in `test_data/test_athanase` (needs `aglaia setup`) |

Rebuild, from the repository root:

```bash
cd docs/technical_paper
for s in curl_default centred_layout; do uv run python fig/record.py $s; done
uv run python fig/record.py --table curl_default   # one line of the results table, per scene
uv run python fig/figures.py
uv run python fig/photo.py
typst compile page_rectifier.typ && typst compile symbols.typ
```

The numbers in the text come from these runs (main after version 1.0.2, with the output size fix #387) and, for real
pages, from `docs/processors.md` and `docs/lessons.md`. If the step changes,
run the scripts again and correct the text.
