# Manuscript: build notes

- `main.tex` — the article (XeLaTeX/LuaLaTeX, because of `fontspec`); `references.bib` — every entry
  checked against Crossref/DataCite or the issuing body on 2026-12-01; `main.pdf` — compiled version.
- `figures/` — Fig1–Fig7 and FigS1–FigS4, each as `.svg` (editable: text is real text, font
  Arial/Liberation Sans), `.pdf` (used by LaTeX) and `.png` (preview). Size: 180 mm wide (double column).
- `numbers.json` — every statistic quoted in the text, written by the figure scripts.
- Red `[...]` in the PDF are placeholders to fill in: authors, data/annotation description,
  availability statements, acknowledgements.

## Rebuild

From the repo root, with the `cnn_test` environment:

```bash
# 1. collect inputs (needs MLflow running; --gpu also recomputes the Fig. 3 probability map)
python reports/manuscript_figures/build_data.py --gpu
python reports/manuscript_figures/per_fibre.py --workers 40     # needs cache/fullsize_kfold_retune
# 2. figures (read only reports/manuscript_figures/data/ and the images)
for f in fig1_fig2 fig3 fig4 fig5 fig6 fig7 supp; do python reports/manuscript_figures/$f.py; done
# 3. PDF
cd Documents/manuscript && latexmk -xelatex main.tex      # or: tectonic main.tex
```

`fig6.py` needs the cached predictions in `reports/presentation_figures/examples/cache/`; if they are
missing it re-predicts the few images it needs on the GPU.

If you edit an SVG by hand, re-running the script overwrites it — save edited copies under a new name.
