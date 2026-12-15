# Figure 3 Panel Sources

**Assembled figure:** [SVG](../manuscript/Figure3.svg),
[PNG](../manuscript/Figure3.png), [PDF](../manuscript/Figure3.pdf).

The H/D prediction/SHAP panel and global descriptor maps come from
[ml_revision](../../ml_revision/README.md), using three-repeat random-stratified
validation without BO and training-only correlation-aware selection.
The complete [panel source map](../manuscript/README.md) identifies those assets.

## EIS and DRT

This directory retains the EIS/DRT analysis and panel dependencies:

| Purpose | Script or data |
| --- | --- |
| Raw frequency-domain descriptors | `eis_hd_separation_validation.py` |
| pyDRTtools fits and integrated DRT descriptors | `eis_drt_hd_separation_validation.py` |
| GCV and post-fit checks | `eis_drt_gcv_sensitivity_analysis.py`, `eis_drt_postfit_content_analysis.py` |
| Foreground EIS curves and DRT map | `figure3_eis_drt_ab_panels.py` |
| Good-fit EIS background layer | `figure3_eis_goodfit_background_alt.py` |
| DRT heatmap | `figure3_drt_fitting_heatmap.py` |
| Explicit EIS cohort identities | `data/eis_initial_samples.csv` |
| Numerical results and fitted spectra | `data/eis_hd_validation/`, `data/eis_pydrttools_validation/` |

The EIS/DRT cohort contains 561 initial-screening acquisitions. Its sample list
matches both saved EIS and DRT tables exactly. This is a characterization cohort,
not the 560-sample material-descriptor ML cohort. No BO spectra enter this analysis.
Raw EIS and H/D labels are in
[data_extraction](../../hd_separation_ml/data_extraction/README.md).

The EIS/DRT source composition is
[`figure3AB_eis_drt_top_row_goodfit_background_initial_20260505_211231.svg`](outputs/eis_pydrttools_validation/figure3AB_eis_drt_top_row_goodfit_background_initial_20260505_211231.svg).
It is a panel source, not the complete manuscript Figure 3.
The fitted background and foreground membership tables are retained under
`data/eis_pydrttools_validation/`.

## Checks and Regeneration

From this directory, check the saved cohort and raw-file availability without fitting:

```powershell
python -m unittest test_eis_sources.py
```

For a label-only revision, run these steps in order. The first uses NumPy,
pandas, openpyxl, SciPy, Matplotlib and scikit-learn. The second uses the
DRT plotting environment (pyDRTtools 0.2, CVXOPT, pandas, openpyxl, NumPy,
Matplotlib and Arial). Both default to the project separation-coefficient
workbook. Alternatively, pass the same `--labels targets.csv` to each step
with columns `sample` (without the .json suffix) and `separation_coefficient`.

```powershell
python refresh_hd.py
python refresh_hd.py --panels
python -m unittest test_eis_sources.py
```

The first step reuses the target-independent spectra and distributions. It
updates the EIS correlations, DRT statistics, post-fit checks and two archived
sensitivity analyses. The latter retain 561 screening and 145 follow-up/BO
spectra; only screening labels are updated. The standalone GCV refit writes to
`eis_pydrttools_pwl_gcv_initial_refit` so it cannot truncate the larger archive.
`drt_screening_associations.csv` reports two-sided Spearman tests for the
screening data. The 0.8-20 ms area is summed inclusively before applying the
0.01-ohm display floor.

The second step refits the candidate spectra, reruns the diversity selection,
and rebuilds all six PNG/SVG panel sources. It refreshes the existing
`20260505_211231` source identifier in place. Running the background script
directly still writes a new timestamped preview. Final layout edits are made
in the assembled manuscript SVG.

### Panel data

File names retain the original plotting order: the Nyquist plot labeled B in
the scripts is manuscript **3A**; the DRT map labeled A is **3B**.

- `figure3AB_top_bottom_samples.csv` lists the ten representative spectra.
  The corrected low-H/D group includes Sc-Y in place of Mo-In.
  `figure3B_diverse_selection_pool.csv` records the candidates and selection
  order; `figure3B_diverse_pydrttools_eis_fits.csv` contains their ten fits.
  Frequencies up to 1 kHz give 390 measured/fitted point pairs.
- The good-fit background uses the saved 144-spectrum library. Excluding
  foreground overlap and applying the axis limits leaves 141 spectra.
- `figure3B_top_bottom_pydrttools_eis_fits.csv` is a separate low-error
  comparison, not the manuscript foreground. It contains the ten smallest
  imaginary-component relative errors in each set of 20 H/D extremes, as
  recorded in `figure3B_low_error_selection_pool.csv`.
