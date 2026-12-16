# Electrochemical Data and Extraction

Use [the LSV manifest and measurements](data_extraction/all_data/LSV_repeat/README.md)
for the publication analysis. The extraction notebook and raw-archive audits
are optional provenance checks, not prerequisites for fitting the models.

- Run `data_extraction.ipynb` from its directory in a scratch copy. Set
  `HD_EXTRACTION_ROOT` to the original input directory containing the batch folders.
- Set `HD_RAW_ROOT` to the original `raw_data` directory to repeat the two
  `audit_*.py` checks. In the audit CSVs, current files are relative to the
  repository root; mapping and raw files are relative to that archive.
  The complete working archive is not part of the software distribution.

**For the reported machine-learning results, use [ml_revision](../ml_revision/README.md).**
That package contains the correlation-aware 30-descriptor workflow, three-repeat
nested validation, saved folds and seeds, predictions, SHAP and no-fit checks.

This directory contains acquisition data and extraction provenance:

| Content | Location |
| --- | --- |
| Raw LSV, EIS, CV and potential traces | [data_extraction/all_data](data_extraction/all_data/) |
| Initial and repeated LSV files, areas and hashes | [LSV_repeat](data_extraction/all_data/LSV_repeat/README.md) |
| H/D measurement labels | `data_extraction/separation_coefficient.xlsx` |
| Elemental-property source workbook | `EH_extra.xlsx` |
| Acquisition extraction and raw-data audit scripts | [data_extraction](data_extraction/README.md) |

The [LSV analysis](../0-Figures/Figure1/revision_figure/README.md) provides
crossing values, separately identified estimates/limits and per-catalyst
statistics. The [repeatability package](../others_revision/README.md) provides
experimental means and SDs.

Publication ML reads its packaged inputs under `ml_revision/inputs/`, including
acquisition-matched electrochemical covariates and their raw-source checks.
Use that package's commands rather than the acquisition notebook to reproduce
the reported validation results.

The [manuscript figure directory](../0-Figures/manuscript/README.md) contains
the final PNG/PDF exports for Figures 1, 3 and 4.
