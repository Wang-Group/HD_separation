# Matching the paper to the archived data

Use the paper's Source Data workbook for the values plotted in each numbered
panel. Use the [Figshare dataset](https://doi.org/10.6084/m9.figshare.32298327)
for the measurements. Paths below are relative to each ZIP's top-level folder.
Choose the inputs by sample and experiment, not by the name of a draft figure.

| To reproduce | Start here | Important distinction |
| --- | --- | --- |
| Fig. 1C: screening heat maps | `Figure1.zip` → `overpotential_map.csv` and `separation_map.csv` | `overpotential_crossings.csv` records the underlying crossings. Do not substitute pooled replicate means. |
| Screening H/D coefficients | `Analysis_results.zip` → `screening_561.csv` and `screening_trace.csv` | [Recalculate from Figure1.zip](#screening-record-check). The injection audit subset is not the full screening cohort. |
| Figs. 3C–F and 4C: feature attribution and projections | [ML inputs and outputs](ml_revision/REPORTING_MAP.md) | The attribution model uses 560 screening samples with composition data. The projections display measured coefficients. |
| Fig. 4A,B: BO batches | `Figure4.zip` → `curated/figure4_bo_complete_112.csv`; [repository copy](0-Figures/Figure4/curated/figure4_bo_complete_112.csv) | Keep all 112 rows for the batches. Repeated reference observations are not independent training samples. |
| Supplementary Figs. 11–13: repeatability | [LSV extraction](0-Figures/Figure1/revision_figure/README.md), [H/D measurements](others_revision/HD_repeat_analysis/README.md) and [joint overview](others_revision/reproducibility_overview/README.md) | For H/D source checks, extract `revision_data_20261108.zip` → `02_Mass_spectrometry/HD_measurements/`. |
| Platform CAD | `Figure2.zip` → `electrochemical_platform_drawing.zip` | The SolidWorks and STEP files are on Figshare. The [platform control code](EC_tool_sys/manager/README.md) is in this repository. |
| Tafel slopes, Supplementary Figs. 65, 73 and 74 | [Raw-data instructions and results](tafel/README.md); use `1-SI_data.zip` | Use the 12 TXT scans, not precomputed slopes from earlier deposits. S73 requires selecting points after conversion to geometric current density. |
| Seven-stage enrichment, Fig. 6E and Supplementary Figs. 88–92 | `revision_data_20261108.zip` → `03_NMR/sample_mapping.csv`; [NMR analysis](others_revision/README.md) and [calibrated products](others_revision/nmr/results/tables/stage_product_concentrations.csv) | The 35 roles map to 32 processing directories and 29 distinct FIDs. Use the seven calibrated products, not earlier single-point plots. Stages 6 and 7 give 77.53 and 99.76 atom% D. |
| Electrode composition, Supplementary Fig. 15 | `revision_data_20261108.zip` → `04_ICP/ICP_data.xlsx`: join **Samples** to **ICP_records** by ICP record ID, not by row number. See [composition inputs](ml_revision/inputs/icp/) and [assignment logic](ml_revision/workflow/data.py). | Use **molar** fractions for descriptor weighting, not mass fractions. For La–Zn the Zn entry is the standard deviation used as a proxy after a negative mean reading, not a measured positive Zn concentration. The generic archived status does not identify this exception. |
| Geometric and ECSA-normalized activity, Supplementary Figs. 63–65 | `1-SI_data.zip` → `Section 6/LSV/H2O_D2O/` and `Section 6/CV/` | Geometric area: 2 cm² for Ni foam, 1 cm² for Co, CoMo and CoV. For S63B divide the **whole-electrode current** by the ECSA, not the geometric current density by the ECSA. |
| Nyquist plots, Supplementary Fig. 66 | `1-SI_data.zip` → `Section 6/EIS/<electrode>/KOH_D/eis-1.05.txt` | The instrument potential of −1.05 V corresponds to approximately −0.12 V vs RHE. |
| CoV controls, Supplementary Figs. 67–69 | `revision_data_20261108.zip` → `08_CoV/LSV/` and `08_CoV/it/` | For the LSVs, experiments 1, 2 and 3 correspond to files 2, 3 and 1. Interpolate across −10 mA cm⁻². Use the common 0–1800 s interval for the three time series; the second and third records extend to 2100 s. |
| Isotope current ratios, Supplementary Fig. 72B | Source Data, sheet `Supplementary Fig. 72B` | Row labels are target HER current densities. Ratios use paired HER and DER currents at matched potentials. Nearest-point resampling of separate scans does not reproduce every selected pair exactly. |

## Software and figures

Use the commit recorded in the source archive's `START_HERE.txt` and
`SOURCE_MANIFEST.csv` to identify the corresponding repository files.
The [v3 source snapshot](https://github.com/Wang-Group/HD_separation/tree/c5622375c2c8b337f40da885f08e4c93b234c820)
predates the [Tafel reproduction scripts](tafel/). The same raw LSVs from
[v3](https://doi.org/10.6084/m9.figshare.32298327.v3) can be used with those scripts.

Use [the manuscript figure directory](0-Figures/manuscript/) for Figures 1,
3 and 4. Older deposits may also include alternative panels
and earlier layouts. For example, the literature comparison is in Supplementary
Table 12, not a fourth panel of the final Figure 4.

## Screening record check

Use the Figure1.zip archive containing file204.csv, file259.csv and file397.csv.
With Python, NumPy and SciPy, run from the repository root:

```bash
python others_revision/screening_ms/recalculate_561.py Figure1.zip --targets ml_revision/inputs/reference/original_targets.csv --out recalculated_561.csv
```

This reads raw traces and the recorded calibration windows, without executing
the original notebooks. The output identifies the scan, calibration,
and injection numbers. The 28-row screening_injections.csv is only a subset.
The original_targets filename is kept for compatibility: the 561 initial
measurements are recalculated. The 112 BO observations include the revised Co-Ni12 reference. For its spectrum and replay script, see Figure4.zip, curated/.

The 21 January records use the evening standard for Co-Pd and Cu-Pd and the
20 January standard for the other 22 samples. In
`Analysis_results/screening_trace.csv`, `source_match` describes how the scan
was linked to the sample. The `used_position` column gives the injection
numbers, starting at 1. For example, `2+3` denotes the mean of the separation
coefficients from injections 2 and 3.
The 560 screening samples with usable ICP records enter the main analysis.
