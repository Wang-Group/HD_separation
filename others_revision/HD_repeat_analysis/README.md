# H/D Separation Coefficient Repeatability

The repeatability analysis uses recalculated coefficients for 552 screening
entries and six single-metal entries. Fe-Ca, Fe-Sc and Fe-Sr use separate
reprocessed measurements. The H/D models use the screening coefficients.

## Results

The adopted table contains 800 coefficients. Including the six recalculated
pure-metal values gives 806 coefficients for 672 catalysts. Of these, 103
catalysts have repeated measurements and contribute 237 coefficients; the other
569 catalysts have one value and no estimable sample SD.

| Measurements per catalyst | Catalysts | Coefficients | Enters SD distribution |
|---|---:|---:|---|
| 1 | 569 | 569 | No |
| 2 | 98 | 196 | Yes |
| 8 | 4 | 32 | Yes |
| 9 | 1 | 9 | Yes |

Across the 103 catalysts with repeat measurements:

- Median sample SD: **0.60**; interquartile range **0.33-0.96**.
- Mean sample SD: **0.68**.
- Median relative SD (100 x SD / mean): **7.40%**.
- 80/103 catalysts (**77.67%**) have SD at most 1.
- 98/103 catalysts (**95.15%**) have SD at most **1.5**.
- 74/103 catalysts (**71.84%**) have relative SD at most 10%.
- Maximum SD: **2.28**, for Co-Fe21 (8.36778 and 11.58839).

These are dimensionless separation-coefficient SDs, not mV. The relative SD
provides a scale-normalized description. Numerical SDs cannot be compared
directly with the LSV SDs in mV.

All catalysts are treated identically. Measurements with matching documented
precursor recipes are pooled once, without a separate plotting category.
The complete per-catalyst means, SDs and counts are in `tables/sample_statistics.csv`.

![H/D repeatability distributions](figures/HD_repeatability_distribution.png)

The figure shows the absolute SD histogram and empirical cumulative distribution,
matching the LSV presentation. The observed 95% coverage cutoff is the 98th
smallest SD, 1.48795773. The readable reporting threshold of 1.5 includes exactly
the same 98 catalysts (95.15%); percentages are evaluated at the plotted threshold.
It is not an absolute pairwise difference or a confidence interval. Relative-SD
statistics remain available in the tables but are not used for the second panel.

## Data and provenance

- Use `current_S_HD` in `data/adopted_coefficients.csv` for the adopted values.
  The 552 screening records are checked against the recalculated screening
  targets. The other reference values are checked against the current BO
  and Co-Fe tables.
- Co-Ni12 is the mean of injections 2 and 3 in group 14 of
  `Figure4/curated/file229.csv`. The identifier initial:Co-Ni12 denotes
  the reference run, not a separate catalyst in model training.
- The other 104 additions or revisions have linked injection data: 87 adopted
  measurements from supplementary batches 29-36 and 17 historical reprocessings.
  The 26 exclusions are listed in `tables/excluded_measurements.csv`.
- `source_manifest.json` records snapshot hashes. The supplementary and historical
  injection checks use the archived inputs, not a replay of all screening runs.

## Calculation and Replicate Definition

Each of the 104 injection-linked measurements is the mean of two technical
injections. For Cu-V the first injection failed, so the mean uses the two
subsequent usable injections.

For each injection the existing calibrated calculation is
`S_HD = (2*q_H2 + q_HD) / q_HD / 9`, with calibrated quantities obtained from
background-corrected plateau signals. The audit used calibration file492 for
the supplementary S series and file272 for the 17 reprocessed measurements.
Catalyst means and sample SDs (denominator n-1) count each measurement once.
For Fe-Ca, Fe-Sc, Fe-Sr, Fe-Ni22, Co-Ni0 and Co-Ni17, the two adopted
measurements replace the initial coefficient in this analysis. Co-Mo10
uses 11.87838. The duplicate Co-Fe31 spreadsheet entry counts once.
The 14 original and reprocessed pairs represent independent samples.

## Interpretation

The distribution covers 103 catalysts with repeated measurements across
different runs and calibration batches. For 98 of these catalysts the SD
is based on just two measurements. The 104 injection-linked measurements
describe within-measurement variation: their median technical-injection SD
is 0.21 and the median relative SD is 2.26%. The two summaries concern
different sets of observations and different sources of variation.


### Grouping Note

The aliases in `../reproducibility_overview/recipe_evidence.json` pool matching
Co-Fe, Co-Mo, Co-Ni, Co-V and Fe-Ni recipes. Source labels remain in the
measurement-source table, and measurement IDs are unique. There are 672
catalysts after pooling, matching the LSV plotting identities. Pooling does
not change the individual coefficients or the adoption/exclusion policy.

## Contents and Reproduction

- `data/`: frozen adopted coefficients, source/measurement
  manifests, injection results and the independence confirmation.
- `tables/sample_statistics.csv`: n, mean, SD, relative SD and values per catalyst.
- `tables/SD_distribution_thresholds.csv`: exact plotted thresholds and percentages.
- `tables/measurement_sources.csv`: every adopted coefficient and its source.
- `tables/reference_groups.csv`, `largest_SD_groups.csv`: focused review tables.
- `tables/technical_injections.csv`: separate within-measurement statistics.
- `tables/excluded_measurements.csv`: the 26 excluded records, not used in SDs.
- `figures/HD_repeatability_distribution.{png,pdf,svg}`: Arial SD histogram and cumulative distribution.

From this folder, using Python with NumPy, Matplotlib and Arial installed:

```bash
python analyze.py
python plot_distribution.py
```

These commands use the frozen tables in this repository. To check the original CSV
and JSON hashes, extract Figshare's `revision_data_20261108.zip` and point
`--source-root` to the directory containing `raw/`. For example:

```bash
python analyze.py --verify-sources --source-root revision_data_20261108/02_Mass_spectrometry/HD_measurements
```

Run these commands separately from the NMR and mass spectrometry analyses.
