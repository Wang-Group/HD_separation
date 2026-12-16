# H/D Separation Coefficient Repeatability

The 552 adopted initial screening entries and six single-metal entries use
the recalculated coefficients. Fe-Ca, Fe-Sc and Fe-Sr retain their separate
reprocessed measurements in this analysis. Repeat records are not added to
the model inputs. No excluded measurement has been reinstated.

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
  and Co-Fe tables, not a previous submission.
- Co-Ni12 is the mean of injections 2 and 3 in group 14 of
  `Figure4/curated/file229.csv`. The identifier initial:Co-Ni12 denotes
  the reference run, not a separate catalyst in model training.
- The other 104 additions or revisions have linked injection data: 87 adopted
  measurements from supplementary batches 29-36 and 17 historical reprocessings.
  The 26 excluded supplementary measurements remain excluded.
- `source_manifest.json` records snapshot hashes. The supplementary and historical
  injection checks use the archived inputs, not a replay of all screening runs.

## Calculation and Replicate Definition

For the 104 injection-linked measurements, use the mean of the two retained
injections. Cu-V uses its two actually
recorded usable injections after the failed first injection. Those injections
are technical readings of one measurement, not two independent catalyst repeats.

For each injection the existing calibrated calculation is
`S_HD = (2*q_H2 + q_HD) / q_HD / 9`, with calibrated quantities obtained from
background-corrected plateau signals. The audit used calibration file492 for
the supplementary S series and file272 for the 17 reprocessed measurements.
No new calibration or raw-signal processing is introduced here.

Catalyst means and SDs use the adopted coefficients with denominator n-1 for SD.
An old value that was replaced is not added again as a further replicate.
In particular, Fe-Ca, Fe-Sc, Fe-Sr, Fe-Ni22, Co-Ni0 and Co-Ni17 retain the two
adopted values, without their superseded initial coefficient. Co-Mo10 retains
the adopted 11.87838 measurement; the rejected alternatives are not restored.
The duplicated Co-Fe31 spreadsheet entry is not counted twice.

The 14 original-plus-reprocessed pairs have the author's explicit confirmation
that they represent independent samples. This confirmation does not turn their
two technical injections into independent experimental repeats.

For the 104 raw-linked adopted measurements, the median technical-injection SD
is 0.21 and median technical-injection relative SD is 2.26%. These describe a
different level of variation, and a different cohort, from the 103 catalysts
with repeated measurements. Do not substitute them for the experimental error bars or
subtract them to claim a variance decomposition.

## Interpretation and SI Draft Text

The SD distribution is descriptive for the adopted measurements. It includes
different runs and calibration batches, not a uniform identical-condition
precision study. With 98 catalysts having only two measurements, individual SDs
are uncertain. The original adoption/exclusion policy remains in force; this
review does not establish that all acquired measurements were included or
reassess the experimental reasons for the 26 exclusions.

Text for SI integration; these findings also support response H/D repeatability:

> H/D separation-coefficient variability was assessed across 103 catalysts
> with at least two adopted measurements. Ninety-eight catalysts had two
> measurements, four catalysts had eight and one catalyst had
> nine. Each coefficient was treated as a measurement-level result; technical
> MS injections used to calculate that coefficient were not counted as
> independent repeats. The median sample SD was 0.60 (interquartile
> range 0.33-0.96); 77.67% of catalysts had an SD of at most 1.00, and 95.15%
> had an SD of at most 1.5. Catalysts with a single measurement were not
> assigned an SD of zero. These statistics describe variation across the
> adopted measurements and acquisition/calibration batches.

The activity comparison and the H/D models use reviewed screening values,
not means incorporating supplementary repeat measurements.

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

No run-record or received-assets directories are created. This is a review
package, not part of the NMR/MS response-figure runner in the parent directory.
