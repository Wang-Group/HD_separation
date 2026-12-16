# LSV repeatability in Supplementary Figs. 11 and 13

Supplementary Fig. 11 summarizes the variation in overpotential at a current
density of -10 mA/cm2. Supplementary Fig. 13 uses the same crossing-derived
statistics alongside measurements of H/D separation.

## From scans to catalysts

The 1,583 scans cover 677 source labels. Pooling five series prepared with
the same recipes gives 672 catalyst groups. The extraction records distinguish
1,105 interpolated crossings, 64 rising-point estimates, 7 nearest-point
estimates, 382 scan limits and 25 scans without an accepted result.

Only the crossings enter the overpotential means and sample standard
deviations (SDs). Of 424 groups with at least one crossing, 349 have two or
more (1,030 crossings in total). The remaining 75 contribute a mean but no
SD. Another 248 groups have no accepted crossing.

## Interpreting the spread

The median SD across the 349 groups is 24.01 mV, the mean is 31.32 mV and
the 95th percentile is 85.14 mV. Eleven groups have SDs above 100 mV and
are included. The SDs use uncapped values and the n-1 denominator. Counts
refer to scans, not necessarily to independently prepared electrodes.

For per-group counts and values, see `tables/replicate_counts.csv` and
`tables/sample_SD_distribution.csv`. The extraction rules are in
`../../0-Figures/Figure1/revision_figure/lsv_rules.py`. The scan records
retain their area conventions, potential conversion and the Co-Ce repeat4
noise exception. No further iR correction is applied during aggregation.

