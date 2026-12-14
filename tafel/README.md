# Local Tafel slopes

Start with the instrument TXT files from [Figshare](https://doi.org/10.6084/m9.figshare.32298327).
Download `1-SI_data.zip` or the complete `32298327.zip`. No extraction, Word files,
Source Data workbook or local laboratory paths are required.

## Reproduce

From the repository root, with Python 3.13 and a new output directory:

```bash
python -m pip install numpy==2.1.3 matplotlib==3.10.0
python tafel/reproduce.py --archive "1-SI_data.zip" --out reproduced/tafel
python tafel/plot.py reproduced/tafel --out reproduced/figures
python -m unittest discover -s tafel
```

Only NumPy is needed for the numerical results. Matplotlib renders PNG and SVG;
the preferred font is Arial. Set the environment variable `HD_FIGSHARE_ZIP` to
the path of the ZIP before running the tests to include the 12-scan regression test.
The outputs can be compared with the following reference tables:

- [Input files and SHA-256 checksums](results/inputs.csv)
- [Local slopes, fitted intercepts, window bounds, point counts and log-current ranges](results/local_fits.csv)
- [Eight mean slopes and the displayed rounded values](results/S73.csv)

## From current to slope

For the twelve specific scans in `1-SI_data/Section 6/LSV/`, the instrument area
setting was 1 cm². The exported numeric current column therefore gives the
whole-electrode current in A numerically, even where the header says A/cm².
Calculate j in mA cm⁻² using 1000 times that column divided by **2 cm² for Ni foam**
or **1 cm² for Co, CoMo and CoV**. This is not an area convention for the entire library.
Do not divide the current densities in the paper's Source Data workbook again.

First convert the exported potential
to the RHE scale by adding 0.098 + 0.0592 × 14 V; do not apply a second iR correction.
For S65, S73 and S74, retain only potentials at or below 0 V vs RHE before
selecting current bins or fitting windows. The raw scans remain unchanged.
The slope is the ordinary least-squares coefficient of |η| in mV against
log₁₀(|j| / (mA cm⁻²)). Use the first observation in acquisition order whose current
rounds to the selected bin (ties to even). Fit all cathodic observations in the
inclusive potential interval beginning at that observation's |η|. Never use the
rounded figure labels as inputs.

| Figure | Selection rule | Fit interval from the anchor | Output |
| --- | --- | --- | --- |
| S65 | Mixed electrolyte; select observed absolute currents strictly between 3 and 50 mA before rounding to integer mA. Retain those anchors, then express the abscissa and fits in current density. | 0 to +5 mV | 191 local fits. Ni bin spacing is 0.5 mA cm⁻². |
| S73 | For **each** electrolyte, select all 21 integer magnitudes of j from 10 to 30 mA cm⁻² after area normalization. | 0 to +20 mV in both media | Average the 21 local slopes with equal weight. |
| S74 | Select observed magnitudes of j strictly within 10–46 (Ni) or 10–50 (others) in H₂O, and 5–30 (Ni) or 5–50 (others) in D₂O, then round and keep distinct bins. | 0 to +20 mV in H₂O; 0 to +10 mV in D₂O | 324 local fits, used for the displayed profiles only. |

S65 reports approximate plateau readings. The code reproduces the local
curves and their inset fits; it does not impose an undocumented plateau cutoff.
For fixed points a constant area factor translates the log-current axis and
changes the intercept but not the slope. **S73 instead fixes the current-density
range**, so changing the area can change which points enter the fit.

## S73 results

Mean slopes in mV dec⁻¹, rounded to integers:

| Electrode | H₂O | D₂O |
| --- | ---: | ---: |
| Ni foam | 181 | 149 |
| Co | 124 | 120 |
| CoMo | 164 | 191 |
| CoV | 102 | 300 |

The [v3 deposit](https://doi.org/10.6084/m9.figshare.32298327.v3) has the
same 12 input scans. Its earlier summary workbooks assumed 2 cm² for all
electrodes. Use the raw scans and the areas above instead.

Do not average S74 to recover S73. The D₂O windows and the ranges of displayed
currents differ. S72B is a current-ratio measurement, not a ratio of Tafel slopes.

## Separate screening procedure

```bash
python tafel/reproduce.py --screening scan.csv --out reproduced/screening
```

This is an implementation of the Methods description, **not recovered
historical screening software**. Supply one scan in acquisition order with
CSV headers `E_RHE_V,j_mA_cm2`, already converted to V vs RHE and mA cm⁻².
The script takes the first observation in each populated integer bin from −40
to −2 mA cm⁻² and fits a **centered ±5 mV** interval. The first-observation
convention here is an implementation choice. Missing bins are omitted.
A populated bin with insufficient distinct currents raises an error.
Inspect the local profile to assess convergence. This mode is not used for
S65, S73 or S74.
