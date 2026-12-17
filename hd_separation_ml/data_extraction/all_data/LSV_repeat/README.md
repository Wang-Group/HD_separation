# Reviewed Raw LSV Curves

The 1,582 TXT files cover 677 sample and same-recipe groups. They comprise
669 original scans, 733 supplementary repeats, 143 additional archived scans
and 37 same-recipe reference measurements. The manifest identifies the
retained Ag-Ce and Mo-Mg scans and assigns Co-Fe32 to `reference_Co-Fe`.

For Supplementary Fig. 11, start with `manifest.csv` and the
[LSV extraction rules](../../../../0-Figures/Figure1/revision_figure/README.md).
For the 168 individual scans used in Fig. 1C, see `Figure1C_LSV/scan_index.csv`
in `Figure1.zip` on Figshare.

## Organization

- `repeat/<sample>/`: retained original, supplementary and archive measurements.
- `reference/<system>/`: existing identifiers for same-recipe BO measurements.
  These are ordinary sample groups in the current figure, not a separate
  performance class. Preserve their mapping to avoid duplicate counting.
- `manifest.csv`: relative source paths, curve identities, units, area evidence,
  and SHA256 checksums. No local absolute paths are included.

File numbers follow the original acquisition sequence. Use the manifest
and curve IDs to identify distinct scans across directories. A scan count
alone does not establish the number of independently prepared electrodes.

## Units and Area

All TXT bytes, values and acquisition headers are unchanged.
The 144 files marked `-2cm2` retain their area annotation and unscaled readings.
Check the exported unit before area normalization: an already normalized
current density must not be divided by area again. Absence of the suffix
does not independently establish a 1 cm2 electrode area.
