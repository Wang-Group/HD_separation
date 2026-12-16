"""Refresh Figure 3 from saved independent fits and sample-keyed screening labels."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

import eis_drt_hd_separation_validation as drt
import eis_hd_separation_validation as eis


DATA = Path(__file__).resolve().parent / "data"
INITIAL = "initial_screening_no_BO"
HD = "separation_coefficient"


def screening_labels(path: Path | None) -> pd.Series:
    frame = eis.load_labels() if path is None else pd.read_csv(path)
    samples = eis.load_initial_samples()
    labels = frame[frame["sample"].isin(samples)].set_index("sample", verify_integrity=True)[HD]
    if len(samples) != 561 or set(labels.index) != samples or not np.isfinite(labels).all():
        raise ValueError("Expected one finite H/D label per initial-screening acquisition")
    return labels


def relabel(path: Path, labels: pd.Series, *, full_cohort: bool = False) -> pd.DataFrame:
    """Keep the original precision of measurements and non-screening labels."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = reader.fieldnames
    if full_cohort:
        cohort = [r["sample"] for r in rows if r["dataset_subset"] == INITIAL]
        if len(cohort) != len(labels) or set(cohort) != set(labels.index):
            raise ValueError(f"Unexpected screening cohort in {path.name}")
    changed = False
    for row in rows:
        if row.get("dataset_subset", INITIAL) != INITIAL:
            continue
        value = labels.at[row["sample"]]
        if float(row[HD]) != value:
            row[HD] = str(value)
            changed = True
    if changed:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fields)
            writer.writeheader()
            writer.writerows(rows)
    return pd.read_csv(path, float_precision="round_trip")


def update_eis(labels: pd.Series) -> None:
    folder = eis.OUT_DATA
    wide = relabel(folder / "eis_interpolated_frequency_matrix.csv", labels, full_cohort=True)
    bands = relabel(folder / "eis_band_integral_features.csv", labels, full_cohort=True)
    grid = pd.read_csv(folder / "eis_frequency_grid.csv", float_precision="round_trip")
    freq = eis.make_per_frequency_correlations(wide, grid)
    corr = eis.make_band_correlations(bands)
    freq.to_csv(folder / "eis_per_frequency_correlations.csv", index=False)
    corr.to_csv(folder / "eis_band_feature_correlations.csv", index=False)
    missing = sorted(set(labels.index) - {p.stem for p in eis.EIS_DIR.glob("*.txt")})
    try:
        errors = pd.read_csv(folder / "eis_parse_errors.csv")
    except pd.errors.EmptyDataError:
        errors = pd.DataFrame()
    eis.write_summary(labels.reset_index(), wide, errors, missing, corr)


def sensitivity_summary(folder: Path, features: pd.DataFrame, corr: pd.DataFrame) -> None:
    method = (
        "Nonnegative Tikhonov inversion of capacitive -Z''."
        if folder.name == "eis_drt_validation"
        else "pyDRTtools PWL, combined real and imaginary data, GCV-selected regularization."
    )
    focus = ["drt_total_area_ohm", "imag_loss_r2", "imag_loss_rel_rmse",
             "long_over_short_tau_area", "long_tau_0p1_10Hz__fraction",
             "very_long_tau_0p1_1Hz__fraction", "mid_tau_10_1kHz__fraction",
             "short_tau_1k_100kHz__fraction"]
    columns = ["subset", "feature", "n", "pearson", "spearman"]
    selected = corr.loc[corr["feature"].isin(focus), columns].sort_values(["subset", "feature"])
    top = corr.loc[corr["subset"].eq(INITIAL), columns[1:]].head(20)
    lines = [
        "Figure 3 DRT sensitivity analysis", "", method,
        "The H/D labels were updated for the initial screen only. The fitted distributions are unchanged.",
        f"Matched spectra: {len(features)}",
        f"Initial screening: {features['dataset_subset'].eq(INITIAL).sum()}",
        f"Digit-suffixed follow-up or BO: {features['dataset_subset'].ne(INITIAL).sum()}",
        "The pooled analysis is a sensitivity check, not the cohort used for Figure 3.", "",
        "Focused DRT correlations:", selected.round(4).to_string(index=False), "",
        "Top initial-screening DRT correlations:", top.round(4).to_string(index=False),
    ]
    (folder / "drt_hd_validation_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def window_statistics(features: pd.DataFrame, distributions: pd.DataFrame) -> None:
    """Use the integrated area before the 0.01-ohm log-axis display floor."""
    from scipy.stats import spearmanr

    window = distributions[distributions["tau_s"].between(0.0008, 0.020)]
    area = window.groupby("sample")["area_ohm"].sum()
    values = {
        "drt_total_area_ohm": features["drt_total_area_ohm"],
        "drt_area_0p8_20ms_ohm": area.loc[features["sample"]],
        "pydrttools_R_ohm": features["pydrttools_R_ohm"],
    }
    rows = []
    for name, x in values.items():
        rho, p = spearmanr(x, features[HD], nan_policy="raise")
        rows.append({"feature": name, "n": len(x), "spearman": rho, "p_two_sided": p})
    pd.DataFrame(rows).to_csv(drt.OUT_DATA / "drt_screening_associations.csv", index=False)


def update_drt(folder: Path, labels: pd.Series) -> None:
    sensitivity = folder != drt.OUT_DATA
    features = relabel(folder / "drt_features.csv", labels, full_cohort=True)
    distributions = pd.read_csv(folder / "drt_distributions_long.csv", float_precision="round_trip")
    counts = distributions.groupby("sample").size()
    if (len(features) != (706 if sensitivity else 561) or not counts.eq(90).all()
            or set(counts.index) != set(features["sample"])):
        raise ValueError(f"Unexpected DRT coverage in {folder.name}")
    corr = drt.make_correlations(features, include_followup=sensitivity)
    tau = drt.tau_correlations(features, distributions, include_all=sensitivity)
    corr.to_csv(folder / "drt_feature_correlations.csv", index=False)
    tau.to_csv(folder / "drt_tau_resolved_correlations.csv", index=False)
    if sensitivity:
        sensitivity_summary(folder, features, corr)
    else:
        missing = sorted(set(labels.index) - {p.stem for p in eis.EIS_DIR.glob("*.txt")})
        drt.write_summary(labels.reset_index(), features, corr, missing)
        window_statistics(features, distributions)


def low_error_comparison(data: pd.DataFrame, panel) -> None:
    """Independent comparison: ten lowest errors among each set of 20 extremes."""
    pools, fits = [], []
    for group, direction, candidates in [
        ("Top 10 HD", "high", data.nlargest(20, HD)),
        ("Bottom 10 HD", "low", data.nsmallest(20, HD)),
    ]:
        chosen = candidates.nsmallest(10, "imag_loss_rel_rmse")["sample"].tolist()
        columns = ["sample", HD, "imag_loss_rel_rmse", "imag_loss_r2", "drt_total_area_ohm"]
        pool = candidates[columns].copy()
        pool.insert(0, "selected_for_panel_b", pool["sample"].isin(chosen))
        pool.insert(0, "candidate_group", f"{direction}_HD_candidate")
        pools.append(pool)
        fits.append(panel.build_named_fit_table(data, chosen, group))
    pd.concat(pools).to_csv(drt.OUT_DATA / "figure3B_low_error_selection_pool.csv", index=False)
    pd.concat(fits).to_csv(drt.OUT_DATA / "figure3B_top_bottom_pydrttools_eis_fits.csv", index=False)


def update_panels(labels: pd.Series) -> None:
    import matplotlib as mpl

    mpl.rcParams["svg.hashsalt"] = "figure3"
    with mpl.rc_context():
        import figure3_drt_fitting_heatmap as heatmap

        features, _ = heatmap.load_heatmap_data()
        if not np.allclose(features[HD].to_numpy(), labels.loc[features["sample"]].to_numpy(), atol=1e-13, rtol=0):
            raise ValueError("Refresh the numerical tables first")
        heatmap.main()

    import figure3_eis_drt_ab_panels as panel
    import figure3_eis_goodfit_background_alt as background

    # The original exports use a fixed background library. Reapply the foreground
    # exclusion and plotting bounds to that library, not to all measured spectra.
    for path in drt.OUT_DATA.glob("figure3B_*background*.csv"):
        relabel(path, labels)
    panel.main()
    low_error_comparison(panel.load_panel_a_data(), panel)
    background.main(replace_panel_source=True)

    # Matplotlib emits a space before each newline in multiline SVG paths.
    for stem in (
        "figure3_drt_fitting_heatmap_initial", "figure3A_drt_2d_map_initial",
        "figure3AB_eis_drt_top_row_initial", "figure3B_eis_top_bottom_initial",
        "figure3AB_eis_drt_top_row_goodfit_background_initial_20260505_211231",
        "figure3B_eis_top_bottom_goodfit_background_initial_20260505_211231",
    ):
        path = panel.OUT_FIG / f"{stem}.svg"
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, help="CSV with sample and separation_coefficient; default: project workbook")
    parser.add_argument("--panels", action="store_true", help="Refit representative curves and render the panel sources")
    args = parser.parse_args()
    labels = screening_labels(args.labels)
    if args.panels:
        update_panels(labels)
        return

    import eis_drt_postfit_content_analysis as postfit

    update_eis(labels)
    for folder in [drt.OUT_DATA, DATA / "eis_drt_validation", DATA / "eis_pydrttools_pwl_gcv_validation"]:
        update_drt(folder, labels)
    postfit.main(plots=False)


if __name__ == "__main__":
    main()
