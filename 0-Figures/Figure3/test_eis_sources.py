"""Check source identities without fitting EIS, DRT or ML models."""

import ast
import unittest
from pathlib import Path

import pandas as pd

import eis_hd_separation_validation as eis


class EISSourceTests(unittest.TestCase):
    def test_cohort_matches_saved_eis_and_drt(self):
        samples = pd.read_csv(eis.INITIAL_SAMPLE_FILE)["sample"]
        self.assertEqual(len(samples), 561)
        self.assertEqual(samples.nunique(), 561)
        expected = set(samples)
        self.assertEqual(eis.load_initial_samples(), expected)
        for relative in (
            "eis_hd_validation/eis_band_integral_features.csv",
            "eis_pydrttools_validation/drt_features.csv",
        ):
            with self.subTest(table=relative):
                saved = pd.read_csv(eis.FIG3_DIR / "data" / relative)
                self.assertEqual(set(saved["sample"]), expected)

    def test_raw_files_and_labels_cover_the_cohort(self):
        samples = eis.load_initial_samples()
        missing = [name for name in samples if not (eis.EIS_DIR / f"{name}.txt").is_file()]
        self.assertEqual(missing, [])
        self.assertTrue(samples.issubset(set(eis.load_labels()["sample"])))

    def test_screening_labels_match_workbook_and_saved_fits(self):
        folder = eis.FIG3_DIR / "data"
        labels = eis.load_labels().set_index("sample")["separation_coefficient"]
        expected = labels.loc[sorted(eis.load_initial_samples())]
        for path in folder.rglob("*.csv"):
            if path.stat().st_size < 5:
                continue
            if "separation_coefficient" not in pd.read_csv(path, nrows=0).columns:
                continue
            with self.subTest(table=path.name):
                rows = pd.read_csv(path, usecols=["sample", "separation_coefficient"])
                saved = rows.set_index("sample")["separation_coefficient"]
                matched = saved[saved.index.isin(expected.index)]
                self.assertGreater(len(matched), 0)
                self.assertTrue((matched - expected.loc[matched.index]).abs().lt(1e-12).all())

    def test_panel_membership_and_window(self):
        folder = eis.FIG3_DIR / "data" / "eis_pydrttools_validation"
        members = pd.read_csv(folder / "figure3AB_top_bottom_samples.csv")["sample"].tolist()
        pool = pd.read_csv(folder / "figure3B_diverse_selection_pool.csv")
        chosen = pool[pool["selected_for_panel_b"]].sort_values("selection_order")
        self.assertEqual(chosen["sample"].tolist(), members)
        self.assertEqual(len(set(members)), 10)
        self.assertIn("Sc-Y", members)
        self.assertNotIn("Mo-In", members)
        fits = pd.read_csv(folder / "figure3B_diverse_pydrttools_eis_fits.csv")
        self.assertEqual(set(fits["sample"]), set(members))
        self.assertEqual(len(fits[fits["freq_hz"] <= 1000]), 390)
        bg = pd.read_csv(folder / "figure3B_goodfit_background_samples_20260505_211231.csv")
        self.assertEqual(bg["sample"].nunique(), 141)
        self.assertFalse(set(bg["sample"]).intersection(members))
        features = pd.read_csv(folder / "drt_features.csv").set_index("sample")
        dist = pd.read_csv(folder / "drt_distributions_long.csv")
        window = dist[dist["tau_s"].between(0.0008, 0.020)].groupby("sample")["area_ohm"].sum()
        stats = pd.read_csv(folder / "drt_screening_associations.csv").set_index("feature")
        for key, values in [("drt_total_area_ohm", features["drt_total_area_ohm"]),
                            ("drt_area_0p8_20ms_ohm", window)]:
            self.assertEqual(len(values), 561)
            rho = eis.spearman(features["separation_coefficient"], values)
            self.assertAlmostEqual(rho, stats.at[key, "spearman"], places=12)

    def test_drt_uses_the_same_cohort_without_loading_solver(self):
        source = eis.FIG3_DIR / "eis_drt_hd_separation_validation.py"
        tree = ast.parse(source.read_text(encoding="utf-8-sig"))
        wanted = []
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "INITIAL_SAMPLE_FILE"
                for target in node.targets
            ):
                wanted.append(node)
            if isinstance(node, ast.FunctionDef) and node.name == "load_initial_samples":
                wanted.append(node)
        self.assertEqual(len(wanted), 2)
        scope = {"FIG3_DIR": eis.FIG3_DIR, "pd": pd, "Path": Path}
        exec(compile(ast.Module(body=wanted, type_ignores=[]), str(source), "exec"), scope)
        self.assertEqual(scope["INITIAL_SAMPLE_FILE"], eis.INITIAL_SAMPLE_FILE)
        self.assertEqual(scope["load_initial_samples"](), eis.load_initial_samples())


if __name__ == "__main__":
    unittest.main()
