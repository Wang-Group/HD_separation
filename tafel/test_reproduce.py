"""Unit tests; set HD_FIGSHARE_ZIP for the archived-data regression test."""

import csv
import os
from collections import Counter
from pathlib import Path
import unittest
from unittest.mock import Mock
import numpy as np

from reproduce import COLUMNS, display_fits, fits, read_curve, reproduce


class LocalFits(unittest.TestCase):
    def test_anchors_and_windows_exclude_positive_rhe_potentials(self):
        archive = Mock()
        archive.namelist.return_value = ["1-SI_data/Section 6/LSV/D2O/CoV-test.txt"]
        # Both sides of zero vs RHE have negative recorded potentials and currents.
        archive.read.return_value = (
            b"metadata\nE I\n-0.917 -0.005\n-0.935 -0.005\n-0.939 -0.006\n"
        )
        e, j, _, _ = read_curve(archive, "CoV", "D2O")
        (row,) = fits(e, j, [-5], 0, 10)
        self.assertAlmostEqual(row[3], 8.2)
        self.assertEqual(row[6], 2)
        self.assertAlmostEqual(row[1], 4 / np.log10(6 / 5))

    def test_ni_retains_original_anchor_and_halves_abscissa(self):
        i = -np.arange(3.25, 51, 0.25)
        e = -(110 + 120 * np.log10(-i)) / 1000
        ni = np.array(display_fits(e, i, "Ni", "H2O_D2O"))
        co = np.array(display_fits(e, i, "Co", "H2O_D2O"))
        np.testing.assert_allclose(ni[:, 0], co[:, 0] / 2)
        np.testing.assert_allclose(ni[:, 1], 120)
        np.testing.assert_allclose(ni[:, 2], 110 + 120 * np.log10(2))
        np.testing.assert_equal(ni[:, 3:7], co[:, 3:7])

    def test_forward_and_centered_selection(self):
        e = -np.array([97, 100, 103, 108, 117, 122]) / 1000
        j = -np.array([9, 9.6, 10, 11, 12, 13])
        (forward,) = fits(e, j, [-10], 0, 20)
        (center,) = fits(e, j, [-10], 5, 5)
        self.assertEqual(forward[3:7], (100, 100, 120, 4))
        self.assertEqual(center[3:7], (100, 95, 105, 3))
        with self.assertRaises(ValueError):
            list(fits(e, j, [-25], 0, 20))

    @unittest.skipUnless(
        os.getenv("HD_FIGSHARE_ZIP"), "set HD_FIGSHARE_ZIP to check all 12 scans"
    )
    def test_archive(self):
        local, means, inputs = reproduce(Path(os.environ["HD_FIGSHARE_ZIP"]))
        path = Path(__file__).parent / "results"

        def read(name):
            with (path / name).open(encoding="utf-8") as f:
                return list(csv.DictReader(f))

        self.assertEqual(
            [i[-1] for i in inputs], [i["sha256"] for i in read("inputs.csv")]
        )
        self.assertEqual(
            Counter(x[0][:3] for x in local), {"S65": 191, "S73": 168, "S74": 324}
        )
        self.assertEqual(
            [r[-1] for r in means], [181, 149, 124, 120, 164, 191, 102, 300]
        )
        for a, b in zip(local, read("local_fits.csv"), strict=True):
            self.assertEqual(a[:3], tuple(b[k] for k in COLUMNS[:3]))
            np.testing.assert_allclose(
                a[3:], [float(b[k]) for k in COLUMNS[3:]], atol=1e-7, rtol=1e-8
            )


if __name__ == "__main__":
    unittest.main()
