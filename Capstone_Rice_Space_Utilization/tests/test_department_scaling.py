"""Run from this project folder: python -m unittest discover -s tests -v."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from department_scaling import (DEFAULT_INPUT, compare_methods,
                                flag_scores, load_departments, mean_neighbor_distance)


class ScalingTests(unittest.TestCase):
    def test_report_department_sets(self):
        # Fixed report findings, independent of the plotting implementation.
        results, summary, _ = compare_methods(load_departments(DEFAULT_INPUT))
        common = {"Kinder Institute for Urban Research", "Sociology",
                  "Rice Advanced Materials Institute",
                  "Ralph S. O'Connor Building for Engineering and Science"}
        returning = {"Mechanical Engineering", "Rice 360 Institute for Global Health"}
        expected = {
            1: common | returning | {"Nat Sci - Dean's Office", "Chemical & Biomolecular Engineering"},
            2: common | returning,
            3: common | {"Psychological Sciences"},
            4: common | returning | {"Psychological Sciences", "Computer Science"},
        }
        for version, names in expected.items():
            self.assertEqual(set(results.loc[results[f"version{version}_flag"], "GROUP_NAME"]), names)
        self.assertEqual(summary.flagged.tolist(), [8, 6, 5, 8])

    def test_duplicate_points_keep_other_departments(self):
        values = np.array([[0., 0.], [0., 0.], [3., 4.]])
        np.testing.assert_allclose(mean_neighbor_distance(values, 1), [0, 0, 5])
        np.testing.assert_allclose(mean_neighbor_distance(values, 2), [2.5, 2.5, 5])

    def test_zero_features_and_zero_mad(self):
        data = pd.DataFrame({"GROUP_NAME": list("abcdef"), "time_util": 0., "capacity_util": 0.})
        results, summary, transformed = compare_methods(data)
        self.assertFalse(results.versions_flagged.any())
        self.assertTrue(np.isfinite(transformed.select_dtypes("number")).all().all())
        np.testing.assert_allclose(summary.threshold, 3e-9)
        flags, *_ = flag_scores(np.array([0., 0., 0., 1.]), 3)
        self.assertEqual(flags.tolist(), [False, False, False, True])

    def test_flags_use_strict_threshold(self):
        # Median=1.5, MAD=1; the final score equals the threshold.
        flags, *_ = flag_scores(np.array([0., 1., 2., 4.5]), 3)
        self.assertFalse(flags.any())

    def test_invalid_k_and_multiplier(self):
        for k in [0, 3, 1.5]:
            with self.assertRaises(ValueError):
                mean_neighbor_distance(np.zeros((3, 2)), k)
        for mult in [0, -1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                flag_scores(np.array([1., 2., 3.]), mult)

    def test_invalid_csvs(self):
        valid = pd.DataFrame({"GROUP_NAME": ["A", "B"], "time_util": [1., 2.],
                              "capacity_util": [3., 4.]})
        cases = [valid.drop(columns="time_util"), valid.iloc[:0],
                 valid.assign(GROUP_NAME=[" A ", "A"]), valid.assign(GROUP_NAME=[None, "B"]),
                 valid.assign(GROUP_NAME=[" ", "B"])]
        for value in [-1, float("nan"), float("inf"), "invalid"]:
            cases.append(valid.assign(time_util=[value, 2]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            for data in cases:
                data.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    load_departments(path)


if __name__ == "__main__":
    unittest.main()
