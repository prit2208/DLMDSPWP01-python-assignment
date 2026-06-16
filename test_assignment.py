"""
test_assignment.py
==================

Unit-test suite for the assignment, written with the standard ``unittest``
framework.

The tests cover:

* the inheritance-based data loaders and their column validation,
* the custom exception hierarchy,
* the least-squares selection logic on a small synthetic data set with a
  known answer,
* the ``sqrt(2)`` mapping criterion (both accepted and rejected points),
* the database round-trip (write then read), and
* the end-to-end pipeline on the real input files.

Run with::

    python -m unittest test_assignment.py -v
"""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from analysis import FunctionSelector, TestMapper
from data_handler import IdealFunctions, TestData, TrainingData
from database import DatabaseManager
from exceptions import (
    AssignmentError,
    ColumnStructureError,
    DataFileError,
    FunctionSelectionError,
)


class TestDataLoaders(unittest.TestCase):
    """Tests for the inheritance-based CSV loaders."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp()

    def _write(self, name: str, df: pd.DataFrame) -> str:
        path = os.path.join(self.tmp, name)
        df.to_csv(path, index=False)
        return path

    def test_training_loads_valid_file(self) -> None:
        df = pd.DataFrame(
            {"x": [0, 1], "y1": [0, 1], "y2": [0, 2], "y3": [0, 3], "y4": [0, 4]}
        )
        path = self._write("train.csv", df)
        loaded = TrainingData(path).load()
        self.assertEqual(list(loaded.columns), ["x", "y1", "y2", "y3", "y4"])

    def test_training_rejects_wrong_columns(self) -> None:
        df = pd.DataFrame({"x": [0, 1], "y1": [0, 1]})
        path = self._write("bad.csv", df)
        with self.assertRaises(ColumnStructureError):
            TrainingData(path).load()

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(DataFileError):
            TestData("does_not_exist.csv").load()

    def test_test_iter_requires_load(self) -> None:
        df = pd.DataFrame({"x": [0.0], "y": [1.0]})
        path = self._write("test.csv", df)
        td = TestData(path)
        with self.assertRaises(DataFileError):
            list(td.iter_rows())
        td.load()
        self.assertEqual(list(td.iter_rows()), [(0.0, 1.0)])

    def test_ideal_expected_columns(self) -> None:
        self.assertEqual(len(IdealFunctions("x").expected_columns), 51)


class TestExceptionHierarchy(unittest.TestCase):
    """The custom exceptions should all derive from AssignmentError."""

    def test_hierarchy(self) -> None:
        self.assertTrue(issubclass(ColumnStructureError, DataFileError))
        self.assertTrue(issubclass(DataFileError, AssignmentError))
        self.assertTrue(issubclass(FunctionSelectionError, AssignmentError))


class TestFunctionSelector(unittest.TestCase):
    """Least-squares selection on a synthetic data set with a known answer."""

    def setUp(self) -> None:
        x = np.linspace(-5, 5, 50)
        # Training functions are exact copies of four known ideal functions
        # plus a tiny perturbation, so the selector must recover them.
        self.ideal = pd.DataFrame({"x": x})
        for i in range(1, 51):
            self.ideal[f"y{i}"] = i * x  # 50 distinct linear functions
        self.training = pd.DataFrame(
            {
                "x": x,
                "y1": 3 * x + 1e-6,
                "y2": 7 * x,
                "y3": 20 * x,
                "y4": 42 * x,
            }
        )

    def test_selects_expected_functions(self) -> None:
        selector = FunctionSelector(self.training, self.ideal)
        best = selector.select()
        self.assertEqual(best["y1"], "y3")
        self.assertEqual(best["y2"], "y7")
        self.assertEqual(best["y3"], "y20")
        self.assertEqual(best["y4"], "y42")

    def test_non_distinct_raises(self) -> None:
        # All training functions identical -> all map to the same ideal.
        x = np.linspace(-5, 5, 50)
        ideal = pd.DataFrame({"x": x})
        for i in range(1, 51):
            ideal[f"y{i}"] = i * x
        training = pd.DataFrame(
            {"x": x, "y1": 3 * x, "y2": 3 * x, "y3": 3 * x, "y4": 3 * x}
        )
        with self.assertRaises(FunctionSelectionError):
            FunctionSelector(training, ideal).select()


class TestMapperLogic(unittest.TestCase):
    """Tests for the sqrt(2) mapping criterion."""

    def setUp(self) -> None:
        x = np.array([0.0, 1.0, 2.0])
        self.ideal = pd.DataFrame({"x": x, "y10": [0.0, 10.0, 20.0]})
        self.best_fit = {"y1": "y10"}
        # Largest training deviation chosen as 1.0 -> threshold = sqrt(2).
        self.max_dev = {"y1": 1.0}
        self.mapper = TestMapper(self.ideal, self.best_fit, self.max_dev)

    def test_point_within_threshold_is_mapped(self) -> None:
        # deviation 1.0 < sqrt(2) ~ 1.414 -> accepted.
        record = self.mapper.map_point(1.0, 11.0)
        self.assertIsNotNone(record)
        self.assertEqual(record["ideal_func"], "y10")
        self.assertAlmostEqual(record["delta_y"], 1.0)

    def test_point_outside_threshold_is_rejected(self) -> None:
        # deviation 2.0 > sqrt(2) -> rejected.
        self.assertIsNone(self.mapper.map_point(1.0, 12.0))

    def test_unknown_x_raises(self) -> None:
        from exceptions import MappingError

        with self.assertRaises(MappingError):
            self.mapper.map_point(99.0, 0.0)

    def test_map_all_counts(self) -> None:
        rows = [(1.0, 11.0), (1.0, 12.0)]  # one accepted, one rejected
        mapped, unassigned = self.mapper.map_all(rows)
        self.assertEqual(len(mapped), 1)
        self.assertEqual(unassigned, 1)


class TestDatabaseRoundTrip(unittest.TestCase):
    """The database manager should round-trip data frames and mappings."""

    def test_write_and_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = DatabaseManager(os.path.join(tmp, "rt.db"))
            df = pd.DataFrame({"x": [1, 2], "y1": [3, 4]})
            db.write_dataframe(df, "t")
            back = db.read_table("t")
            pd.testing.assert_frame_equal(df, back)

    def test_save_mappings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = DatabaseManager(os.path.join(tmp, "m.db"))
            db.save_mappings(
                [{"x": 1.0, "y": 2.0, "delta_y": 0.5, "ideal_func": "y10"}]
            )
            back = db.read_table("test_mapping")
            self.assertEqual(len(back), 1)
            self.assertEqual(back.loc[0, "No. of ideal func"], "y10")


class TestEndToEnd(unittest.TestCase):
    """Smoke test of the full pipeline on the real datasets, if present."""

    def test_pipeline_runs(self) -> None:
        if not os.path.isfile("datasets/train.csv"):
            self.skipTest("real datasets not available")
        from main import run

        with tempfile.TemporaryDirectory() as tmp:
            summary = run(
                db_path=os.path.join(tmp, "e2e.db"),
                html_path=os.path.join(tmp, "e2e.html"),
            )
            self.assertEqual(len(summary["best_fit"]), 4)
            self.assertEqual(len(set(summary["best_fit"].values())), 4)
            total = summary["n_mapped"] + summary["n_unassigned"]
            self.assertEqual(total, 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
