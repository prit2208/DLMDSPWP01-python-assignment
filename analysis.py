"""
analysis.py
===========

Core numerical logic of the assignment.

Two responsibilities live here:

1. :class:`FunctionSelector` chooses, for each of the four training functions,
   the ideal function (out of fifty) that minimises the sum of squared
   deviations (the ordinary least-squares criterion).

2. :class:`TestMapper` decides, for each test point, whether it can be
   assigned to one of the four chosen ideal functions. A point is assignable
   if its deviation from the ideal function does not exceed the largest
   training-vs-ideal deviation for that function by more than a factor of
   ``sqrt(2)``.

Both classes operate on Pandas data frames and NumPy arrays for speed and
clarity.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from exceptions import FunctionSelectionError, MappingError


class FunctionSelector:
    """Select the four best-fitting ideal functions via least squares.

    Parameters
    ----------
    training_df:
        Training data with columns ``x, y1, y2, y3, y4``.
    ideal_df:
        Ideal-function data with columns ``x, y1 .. y50``.
    """

    def __init__(self, training_df: pd.DataFrame, ideal_df: pd.DataFrame) -> None:
        self.training_df = training_df
        self.ideal_df = ideal_df
        #: Mapping ``training_col -> chosen ideal_col`` filled in by :meth:`select`.
        self.best_fit: dict[str, str] = {}
        #: Mapping ``training_col -> max abs deviation`` for the chosen pair.
        self.max_deviation: dict[str, float] = {}

    def select(self) -> dict[str, str]:
        """Run the least-squares selection.

        For every training function the method computes the sum of squared
        deviations against each of the fifty ideal functions and keeps the
        ideal function with the smallest sum.

        Returns
        -------
        dict[str, str]
            Mapping from each training column to its chosen ideal column.

        Raises
        ------
        FunctionSelectionError
            If fewer than four distinct ideal functions are selected.
        """
        training_cols = ["y1", "y2", "y3", "y4"]
        ideal_cols = [f"y{i}" for i in range(1, 51)]
        ideal_values = self.ideal_df[ideal_cols].to_numpy()

        for train_col in training_cols:
            train_values = self.training_df[train_col].to_numpy().reshape(-1, 1)
            # Sum of squared deviations of every ideal function at once.
            squared_errors = (ideal_values - train_values) ** 2
            sse = squared_errors.sum(axis=0)
            best_index = int(np.argmin(sse))
            best_col = ideal_cols[best_index]
            self.best_fit[train_col] = best_col
            # Largest single absolute deviation for the chosen pair.
            self.max_deviation[train_col] = float(
                np.max(np.abs(ideal_values[:, best_index] - train_values.ravel()))
            )

        if len(set(self.best_fit.values())) < 4:
            raise FunctionSelectionError(
                "Selection did not yield four distinct ideal functions: "
                f"{self.best_fit}"
            )
        return self.best_fit


class TestMapper:
    """Map test points onto the four chosen ideal functions.

    Parameters
    ----------
    ideal_df:
        Ideal-function data (needed to look up ideal y-values).
    best_fit:
        Mapping ``training_col -> chosen ideal_col`` from :class:`FunctionSelector`.
    max_deviation:
        Mapping ``training_col -> max training deviation`` from the selector.
    """

    #: The tolerance factor mandated by the task brief.
    TOLERANCE_FACTOR = math.sqrt(2)

    def __init__(
        self,
        ideal_df: pd.DataFrame,
        best_fit: dict[str, str],
        max_deviation: dict[str, float],
    ) -> None:
        self.ideal_df = ideal_df
        self.best_fit = best_fit
        self.max_deviation = max_deviation
        # Pre-compute the allowed threshold per chosen ideal function.
        self.thresholds: dict[str, float] = {
            ideal_col: max_deviation[train_col] * self.TOLERANCE_FACTOR
            for train_col, ideal_col in best_fit.items()
        }
        # Fast x -> row-index lookup for the ideal grid.
        self._x_index = {x: i for i, x in enumerate(self.ideal_df["x"].to_numpy())}

    def map_point(self, x: float, y: float) -> dict | None:
        """Try to assign a single test point to a chosen ideal function.

        Parameters
        ----------
        x, y:
            Coordinates of the test point.

        Returns
        -------
        dict or None
            A mapping record (keys ``x, y, delta_y, ideal_func``) if the point
            satisfies the threshold for at least one ideal function, otherwise
            ``None``. When several ideal functions qualify, the one with the
            smallest deviation is chosen.

        Raises
        ------
        MappingError
            If the test x-value is not present in the ideal-function grid.
        """
        if x not in self._x_index:
            raise MappingError(f"Test x={x} not found in ideal-function grid.")
        row = self._x_index[x]

        candidates: list[tuple[float, str]] = []
        for ideal_col, threshold in self.thresholds.items():
            ideal_y = float(self.ideal_df[ideal_col].iloc[row])
            deviation = abs(y - ideal_y)
            if deviation <= threshold:
                candidates.append((deviation, ideal_col))

        if not candidates:
            return None
        deviation, ideal_col = min(candidates, key=lambda item: item[0])
        return {"x": x, "y": y, "delta_y": deviation, "ideal_func": ideal_col}

    def map_all(self, test_rows) -> tuple[list[dict], int]:
        """Map every test point in an iterable.

        Parameters
        ----------
        test_rows:
            Iterable of ``(x, y)`` tuples (e.g. ``TestData.iter_rows()``).

        Returns
        -------
        tuple[list[dict], int]
            A list of successful mapping records and the count of points that
            could not be assigned to any ideal function.
        """
        mapped: list[dict] = []
        unassigned = 0
        for x, y in test_rows:
            record = self.map_point(x, y)
            if record is None:
                unassigned += 1
            else:
                mapped.append(record)
        return mapped, unassigned
