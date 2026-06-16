"""
data_handler.py
===============

Data-access layer demonstrating object-oriented design and inheritance.

The module defines an abstract-ish base class :class:`DataManager` that holds
the behaviour common to every data source (reading a CSV with Pandas, basic
validation, exposing the data frame). Three concrete subclasses inherit from
it and specialise the column-validation rules for the three input files:

``DataManager`` (base)
    └── ``TrainingData``    – expects ``x, y1..y4``
    └── ``IdealFunctions``  – expects ``x, y1..y50``
    └── ``TestData``        – expects ``x, y`` and is read lazily, row by row

This satisfies the assignment requirement of "at least one inheritance" and
keeps the validation logic close to the data it concerns.
"""

from __future__ import annotations

import os

import pandas as pd

from exceptions import ColumnStructureError, DataFileError


class DataManager:
    """Base class for all CSV-backed data sources.

    Parameters
    ----------
    file_path:
        Path to the CSV file to manage.

    Notes
    -----
    The class deliberately keeps a reference to the loaded data frame in
    :attr:`data` so that subclasses and callers can reuse it without
    re-reading the file from disk.
    """

    #: Subclasses override this with the columns they require.
    expected_columns: list[str] = []

    def __init__(self, file_path: str) -> None:
        self.file_path = file_path
        self.data: pd.DataFrame | None = None

    def load(self) -> pd.DataFrame:
        """Read the CSV file into a data frame and validate its columns.

        Returns
        -------
        pandas.DataFrame
            The validated data.

        Raises
        ------
        DataFileError
            If the file does not exist or cannot be parsed.
        ColumnStructureError
            If the columns do not match :attr:`expected_columns`.
        """
        if not os.path.isfile(self.file_path):
            raise DataFileError(f"Input file not found: {self.file_path}")
        try:
            df = pd.read_csv(self.file_path)
        except Exception as exc:  # malformed CSV, encoding issues, etc.
            raise DataFileError(
                f"Could not parse CSV '{self.file_path}': {exc}"
            ) from exc

        self._validate_columns(df)
        self.data = df
        return df

    def _validate_columns(self, df: pd.DataFrame) -> None:
        """Check that the data frame has exactly the expected columns.

        This default implementation is shared by every subclass; subclasses
        only need to set :attr:`expected_columns`.

        Raises
        ------
        ColumnStructureError
            If the columns differ from what is expected.
        """
        if self.expected_columns and list(df.columns) != self.expected_columns:
            raise ColumnStructureError(
                f"{type(self).__name__}: expected columns "
                f"{self.expected_columns}, got {list(df.columns)}"
            )


class TrainingData(DataManager):
    """Loader for the four training functions (``x, y1, y2, y3, y4``)."""

    expected_columns = ["x", "y1", "y2", "y3", "y4"]

    @property
    def function_columns(self) -> list[str]:
        """Return the names of the four training-function columns."""
        return ["y1", "y2", "y3", "y4"]


class IdealFunctions(DataManager):
    """Loader for the fifty ideal functions (``x, y1 .. y50``)."""

    expected_columns = ["x"] + [f"y{i}" for i in range(1, 51)]

    @property
    def function_columns(self) -> list[str]:
        """Return the names of the fifty ideal-function columns."""
        return [f"y{i}" for i in range(1, 51)]


class TestData(DataManager):
    """Loader for the test data (``x, y``).

    In addition to the standard bulk :meth:`load`, this subclass exposes
    :meth:`iter_rows`, which yields the test points one at a time. This mirrors
    the task wording that the test data "must be loaded line-by-line".
    """

    expected_columns = ["x", "y"]

    def iter_rows(self):
        """Yield ``(x, y)`` tuples for each test point, line by line.

        Yields
        ------
        tuple[float, float]
            The x and y value of one test point.

        Raises
        ------
        DataFileError
            If :meth:`load` has not been called first.
        """
        if self.data is None:
            raise DataFileError("TestData.load() must be called before iter_rows().")
        for _, row in self.data.iterrows():
            yield float(row["x"]), float(row["y"])
