"""
database.py
===========

Database layer built on SQLAlchemy.

This module is responsible for everything related to persistence:

* It defines the declarative ORM models for the three tables required by the
  task brief (training data, ideal functions, and the test-data mapping).
* It provides a small :class:`DatabaseManager` helper that creates the SQLite
  file, writes Pandas data frames into it and reads them back.

The training-data and ideal-function tables are wide tables that are created
directly from Pandas data frames (``DataFrame.to_sql``) because their column
count is fixed by the data (5 and 51 columns respectively). The mapping table,
by contrast, is modelled explicitly with the ORM because the program inserts
into it row by row and benefits from named, typed columns.
"""

from __future__ import annotations

import pandas as pd
from sqlalchemy import Column, Float, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from exceptions import DataFileError

# Declarative base shared by all ORM models.
Base = declarative_base()


class TestMapping(Base):
    """ORM model for the test-data mapping table (Table 3 of the brief).

    Each row records a single test point that could be assigned to one of the
    four chosen ideal functions, together with the deviation of the mapping
    and the number of the ideal function it was mapped to.

    Attributes
    ----------
    id:
        Synthetic auto-increment primary key.
    x_test, y_test:
        The x and y coordinates of the original test point.
    delta_y:
        Absolute deviation between the test y-value and the value of the
        assigned ideal function at the same x.
    ideal_func:
        Name of the assigned ideal function (e.g. ``"y42"``).
    """

    __tablename__ = "test_mapping"

    id = Column(Integer, primary_key=True, autoincrement=True)
    x_test = Column("X (test func)", Float, nullable=False)
    y_test = Column("Y (test func)", Float, nullable=False)
    delta_y = Column("Delta Y (test func)", Float, nullable=False)
    ideal_func = Column("No. of ideal func", String, nullable=False)

    def __repr__(self) -> str:  # pragma: no cover - convenience only
        return (
            f"<TestMapping x={self.x_test} y={self.y_test} "
            f"delta={self.delta_y:.4f} func={self.ideal_func}>"
        )


class DatabaseManager:
    """Thin wrapper around a SQLAlchemy engine for this project.

    Parameters
    ----------
    db_path:
        Filesystem path of the SQLite database file to create or open.
        Defaults to ``"assignment.db"``.
    """

    def __init__(self, db_path: str = "assignment.db") -> None:
        self.db_path = db_path
        # ``future=True`` opts in to the SQLAlchemy 2.0-style API.
        self.engine = create_engine(f"sqlite:///{db_path}", future=True)
        self.Session = sessionmaker(bind=self.engine, future=True)
        # Create the ORM-managed tables (currently just ``test_mapping``).
        Base.metadata.create_all(self.engine)

    def write_dataframe(self, df: pd.DataFrame, table_name: str) -> None:
        """Persist a Pandas data frame as a database table.

        Parameters
        ----------
        df:
            The data frame to store.
        table_name:
            Target table name; an existing table is replaced.

        Raises
        ------
        DataFileError
            If the underlying ``to_sql`` call fails for any reason.
        """
        try:
            df.to_sql(table_name, self.engine, if_exists="replace", index=False)
        except Exception as exc:  # broad on purpose: re-raise as project error
            raise DataFileError(
                f"Could not write table '{table_name}': {exc}"
            ) from exc

    def read_table(self, table_name: str) -> pd.DataFrame:
        """Read a whole table back into a Pandas data frame.

        Parameters
        ----------
        table_name:
            Name of the table to read.

        Returns
        -------
        pandas.DataFrame
            The table contents.
        """
        return pd.read_sql_table(table_name, self.engine)

    def save_mappings(self, mappings: list[dict]) -> None:
        """Insert a list of mapping records into the ``test_mapping`` table.

        Parameters
        ----------
        mappings:
            A list of dictionaries, each with the keys ``x``, ``y``,
            ``delta_y`` and ``ideal_func``.
        """
        with self.Session() as session:
            for record in mappings:
                session.add(
                    TestMapping(
                        x_test=record["x"],
                        y_test=record["y"],
                        delta_y=record["delta_y"],
                        ideal_func=record["ideal_func"],
                    )
                )
            session.commit()
