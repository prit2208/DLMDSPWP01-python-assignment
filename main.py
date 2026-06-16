"""
main.py
=======

Entry point that orchestrates the full workflow of the assignment.

The :func:`run` function wires the components together:

1. Load the training data, ideal functions and test data (with validation).
2. Persist the training data and ideal functions into a SQLite database.
3. Select the four best-fitting ideal functions by least squares.
4. Map the test data line by line, applying the ``sqrt(2)`` criterion.
5. Save the resulting mappings into the database.
6. Visualize everything with Bokeh.

The module also demonstrates combined standard and user-defined exception
handling: project errors are caught via the common :class:`AssignmentError`
base class, while unexpected standard errors are reported separately.
"""

from __future__ import annotations

import logging

from analysis import FunctionSelector, TestMapper
from data_handler import IdealFunctions, TestData, TrainingData
from database import DatabaseManager
from exceptions import AssignmentError
from visualization import Visualizer

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def run(
    train_path: str = "datasets/train.csv",
    ideal_path: str = "datasets/ideal.csv",
    test_path: str = "datasets/test.csv",
    db_path: str = "assignment.db",
    html_path: str = "visualization.html",
) -> dict:
    """Execute the complete analysis pipeline.

    Parameters
    ----------
    train_path, ideal_path, test_path:
        Paths to the three input CSV files.
    db_path:
        Path of the SQLite database to create.
    html_path:
        Path of the Bokeh HTML output.

    Returns
    -------
    dict
        A small summary dictionary with the chosen functions and counts,
        handy for testing and for the report.
    """
    # --- 1. Load and validate the input data ------------------------------
    training = TrainingData(train_path)
    ideal = IdealFunctions(ideal_path)
    test = TestData(test_path)

    training_df = training.load()
    ideal_df = ideal.load()
    test.load()
    logger.info("Loaded training %s, ideal %s, test %s",
                training_df.shape, ideal_df.shape, test.data.shape)

    # --- 2. Persist training data and ideal functions ---------------------
    db = DatabaseManager(db_path)
    db.write_dataframe(training_df, "training_data")
    db.write_dataframe(ideal_df, "ideal_functions")
    logger.info("Stored training data and ideal functions in %s", db_path)

    # --- 3. Least-squares selection of four ideal functions ---------------
    selector = FunctionSelector(training_df, ideal_df)
    best_fit = selector.select()
    logger.info("Chosen ideal functions: %s", best_fit)

    # --- 4. Map the test data line by line --------------------------------
    mapper = TestMapper(ideal_df, best_fit, selector.max_deviation)
    unassigned_points: list[tuple[float, float]] = []
    mapped: list[dict] = []
    for x, y in test.iter_rows():
        record = mapper.map_point(x, y)
        if record is None:
            unassigned_points.append((x, y))
        else:
            mapped.append(record)
    logger.info("Mapped %d test points, %d unassigned",
                len(mapped), len(unassigned_points))

    # --- 5. Save mappings into the database -------------------------------
    db.save_mappings(mapped)

    # --- 6. Visualize -----------------------------------------------------
    viz = Visualizer(html_path)
    fig1 = viz.plot_training_vs_ideal(training_df, ideal_df, best_fit)
    fig2 = viz.plot_test_mapping(ideal_df, best_fit, mapped, unassigned_points)
    viz.render([fig1, fig2])
    logger.info("Wrote visualization to %s", html_path)

    return {
        "best_fit": best_fit,
        "max_deviation": selector.max_deviation,
        "thresholds": mapper.thresholds,
        "n_mapped": len(mapped),
        "n_unassigned": len(unassigned_points),
    }


def main() -> None:
    """Command-line entry point with top-level exception handling."""
    try:
        summary = run()
        print("\n=== Summary ===")
        for train_col, ideal_col in summary["best_fit"].items():
            print(
                f"{train_col} -> {ideal_col} "
                f"(max train deviation {summary['max_deviation'][train_col]:.4f}, "
                f"threshold {summary['thresholds'][ideal_col]:.4f})"
            )
        print(f"Mapped test points : {summary['n_mapped']}")
        print(f"Unassigned points  : {summary['n_unassigned']}")
    except AssignmentError as err:
        logger.error("Pipeline aborted (project error): %s", err)
    except Exception as err:  # pragma: no cover - defensive catch-all
        logger.exception("Unexpected error: %s", err)


if __name__ == "__main__":
    main()
