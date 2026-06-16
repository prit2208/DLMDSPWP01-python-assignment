"""
visualization.py
================

Visualization layer built on Bokeh.

The :class:`Visualizer` produces two complementary views:

* :meth:`plot_training_vs_ideal` overlays each training function with the
  ideal function chosen for it, so the quality of the least-squares fit can be
  judged visually.
* :meth:`plot_test_mapping` shows the chosen ideal functions together with the
  test points, coloured by the ideal function they were mapped to and sized by
  their deviation, with unassigned points shown separately.

All figures are written to a single self-contained HTML file.
"""

from __future__ import annotations

import pandas as pd
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, HoverTool
from bokeh.palettes import Category10
from bokeh.plotting import figure, output_file, save
from bokeh.resources import INLINE


class Visualizer:
    """Create Bokeh figures for the assignment.

    Parameters
    ----------
    output_path:
        Path of the HTML file the figures are written to.
    """

    def __init__(self, output_path: str = "visualization.html") -> None:
        self.output_path = output_path
        self.palette = Category10[10]

    def plot_training_vs_ideal(
        self,
        training_df: pd.DataFrame,
        ideal_df: pd.DataFrame,
        best_fit: dict[str, str],
    ):
        """Build the training-vs-ideal overlay figure.

        Parameters
        ----------
        training_df, ideal_df:
            The training and ideal data frames.
        best_fit:
            Mapping ``training_col -> ideal_col``.

        Returns
        -------
        bokeh.plotting.figure
            The assembled figure.
        """
        fig = figure(
            title="Training functions and their chosen ideal functions",
            x_axis_label="x",
            y_axis_label="y",
            width=900,
            height=450,
        )
        for i, (train_col, ideal_col) in enumerate(best_fit.items()):
            colour = self.palette[i]
            fig.scatter(
                training_df["x"],
                training_df[train_col],
                size=4,
                color=colour,
                alpha=0.4,
                legend_label=f"train {train_col}",
            )
            fig.line(
                ideal_df["x"],
                ideal_df[ideal_col],
                line_width=2,
                color=colour,
                legend_label=f"ideal {ideal_col}",
            )
        fig.legend.location = "top_left"
        fig.legend.click_policy = "hide"
        return fig

    def plot_test_mapping(
        self,
        ideal_df: pd.DataFrame,
        best_fit: dict[str, str],
        mapped: list[dict],
        unassigned_points: list[tuple[float, float]],
    ):
        """Build the test-mapping figure.

        Parameters
        ----------
        ideal_df:
            The ideal-function data frame.
        best_fit:
            Mapping ``training_col -> ideal_col``.
        mapped:
            List of successful mapping records.
        unassigned_points:
            List of ``(x, y)`` tuples that could not be mapped.

        Returns
        -------
        bokeh.plotting.figure
            The assembled figure.
        """
        fig = figure(
            title="Test points mapped to the chosen ideal functions",
            x_axis_label="x",
            y_axis_label="y",
            width=900,
            height=450,
        )
        chosen_cols = list(best_fit.values())
        colour_for = {col: self.palette[i] for i, col in enumerate(chosen_cols)}

        # Draw the four chosen ideal functions as reference lines.
        for ideal_col in chosen_cols:
            fig.line(
                ideal_df["x"],
                ideal_df[ideal_col],
                line_width=1.5,
                color=colour_for[ideal_col],
                alpha=0.6,
                legend_label=f"ideal {ideal_col}",
            )

        # Plot the mapped test points, coloured by assigned function.
        if mapped:
            mdf = pd.DataFrame(mapped)
            source = ColumnDataSource(
                dict(
                    x=mdf["x"],
                    y=mdf["y"],
                    delta=mdf["delta_y"],
                    func=mdf["ideal_func"],
                    colour=[colour_for[c] for c in mdf["ideal_func"]],
                )
            )
            renderer = fig.scatter(
                "x",
                "y",
                size=9,
                color="colour",
                marker="circle",
                source=source,
                legend_label="mapped test points",
            )
            fig.add_tools(
                HoverTool(
                    renderers=[renderer],
                    tooltips=[
                        ("x", "@x"),
                        ("y", "@y"),
                        ("ideal", "@func"),
                        ("deviation", "@delta{0.0000}"),
                    ],
                )
            )

        # Plot the unassigned points as black crosses.
        if unassigned_points:
            ux = [p[0] for p in unassigned_points]
            uy = [p[1] for p in unassigned_points]
            fig.scatter(
                ux, uy, size=9, color="black", marker="x",
                legend_label="unassigned",
            )

        fig.legend.location = "top_left"
        fig.legend.click_policy = "hide"
        return fig

    def render(self, figures: list) -> str:
        """Write the given figures into one HTML file.

        Parameters
        ----------
        figures:
            List of Bokeh figures to stack vertically.

        Returns
        -------
        str
            The path of the written HTML file.
        """
        output_file(self.output_path, title="DLMDSPWP01 visualizations")
        # ``INLINE`` embeds BokehJS directly into the HTML file so that the
        # output is fully self-contained and opens correctly without an
        # internet connection (no external CDN is required).
        save(column(*figures), resources=INLINE)
        return self.output_path
