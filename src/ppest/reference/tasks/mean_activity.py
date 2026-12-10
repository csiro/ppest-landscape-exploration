"""Functions for calculating and exporting the mean activity modelling task.

This module provides the logic to derive the "mean activity" target from
experimental assay results. This task represents the general catalytic power of
an enzyme by averaging its performance across multiple substrates.
"""

# Standard library imports.
import pathlib
import textwrap
import typing as T

# Third party imports.
import pandas as pd

# Local application/library specific imports.
from ..utils import _format_paragraph, export_dataframe


def calculate_mean_activity(
    df: pd.DataFrame,
    min_activity_acetate: T.Optional[float] = None,
    min_activity_butyrate: T.Optional[float] = None,
    min_activity_octanoate: T.Optional[float] = None,
) -> pd.DataFrame:
    """Calculates the mean activity from collated assay data.

    The mean activity is defined as the average reaction velocity across
    acetate, butyrate, and octanoate substrates. Optional clipping can be
    applied to each substrate to handle baseline noise or detection limits.

    Args:
        df: The `pd.DataFrame` containing collated assay results. Must include
            `accession`, `acetate`, `butyrate`, and `octanoate` columns.
        min_activity_acetate: The minimum acetate activity value. Values below
            this threshold are clipped.
        min_activity_butyrate: The minimum butyrate activity value. Values below
            this threshold are clipped.
        min_activity_octanoate: The minimum octanoate activity value. Values
            below this threshold are clipped.

    Returns:
        A `pd.DataFrame` containing the accession, clipped substrate activities,
        and the final calculated mean.

    Raises:
        AssertionError: If the input `pd.DataFrame` is missing required columns.
    """

    cols = ["accession", "acetate", "butyrate", "octanoate"]
    assert set(cols).issubset((df.columns))

    overall_activity = df.copy()

    if min_activity_acetate is not None:
        overall_activity["acetate"] = overall_activity["acetate"].clip(
            lower=min_activity_acetate
        )

    if min_activity_butyrate is not None:
        overall_activity["butyrate"] = overall_activity["butyrate"].clip(
            lower=min_activity_butyrate
        )

    if min_activity_octanoate is not None:
        overall_activity["octanoate"] = overall_activity["octanoate"].clip(
            lower=min_activity_octanoate
        )

    # Calculate mean (all values must be finite).
    assay_keys = ["acetate", "butyrate", "octanoate"]
    overall_activity["mean"] = overall_activity[assay_keys].mean(
        axis=1, skipna=True
    )

    cols = ["accession", "acetate", "butyrate", "octanoate", "mean"]
    return overall_activity[cols]


def _generate_mean_activity_header(
    min_activity_acetate: T.Optional[float] = None,
    min_activity_butyrate: T.Optional[float] = None,
    min_activity_octanoate: T.Optional[float] = None,
) -> str:
    """Generates a formatted CSV header block for the mean activity task.

    The header includes a title, a description of the calculation method,
    detailed information about any clipping thresholds applied to the
    substrates, and column definitions.

    Args:
        min_activity_acetate: The threshold used for clipping acetate activity.
        min_activity_butyrate: The threshold used for clipping butyrate
            activity.
        min_activity_octanoate: The threshold used for clipping octanoate
            activity.

    Returns:
        A formatted string containing the CSV comment header.
    """

    title = "Mean activity for the PpEST-like clade of SGNH-hydrolases."

    description = _format_paragraph(
        """\
        This file defines the mean activity modelling task for the
        PpEST-like clade of SGNH-hydrolases. It derives a target score
        (mean) from the underlying experimental measurements. Activity is
        calculated as the absolute average of replicate mean enzyme activity
        across three pNP-ester substrates (pNP-acetate, pNP-butyrate, and
        pNP-octanoate).
        """
    )

    min_activities = [
        min_activity_acetate,
        min_activity_butyrate,
        min_activity_octanoate,
    ]
    specified_vals = [v for v in min_activities if v is not None]

    # Check if all thresholds are set and are identical.
    if len(specified_vals) == 3 and all(
            v == specified_vals[0] for v in specified_vals
    ):
        description += "\n#\n" + _format_paragraph(
            """\
            Replicate mean enzyme activity values below {min_activity}
            (mOD/min) are clipped to this threshold before averaging.
            """.format(min_activity=specified_vals[0])
        )

    # Document individual thresholds if they differ or only some are set.
    elif specified_vals:

        description += "\n#\n" + _format_paragraph(
            "Replicate mean enzyme activity values are clipped to the "
            "following minimum thresholds before averaging:"
        )
        description += "\n#"
        if min_activity_acetate is not None:
            description += "\n#"
            description += f"     acetate:   {min_activity_acetate} (mOD/min)."

        if min_activity_butyrate is not None:
            description += "\n#"
            description += f"     butyrate:  {min_activity_butyrate} (mOD/min)."

        if min_activity_octanoate is not None:
            description += "\n#"
            description += f"     octanoate: {min_activity_octanoate} (mOD/min)."

    header = r"""
    # {title}
    #
    {description}
    #
    # Column description:
    #
    #     accession: NCBI accession number (e.g., 'WP_003460012.1').
    #
    #     acetate:   Replicate mean MaxV for the pNP-acetate assay (mOD/min).
    #
    #     butyrate:  Replicate mean MaxV for the pNP-butyrate assay (mOD/min).
    #
    #     octanoate: Replicate mean MaxV for the pNP-octanoate assay (mOD/min).
    #
    #     mean:      Average of the three individual substrate mean MaxV values
    #                (mOD/min).
    #
    """
    header = textwrap.dedent(header[1:]).format(
        title=title,
        description=description,
    )

    return header


def mean_activity_to_csv(
    target: str | pathlib.Path,
    df: pd.DataFrame,
    min_activity_acetate: T.Optional[float] = None,
    min_activity_butyrate: T.Optional[float] = None,
    min_activity_octanoate: T.Optional[float] = None,
) -> None:
    """Exports the mean activity task data to a CSV file.

    This function generates a descriptive header block based on the provided
    clipping thresholds and writes the task results to the target path.

    Args:
        target: The file path where the CSV will be saved.
        df: The `pd.DataFrame` containing the calculated task results.
        min_activity_acetate: The threshold used for clipping acetate activity.
        min_activity_butyrate: The threshold used for clipping butyrate
            activity.
        min_activity_octanoate: The threshold used for clipping octanoate
            activity.

    Raises:
        IOError: If the parent directory of `target` does not exist.
        TypeError: If any input is an invalid type.
    """

    header = _generate_mean_activity_header(
        min_activity_acetate=min_activity_acetate,
        min_activity_butyrate=min_activity_butyrate,
        min_activity_octanoate=min_activity_octanoate,
    )
    export_dataframe(target, header, df)
