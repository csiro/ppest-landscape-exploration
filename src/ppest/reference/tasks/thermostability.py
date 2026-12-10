"""Functions for calculating and exporting the thermostability modelling task.

This module provides the logic to derive the "thermostability" target from
experimental assay results. This task quantifies the retention of enzyme
activity after exposure to high temperatures (90 °C).
"""

# Standard library imports.
import pathlib
import textwrap
import typing as T

# Third party imports.
import pandas as pd

# Local application/library specific imports.
from ..utils import _format_paragraph, export_dataframe
from .utils import calculate_log_ratio


def calculate_thermostability(
    df: pd.DataFrame,
    min_activity_butyrate: T.Optional[float] = None,
    min_activity_butyrate_90: T.Optional[float] = None,
) -> pd.DataFrame:
    """Calculates thermostability from collated assay data.

    Thermostability is defined as the natural log-ratio of activity on
    butyrate after 90 °C incubation versus activity at room temperature.
    Optional clipping can be applied to both conditions to handle baseline
    noise.

    Args:
        df: The `pd.DataFrame` containing collated assay results. Must include
            `accession`, `butyrate`, and `butyrate_90c` columns.
        min_activity_butyrate: The minimum butyrate activity value. Values below
            this threshold are clipped.
        min_activity_butyrate_90: The minimum butyrate activity value at 90
            °C. Values below this threshold are clipped.

    Returns:
        A `pd.DataFrame` containing the accession, clipped substrate activities,
        and the final calculated log-ratio.

    Raises:
        AssertionError: If the input `pd.DataFrame` is missing required columns.
    """

    cols = ["accession", "butyrate", "butyrate_90c"]
    assert set(cols).issubset((df.columns))

    thermostability = df.copy()

    if min_activity_butyrate is not None:
        thermostability["butyrate"] = \
            thermostability["butyrate"].clip(
                lower=min_activity_butyrate,
            )

    if min_activity_butyrate_90 is not None:
        thermostability["butyrate_90c"] = \
            thermostability["butyrate_90c"].clip(
                lower=min_activity_butyrate_90,
            )

    thermostability["log_ratio"] = calculate_log_ratio(
        df=thermostability,
        numerator="butyrate_90c",
        denominator="butyrate",
    )

    cols = ["accession", "butyrate", "butyrate_90c", "log_ratio"]
    return thermostability[cols]


def _generate_thermostability_header(
    min_activity_butyrate: T.Optional[float] = None,
    min_activity_butyrate_90: T.Optional[float] = None,
) -> str:
    """Generates a formatted CSV header block for the thermostability task.

    The header includes a title, a description of the task methodology
    (including any clipping thresholds applied), and detailed column
    descriptions.

    Args:
        min_activity_butyrate: The threshold used for clipping butyrate
            activity.
        min_activity_butyrate_90: The threshold used for clipping butyrate
            activity at 90 °C.

    Returns:
        A formatted string containing the CSV comment header.
    """

    title = "Thermostability for the PpEST-like clade of SGNH-hydrolases."

    description = _format_paragraph(
        """\
        This file defines the thermostability modelling task for the
        PpEST-like clade of SGNH-hydrolases. It derives a target score
        (log-ratio) from the underlying experimental measurements.
        Thermostability is calculated as the natural log-ratio of replicate
        mean enzyme activity on pNP-butyrate after a 10-minute incubation at
        90 °C ('hot') versus activity at room temperature ('control'). A
        higher value indicates greater retention of activity at high
        temperatures.
        """
    )

    min_activities = [
        min_activity_butyrate,
        min_activity_butyrate_90,
    ]
    specified_vals = [v for v in min_activities if v is not None]

    # Check if all thresholds are set and are identical.
    if len(specified_vals) == 2 and all(
        v == specified_vals[0] for v in specified_vals
    ):
        description += "\n#\n" + _format_paragraph(
            """\
            Replicate mean enzyme activity values below {min_activity}
            (mOD/min) are clipped to this threshold before calculating the
            log-ratio.
            """.format(min_activity=specified_vals[0])
        )

    # Document individual thresholds if they differ or only some are set.
    elif specified_vals:

        description += "\n#\n" + _format_paragraph(
            "Replicate mean enzyme activity values are clipped to the "
            "following minimum thresholds before calculating the log ratio:"
        )
        description += "\n#"
        if min_activity_butyrate is not None:
            description += "\n#"
            description += f"     butyrate:  {min_activity_butyrate} (mOD/min)."
        if min_activity_butyrate_90 is not None:
            description += "\n#"
            description += f"     butyrate_90:  {min_activity_butyrate_90} (mOD/min)."

    header = r"""
    # {title}
    #
    {description}
    #
    # Column description:
    #
    #     accession:    NCBI accession number (e.g., 'WP_003460012.1').
    #
    #     butyrate:     Replicate mean MaxV for the control pNP-butyrate assay
    #                   (mOD/min).
    #
    #     butyrate_90c: Replicate mean MaxV for the pNP-butyrate assay after
    #                   10-minute incubation at 90 °C (mOD/min).
    #
    #     log_ratio:    Natural logarithm of (butyrate_90c / butyrate).
    #
    """
    header = textwrap.dedent(header[1:]).format(
        title=title,
        description=description,
    )

    return header


def thermostability_to_csv(
    target: str | pathlib.Path,
    df: pd.DataFrame,
    min_activity_butyrate: T.Optional[float] = None,
    min_activity_butyrate_90: T.Optional[float] = None,
) -> None:
    """Exports the thermostability task data to a CSV file.

    This function generates a descriptive header block based on the provided
    clipping thresholds and writes the task results to the target path.

    Args:
        target: The file path where the CSV will be saved.
        df: The `pd.DataFrame` containing the calculated task results.
        min_activity_butyrate: The threshold used for clipping butyrate
            activity.
        min_activity_butyrate_90: The threshold used for clipping butyrate
            activity at 90 °C.

    Raises:
        IOError: If the parent directory of `target` does not exist.
        TypeError: If any input is an invalid type.
    """

    header = _generate_thermostability_header(
        min_activity_butyrate=min_activity_butyrate,
        min_activity_butyrate_90=min_activity_butyrate_90,
    )
    export_dataframe(target, header, df)
