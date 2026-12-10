"""Functions for calculating and exporting the octanoate preference task.

This module provides the logic to derive the "octanoate preference" target from
experimental assay results. This task quantifies the substrate specificity of an
enzyme by comparing its activity on long-chain (octanoate) versus short-chain
(acetate) substrates.
"""

# Standard library imports.
import pathlib
import textwrap
import typing as T

# Third party imports.
import pandas as pd

# Local application/library specific imports.
from .utils import calculate_log_ratio
from ..utils import _format_paragraph, export_dataframe


def calculate_octanoate_preference(
    df: pd.DataFrame,
    min_activity_acetate: T.Optional[float] = None,
    min_activity_octanoate: T.Optional[float] = None,
) -> pd.DataFrame:
    """Calculates octanoate preference from collated assay data.

    Octanoate preference is defined as the natural log-ratio of activity on
    octanoate versus activity on acetate. Optional clipping can be applied to
    both conditions to handle baseline noise or detection limits.

    Args:
        df: The `pd.DataFrame` containing collated assay results. Must include
            `accession`, `acetate`, and `octanoate` columns.
        min_activity_acetate: The minimum acetate activity value. Values below
            this threshold are clipped.
        min_activity_octanoate: The minimum octanoate activity value. Values
            below this threshold are clipped.

    Returns:
        A `pd.DataFrame` containing the accession, clipped substrate activities,
        and the final calculated log-ratio.

    Raises:
        AssertionError: If the input `pd.DataFrame` is missing required columns.
    """

    cols = ["accession", "acetate", "octanoate"]
    assert set(cols).issubset((df.columns))

    octanoate_preference = df.copy()

    if min_activity_acetate is not None:
        octanoate_preference["acetate"] = \
            octanoate_preference["acetate"].clip(
                lower=min_activity_acetate,
            )

    if min_activity_octanoate is not None:
        octanoate_preference["octanoate"] = \
            octanoate_preference["octanoate"].clip(
                lower=min_activity_octanoate,
            )

    octanoate_preference["log_ratio"] = calculate_log_ratio(
        df=octanoate_preference,
        numerator="octanoate",
        denominator="acetate",
    )

    cols = ["accession", "acetate", "octanoate", "log_ratio"]
    return octanoate_preference[cols]


def _generate_octanoate_preference_header(
    min_activity_acetate: T.Optional[float] = None,
    min_activity_octanoate: T.Optional[float] = None,
) -> str:
    """Generates a formatted CSV header block for the octanoate preference task.

    The header includes a title, a description of the calculation method,
    detailed information about any clipping thresholds applied to the
    substrates, and column definitions.

    Args:
        min_activity_acetate: The threshold used for clipping acetate activity.
        min_activity_octanoate: The threshold used for clipping octanoate
            activity.

    Returns:
        A formatted string containing the CSV comment header.
    """

    title = (
        "Octanoate preference for the PpEST-like clade of SGNH-hydrolases."
    )

    description = _format_paragraph(
        """\
        This file defines the octanoate preference modelling task for the
        PpEST-like clade of SGNH-hydrolases. It derives a target score
        (log-ratio) from the underlying experimental measurements.
        Preference is calculated as the natural log-ratio of replicate mean
        enzyme activity on pNP-octanoate (long-chain) versus activity on
        pNP-acetate (short-chain). A higher value indicates a stronger
        preference for the long-chain substrate.
        """
    )

    min_activities = [
        min_activity_acetate,
        min_activity_octanoate,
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
        if min_activity_acetate is not None:
            description += "\n#"
            description += f"     acetate:    {min_activity_acetate} (mOD/min)."
        if min_activity_octanoate is not None:
            description += "\n#"
            description += f"     octanoate:  {min_activity_octanoate} (mOD/min)."

    header = r"""
    # {title}
    #
    {description}
    #
    # Column description:
    #
    #     accession: NCBI accession number (e.g., 'WP_003460012.1').
    #
    #     acetate:   Replicate mean MaxV for the short-chain pNP-acetate assay
    #                (mOD/min).
    #
    #     octanoate: Replicate mean MaxV for the long-chain pNP-octanoate assay
    #                (mOD/min).
    #
    #     log_ratio: Natural logarithm of (octanoate / acetate).
    #
    """
    header = textwrap.dedent(header[1:]).format(
        title=title,
        description=description,
    )

    return header


def octanoate_preference_to_csv(
    target: str | pathlib.Path,
    df: pd.DataFrame,
    min_activity_acetate: T.Optional[float] = None,
    min_activity_octanoate: T.Optional[float] = None,
) -> None:
    """Exports the octanoate preference task data to a CSV file.

    This function generates a descriptive header block based on the provided
    clipping thresholds and writes the task results to the target path.

    Args:
        target: The file path where the CSV will be saved.
        df: The `pd.DataFrame` containing the calculated task results.
        min_activity_acetate: The threshold used for clipping acetate activity.
        min_activity_octanoate: The threshold used for clipping octanoate
            activity.

    Raises:
        IOError: If the parent directory of `target` does not exist.
        TypeError: If any input is an invalid type.
    """

    header = _generate_octanoate_preference_header(
        min_activity_acetate=min_activity_acetate,
        min_activity_octanoate=min_activity_octanoate,
    )
    export_dataframe(target, header, df)
