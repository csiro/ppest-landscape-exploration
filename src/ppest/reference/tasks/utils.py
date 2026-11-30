"""Utility functions for task calculations.

This module contains shared mathematical operations used across different
modelling tasks, such as calculating log-ratios and preference indices.
"""

# Third party imports.
import numpy as np
import pandas as pd


def calculate_log_ratio(
    df: pd.DataFrame,
    numerator: str,
    denominator: str,
) -> pd.Series:
    """Calculates the natural logarithm of the ratio of two columns.

    This function computes `log(numerator / denominator)` for rows where both
    values are finite. Entries with non-finite inputs are returned as
    `NaN`. Note that non-positive results from the ratio calculation may still
    result in non-finite values (e.g., `-inf`).

    Args:
        df: The `DataFrame` containing the data.
        numerator: The name of the column to be used as the numerator.
        denominator: The name of the column to be used as the denominator.

    Returns:
        A `Series` containing the calculated log-ratios.
    """

    # Create a boolean index for rows where the calculation is valid.
    valid_idx = np.isfinite(df[numerator]) & np.isfinite(df[denominator])

    log_ratio = pd.Series(np.nan, index=df.index)
    log_ratio[valid_idx] = np.log(
        df.loc[valid_idx, numerator] / df.loc[valid_idx, denominator]
    )

    return log_ratio


def calculate_preference_index(
    df: pd.DataFrame,
    s1_col: str,
    s2_col: str,
    epsilon: float = 1e-9,
) -> pd.Series:
    """Calculates a normalised preference index for two substrates.

    The index is calculated as `s1 / (s1 + s2 + epsilon)`, resulting in a value
    between 0 and 1. A value of 0.5 indicates neutral preference.

    Args:
        df: The `DataFrame` containing substrate activities.
        s1_col: The name of the column for substrate 1 activity.
        s2_col: The name of the column for substrate 2 activity.
        epsilon: A small constant used to prevent division by zero.

    Returns:
        A `Series` containing the calculated preference index.
    """

    # Create a boolean index for rows where the calculation is valid.
    valid_idx = np.isfinite(df[s1_col]) & np.isfinite(df[s2_col])

    # Perform calculation only for the valid rows.
    s1 = df.loc[valid_idx, s1_col]
    s2 = df.loc[valid_idx, s2_col]
    preference_index = pd.Series(np.nan, index=df.index)
    preference_index.loc[valid_idx] = s1 / (s1 + s2 + epsilon)

    return preference_index
