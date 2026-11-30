# Standard library imports.
import enum
import typing as T

# Third party imports.
import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.stats


class PredictionOrder(enum.Enum):
    """Enum for specifying whether lower/higher prediction values are better."""

    LOW_IS_BETTER = enum.auto()
    HIGH_IS_BETTER = enum.auto()


def compute_ranks(
    a: npt.ArrayLike,
    ascending: bool = True,
    method: T.Literal["average", "min", "max", "dense", "ordinal"] = "max",
    dtype: type[int] | type[float] = int,
) -> np.ndarray:
    """Compute numeric ranks for a sequence of values.

    Uses `scipy.stats.rankdata` to assign ranks from 1 to N. By default, tied
    values receive the maximum rank they occupy (`method="max"`). If `ascending`
    is `False`, values are negated so that the largest value receives rank 1.

    Args:
        a: An array or sequence of values to rank.
        ascending: If `True`, smaller values receive rank 1; if `False`, larger
            values receive rank 1.
        method: The method used to assign ranks to tied elements (see
            `scipy.stats.rankdata` documentation for details).
        dtype: Data type of the returned ranks (e.g., `int` or `float`).

    Returns:
        An ndarray of ranks with the same length as `a`, ranging from 1 up to
        len(a). The values will be monotonically increasing when sorted.

    """

    # Calculate rank of sequences.
    #
    # NOTE: Use "max" ordering so that all sequences with zero activity get
    #       the worst ranking.
    #
    a_arr = np.asarray(a)
    ranks = scipy.stats.rankdata(
        a_arr if ascending else -a_arr,
        method=method,
        nan_policy="raise",
    ).astype(dtype)

    # Test ranks are behaving rationally.
    test = pd.Series(ranks, copy=True)
    test = test.sort_values(
        ascending=True,
        ignore_index=True,
    )
    assert test.min() == 1, test.min()
    assert test.max() == len(test), test.max()
    assert test.is_monotonic_increasing

    if dtype is int:
        assert set(test).issubset(set(np.arange(len(test)) + 1))

    return ranks


def calculate_aggregate_rank(ranks: pd.DataFrame) -> pd.Series:
    """Aggregate multiple ranks into a single consensus using the geometric mean.

    Each input rank column is first normalised to the range (0, 1). The
    consensus is then computed as the geometric mean of these normalised
    ranks.

    Args:
        ranks: A DataFrame where each column represents a different rank
            ordering of items. Each row corresponds to a single item across all
            rank orderings (columns).

    Returns:
        A 1D Series of normalised aggregated scores for each item.

    Raises:
        TypeError: If `ranks` is not a pandas DataFrame.
        ValueError: If `ranks` contains non-numeric data, is empty, or contains
            non-finite values (NaN/Inf).
    """

    if not isinstance(ranks, pd.DataFrame):
        raise TypeError("The input `ranks` must be a pandas DataFrame.")

    if not all(np.issubdtype(dt, np.number) for dt in ranks.dtypes):
        raise ValueError("All columns in the input `ranks` must be numeric.")

    if ranks.shape[0] == 0 or ranks.shape[1] == 0:
        msg = "The input `ranks` must have at least one row and one column."
        raise ValueError(msg)

    if not np.isfinite(ranks.to_numpy()).all():
        raise ValueError("The input `ranks` contains non-finite data.")

    # Normalise ranks to (0, 1).
    ranks = ranks - ranks.min(axis=0) + 1
    ranks = ranks / (ranks.max(axis=0) + 1)

    # Calculate geometric mean.
    consensus = np.exp(np.log(ranks).mean(axis=1))

    assert consensus.shape[0] == ranks.shape[0], \
        "Mismatch in number of rows after aggregation."

    assert ((consensus > 0) & (consensus < 1)).all(), \
        "Aggregated rank must be strictly between 0 and 1."

    assert np.isfinite(consensus.to_numpy()).all(), \
        "Expected all aggregate rank values to be finite."

    return consensus
