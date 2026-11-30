import typing as T
import warnings

import numpy as np
import pandas as pd

import scipy.stats
import scipy.stats.contingency


def distribution_test(
    original: np.typing.ArrayLike,
    new: np.typing.ArrayLike,
) -> dict[str, float]:
    """Perform a one-sided Mann-Whitney U test for stochastic dominance.

    This function tests whether a 'new' cohort has an overall distribution that
    is stochastically greater than an 'original' baseline cohort.

    Args:
        original: Baseline data. NaN/inf values are removed.
        new: New data. NaN/inf values are removed.

    Returns:
        A dictionary with:
            - "original_median": Median value of the baseline data.
            - "new_median": Median value of the new data.
            - "median_diff": Difference in medians (new - original).
            - "p_mw": One-sided p-value from Mann-Whitney U test (new > original).

    Raises:
        ValueError: If no finite values remain in one or both samples.
    """
    x1 = np.asarray(original, dtype=float)
    x2 = np.asarray(new, dtype=float)
    x1 = x1[np.isfinite(x1)]
    x2 = x2[np.isfinite(x2)]

    if x1.size == 0 or x2.size == 0:
        raise ValueError("No finite values in one or both samples.")

    res = scipy.stats.mannwhitneyu(x2, x1, alternative="greater")

    return {
        "original_median": float(np.median(x1)),
        "new_median": float(np.median(x2)),
        "median_diff": float(np.median(x2) - np.median(x1)),
        "p_mw": float(res.pvalue),
    }


def distribution_table(
    original: np.typing.ArrayLike,
    new: np.typing.ArrayLike,
    random: np.typing.ArrayLike,
    pretrained: np.typing.ArrayLike,
    cnn: np.typing.ArrayLike,
    cnn_ensemble: np.typing.ArrayLike,
) -> pd.DataFrame:
    """Collate distribution statistics for all experimental selection methods.

    This function compares multiple model-guided selection strategies against a
    baseline cohort ('original'). It calculates the median difference and
    Mann-Whitney U test p-values for each strategy. The results are aggregated
    into a single summary DataFrame.

    Args:
        original: Baseline cohort data (e.g., 'Original 1500').
        new: The complete second cohort (e.g., 'New 230').
        random: Variants selected by stratified random sampling.
        pretrained: Variants selected by zero-shot pre-trained models.
        cnn: Variants selected by a single supervised CNN (HEV).
        cnn_ensemble: Variants selected by an ensemble of supervised CNNs (UCB).

    Returns:
        A summary table where each row represents a dataset or selection
        method. Columns include "Dataset", "Median", "Median diff", and "p
        (Mann-Whitney)".
    """

    # Map the raw distribution test results into a standard table row.
    def dist_to_table_row(name, d):
        return {
            "Dataset": name,
            "Median": d["new_median"],
            "Median diff": d["median_diff"],
            "p (Mann-Whitney)": d["p_mw"],
        }

    # Calculate baseline stats to get the original median
    baseline_stats = distribution_test(original, new)

    dist_data = [
        {
            "Dataset": "Original 1500",
            "Median": baseline_stats["original_median"],
            "Median diff": "-",
            "p (Mann-Whitney)": "-",
        },
        dist_to_table_row(
            "New 230",
            distribution_test(original, new),
        ),
        dist_to_table_row(
            "Random",
            distribution_test(original, random),
        ),
        dist_to_table_row(
            "Pre-trained model",
            distribution_test(original, pretrained),
        ),
        dist_to_table_row(
            "CNN-HEV",
            distribution_test(original, cnn),
        ),
        dist_to_table_row(
            "CNN-UCB",
            distribution_test(original, cnn_ensemble),
        ),
    ]

    return pd.DataFrame(dist_data)


def enrichment_test(
    original: np.typing.ArrayLike,
    new: np.typing.ArrayLike,
    *,
    tau_percentile: float = 90,
) -> dict[str, T.Any]:
    """Perform a one-sided Fisher's Exact Test to test for enrichment.

    This function calculates whether a 'new' cohort has a significantly higher
    proportion of high-performing variants ('hits') compared to an 'original'
    baseline cohort. A 'hit' is defined as any value greater than or equal to
    the tau-th percentile of the original distribution (e.g., the top 10% if
    tau_percentile=90).

    Args:
        original: Baseline data used to define the hit threshold. NaN/inf
            values are removed.
        new: New data to test for enrichment. NaN/inf values are removed.
        tau_percentile: Percentile of original baseline data to define the hit
            threshold (e.g., 90 = top 10%).

    Returns:
        A dictionary with:
            - "tau": The numerical hit threshold (float).
            - "original": A dict containing "hits", "total", and "hit_rate"
              for the baseline.
            - "new": A dict containing "hits", "total", and "hit_rate"
              for the new data.
            - "EF": Enrichment Factor (hit_rate_new / hit_rate_orig).
            - "EF_CI95": Tuple (lo, hi) for the 95% confidence interval of EF.
            - "p_fisher": One-sided p-value from Fisher's exact test (new > original).

    Raises:
        ValueError: If no finite values remain in one or both samples.
    """

    # Drop non-finite values.
    x1 = np.asarray(original, dtype=float)
    x2 = np.asarray(new, dtype=float)
    x1 = x1[np.isfinite(x1)]
    x2 = x2[np.isfinite(x2)]

    if x1.size == 0 or x2.size == 0:
        raise ValueError("No finite values in one or both samples.")

    n_orig = int(x1.size)
    n_new  = int(x2.size)

    # Calculate hit threshold.
    assert 0 <= tau_percentile <= 100
    tau = float(np.percentile(x1, tau_percentile))

    # Count hits in each group.
    hits_orig = int(np.sum(x1 >= tau))
    hits_new  = int(np.sum(x2 >= tau))

    hit_rate_orig = hits_orig / n_orig
    hit_rate_new = hits_new / n_new

    # Build contingency table.
    table = np.array([[hits_new,  n_new - hits_new],
                      [hits_orig, n_orig - hits_orig]], dtype=int)

    if (table == 0).any():
        warnings.warn("Contingency table contains zeros.")

    # Fisher's exact test (one-sided). Tests whether the new data has a higher
    # hit rate.
    _, p_fisher = scipy.stats.fisher_exact(table, alternative="greater")

    # Enrichment factor and 95% CI.
    rr_counts = (hits_new, n_new, hits_orig, n_orig)
    rr = scipy.stats.contingency.relative_risk(*rr_counts)
    ef = float(rr.relative_risk)
    ci_lo, ci_hi = rr.confidence_interval(0.95)

    return {
        "tau": tau,
        "original": {
            "hits": hits_orig,
            "total": n_orig,
            "hit_rate": hit_rate_orig,
        },
        "new": {
            "hits": hits_new,
            "total": n_new,
            "hit_rate": hit_rate_new,
        },
        "EF": ef,
        "EF_CI95": (float(ci_lo), float(ci_hi)),
        "p_fisher": float(p_fisher),
    }


def selection_performance_table(
    original: np.typing.ArrayLike,
    new: np.typing.ArrayLike,
    random: np.typing.ArrayLike,
    pretrained: np.typing.ArrayLike,
    cnn: np.typing.ArrayLike,
    cnn_ensemble: np.typing.ArrayLike,
    *,
    tau_percentile: float = 90,
) -> pd.DataFrame:
    """Collate enrichment statistics for all experimental selection methods.

    This function compares multiple model-guided selection strategies against a
    baseline cohort ('original'). It calculates hit rates, enrichment factors
    (EF), 95% confidence intervals, and Fisher's exact test p-values for each
    strategy. The results are aggregated into a single summary DataFrame.

    Args:
        original: Baseline cohort data (e.g., 'Original 1500'). Used to define
            the hit threshold (tau).
        new: The complete second cohort (e.g., 'New 230').
        random: Variants selected by stratified random sampling.
        pretrained: Variants selected by zero-shot pre-trained models.
        cnn: Variants selected by a single supervised CNN (HEV).
        cnn_ensemble: Variants selected by an ensemble of supervised CNNs (UCB).
        tau_percentile: The percentile of the 'original' cohort used to
            define the hit threshold (e.g., 90 = top 10%).

    Returns:
        pd.DataFrame: A summary table where each row represents a dataset or
            selection method. Columns include:
            - "Dataset": Name of the cohort/policy.
            - "N": Total count of valid (non-NaN) variants.
            - "Hits": Count of variants meeting the hit threshold.
            - "Hit rate": Proportion of hits in the group.
            - "EF": Enrichment Factor relative to the baseline.
            - "EF (CI95 low/high)": Confidence intervals for the EF.
            - "p": One-sided p-value from Fisher's exact test.
    """

    # Map the raw enrichment test results into a standard table row.
    def enrichment_to_table_row(name, d):
        return {
            "Dataset": name,
            "N": d["new"]["total"],
            "Hits": d["new"]["hits"],
            "Hit rate": d["new"]["hit_rate"],
            "EF": d["EF"],
            "EF (CI95 low)": d["EF_CI95"][0],
            "EF (CI95 high)": d["EF_CI95"][1],
            "p": d["p_fisher"],
        }

    enrichment_new = enrichment_test(
        original,
        new,
        tau_percentile=tau_percentile,
    )

    enrichment_data = [
        {
            "Dataset": "Original 1500",
            "N": enrichment_new["original"]["total"],
            "Hits": enrichment_new["original"]["hits"],
            "Hit rate": enrichment_new["original"]["hit_rate"],
            "EF": "-",
            "EF (CI95 low)": "-",
            "EF (CI95 high)": "-",
            "p": "-",
        },
        enrichment_to_table_row(
            "New 230",
            enrichment_new,
        ),
        enrichment_to_table_row(
            "Random",
            enrichment_test(
                original,
                random,
                tau_percentile=tau_percentile,
            ),
        ),
        enrichment_to_table_row(
            "Pre-trained model",
            enrichment_test(
                original,
                pretrained,
                tau_percentile=tau_percentile,
            ),
        ),
        enrichment_to_table_row(
            "CNN-HEV",
            enrichment_test(
                original,
                cnn,
                tau_percentile=tau_percentile,
            ),
        ),
        enrichment_to_table_row(
            "CNN-UCB",
            enrichment_test(
                original,
                cnn_ensemble,
                tau_percentile=tau_percentile,
            ),
        ),
    ]

    return pd.DataFrame(enrichment_data)
