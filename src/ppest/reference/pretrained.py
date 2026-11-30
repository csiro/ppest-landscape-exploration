"""Functions for processing and ranking enzyme properties from pre-trained models.

This module provides the logic for calculating overall activity,
thermostability, and substrate preference using outputs from various zero-shot
machine learning models and physics-based simulations.
"""

import numpy as np
import pandas as pd
import scipy.stats

from ppest.core.ranking import compute_ranks, calculate_aggregate_rank


def _calculate_overall_activity_original_wrong(
    ptm: pd.DataFrame,
) -> pd.DataFrame:
    """Calculates overall activity ranks from pre-trained model data.

    Ranks each sequence in the input `pd.DataFrame` by two pre-trained model
    scores, `catpred_log10kcat_max` and `netsolp_solubility`, across three
    substrates (acetate, butyrate, and octanoate). This results in six ranks
    which are aggregated into a single consensus rank using the geometric mean.
    Lower values in the aggregate rank indicate better overall performance.

    Note:
        This function is kept for historical consistency and contains a known
        disproportionate weighting issue regarding solubility.

    Args:
        ptm: A `pd.DataFrame` containing pre-trained model outputs.

    Returns:
        A `pd.DataFrame` containing protein IDs, sequences, and aggregated
        ranks.

    Raises:
        KeyError: If a required column is missing in the input DataFrame.
        ValueError: If the set or order of sequences differs between substrates.
    """

    required_cols = [
        "protein_ID",
        "sequence",
        "catpred_log10kcat_max",
        "netsolp_solubility",
    ]

    # Ensure all required columns are present.
    missing_cols = [col for col in required_cols if col not in ptm]
    if missing_cols:
        raise KeyError(
            "Input DataFrame is missing the required column(s): "
            + ", ".join(missing_cols)
        )

    # Extract individual substrate data.
    substrates = ["acetate", "butyrate", "octanoate"]
    substrate_data = {}
    for s in substrates:
        substrate_rows = ptm["Substrate"] == f"pNP_{s}"
        df = ptm[substrate_rows].sort_values(by="sequence", ignore_index=True)
        substrate_data[s] = df

        # Check that the substrate sequences are identical.
        if s != substrates[0]:
            reference = substrate_data[substrates[0]]["sequence"]
            if not df["sequence"].equals(reference):
                raise ValueError(
                    f"Sequences for substrate '{s}' differ from those for "
                    f"substrate '{substrates[0]}'. Expected each substrate "
                    f"to share the same sequences."
                )

    # Calculate substrate ranks.
    data = {
        "ID": substrate_data[substrates[0]]["protein_ID"],
        "Sequence": substrate_data[substrates[0]]["sequence"],
    }
    rank_columns = ["catpred_log10kcat_max", "netsolp_solubility"]
    for column in rank_columns:
        for s, df in substrate_data.items():
            data[f"{s}_{column}_rank"] = compute_ranks(
                df[column],
                ascending=False,
            )

    # NOTE: Solubility does not depend on the substrate. The solubility columns
    #       are identical (see below). Replicating the solubility data for each
    #       substrate disproportionately weights the final aggregate ranking
    #       towards the solubility.
    target = "netsolp_solubility"
    reference = substrate_data[substrates[0]][target]
    for s in substrates:
        if s != substrates[0]:
            assert np.allclose(
                reference,
                substrate_data[s][target],
            )

    # Calculate aggregate/consensus rank.
    ranks = pd.DataFrame(data)
    normalised_aggregate_ranks = calculate_aggregate_rank(
        ranks.drop(columns=["ID", "Sequence"]),
    )

    return pd.DataFrame({
        "ID": ranks["ID"].str.upper(),
        "Sequence": ranks["Sequence"],
        "Aggregate rank": scipy.stats.rankdata(normalised_aggregate_ranks),
        "Normalised aggregate rank": normalised_aggregate_ranks,
    })


def calculate_overall_activity(
    ptm: pd.DataFrame,
) -> pd.DataFrame:
    """Calculates overall activity ranks from pre-trained model data.

    Ranks each sequence in the input `pd.DataFrame` by two pre-trained model
    scores: `catpred_log10kcat_max` across three substrates (acetate, butyrate,
    and octanoate), and the substrate-independent `netsolp_solubility`. This
    results in four ranks which are aggregated into a single consensus rank
    using the geometric mean. Lower values in the aggregate rank indicate better
    overall performance.

    Args:
        ptm: A `pd.DataFrame` containing pre-trained model outputs.

    Returns:
        A `pd.DataFrame` containing protein IDs, sequences, and aggregated
        ranks.

    Raises:
        KeyError: If a required column is missing in the input DataFrame.
        ValueError: If the set or order of sequences differs between substrates.
    """

    required_cols = [
        "protein_ID",
        "Substrate",
        "sequence",
        "catpred_log10kcat_max",
        "netsolp_solubility",
    ]

    # Ensure all required columns are present.
    missing_cols = [col for col in required_cols if col not in ptm]
    if missing_cols:
        raise KeyError(
            "Input DataFrame is missing the required column(s): "
            + ", ".join(missing_cols)
        )

    # Extract individual substrate data.
    substrates = ["acetate", "butyrate", "octanoate"]
    substrate_data = {}
    for s in substrates:
        substrate_rows = ptm["Substrate"] == f"pNP_{s}"
        df = ptm[substrate_rows].sort_values(by="sequence", ignore_index=True)
        substrate_data[s] = df

        # Check that the substrate sequences are identical.
        if s != substrates[0]:
            reference = substrate_data[substrates[0]]["sequence"]
            if not df["sequence"].equals(reference):
                raise ValueError(
                    f"Sequences for substrate '{s}' differ from those for "
                    f"substrate '{substrates[0]}'. Expected each substrate "
                    f"to share the same sequences."
                )

    # Solubility is substrate independent. Ensure per-substrate values are
    # identical.
    reference = substrate_data[substrates[0]]["netsolp_solubility"]
    for s in substrates:
        if s != substrates[0]:
            assert np.allclose(
                reference,
                substrate_data[s]["netsolp_solubility"],
            )

    # Calculate per-substrate activity ranks.
    data = {
        "ID": substrate_data[substrates[0]]["protein_ID"],
        "Sequence": substrate_data[substrates[0]]["sequence"],
    }
    column = "catpred_log10kcat_max"
    for s, df in substrate_data.items():
        data[f"{s}_{column}_rank"] = compute_ranks(
            df[column],
            ascending=False,
        )

    # Calculate solubility ranks. Note that since substrates have identical
    # solubility, any substrate can be used for this column.
    column = "netsolp_solubility"
    data[f"{column}_rank"] = compute_ranks(
        substrate_data[substrates[0]]["catpred_log10kcat_max"],
            ascending=False,
    )

    # Calculate aggregate/consensus rank.
    ranks = pd.DataFrame(data)
    normalised_aggregate_ranks = calculate_aggregate_rank(
        ranks.drop(columns=["ID", "Sequence"]),
    )

    overall_activity =  pd.DataFrame({
        "ID": ranks["ID"].str.upper(),
        "Sequence": ranks["Sequence"],
        "Aggregate rank": scipy.stats.rankdata(normalised_aggregate_ranks),
        "Normalised aggregate rank": normalised_aggregate_ranks,
    })

    return overall_activity.sort_values(
        by=overall_activity.columns[-1],
        ignore_index=True,
    )


def calculate_thermostability(
    ptm: pd.DataFrame,
) -> pd.DataFrame:
    """Calculates thermostability ranks from pre-trained model data.

    Ranks each sequence in the input `pd.DataFrame` by the
    `DeepStabP_melting_temp` score.

    Args:
        ptm: A `pd.DataFrame` containing pre-trained model outputs.

    Returns:
        A `pd.DataFrame` containing protein IDs, sequences, and calculated
        ranks.

    Raises:
        KeyError: If a required column is missing in the input DataFrame.
        ValueError: If the set or order of sequences differs between substrates.
    """

    required_cols = [
        "protein_ID",
        "Substrate",
        "sequence",
        "DeepStabP_melting_temp",
    ]

    target = "DeepStabP_melting_temp"

    # Ensure all required columns are present.
    missing_cols = [col for col in required_cols if col not in ptm]
    if missing_cols:
        raise KeyError(
            "Input DataFrame is missing the required column(s): "
            + ", ".join(missing_cols)
        )

    # Extract individual substrate data.
    substrates = ["acetate", "butyrate", "octanoate"]
    substrate_data = {}
    for s in substrates:
        substrate_rows = ptm["Substrate"] == f"pNP_{s}"
        df = ptm[substrate_rows].sort_values(by="sequence", ignore_index=True)
        substrate_data[s] = df

        # Check that the substrate sequences are identical.
        if s != substrates[0]:
            reference = substrate_data[substrates[0]]["sequence"]
            if not df["sequence"].equals(reference):
                raise ValueError(
                    f"Sequences for substrate '{s}' differ from those for "
                    f"substrate '{substrates[0]}'. Expected each substrate "
                    f"to share the same sequences."
                )

    # Thermostability is substrate independent. Ensure per-substrate values are
    # identical.
    reference = substrate_data[substrates[0]][target]
    for s in substrates:
        if s != substrates[0]:
            assert np.allclose(reference, substrate_data[s][target])


    values = substrate_data[substrates[0]][f"{target}"]
    ranks = scipy.stats.rankdata(-values).astype(int)

    normalised_ranks = ranks - ranks.min(axis=0) + 1
    normalised_ranks = normalised_ranks / (normalised_ranks.max(axis=0) + 1)

    thermostability = pd.DataFrame({
        "ID": substrate_data[substrates[0]]["protein_ID"].str.upper(),
        "Sequence": substrate_data[substrates[0]]["sequence"],
        "DeepSTABp": values,
        "Rank": ranks,
        "Normalised rank": normalised_ranks,
    })

    return thermostability.sort_values(
        by=thermostability.columns[-1],
        ignore_index=True,
    )


def calculate_octanoate_preference(
    ptm: pd.DataFrame,
) -> pd.DataFrame:
    """Calculates octanoate preference ranks from pre-trained model data.

    Ranks each sequence in the input `pd.DataFrame` using three pre-trained
    model scores calculated for the octanoate substrate:
    `catpred_log10kcat_max`, `netsolp_solubility`, and `cnn_vs_avg_best`. These
    three ranks are aggregated into a single consensus rank using the geometric
    mean. Lower values in the aggregate rank indicate better overall
    performance.

    Args:
        ptm: A `pd.DataFrame` containing pre-trained model outputs.

    Returns:
        A `pd.DataFrame` containing protein IDs, sequences, and aggregated
        ranks.

    Raises:
        KeyError: If a required column is missing in the input DataFrame.
    """

    rank_columns = [
        "catpred_log10kcat_max",
        "netsolp_solubility",
        "cnn_vs_avg_best",
    ]

    required_cols = [
        "protein_ID",
        "Substrate",
        "sequence",
    ] + rank_columns

    # Ensure all required columns are present.
    missing_cols = [col for col in required_cols if col not in ptm]
    if missing_cols:
        raise KeyError(
            "Input DataFrame is missing the required column(s): "
            + ", ".join(missing_cols)
        )

    # Extract octanoate data.
    idx = ptm["Substrate"] == f"pNP_octanoate"
    substrate_data = ptm[idx].sort_values(by="sequence", ignore_index=True)

    # Calculate ranks.
    data = {
        "ID": substrate_data["protein_ID"],
        "Sequence": substrate_data["sequence"],
    }
    for column in rank_columns:
        data[f"{column}_rank"] = compute_ranks(
            substrate_data[column],
            method="average",
            ascending=False,
            dtype=float,
        )

    # Calculate aggregate/consensus rank.
    ranks = pd.DataFrame(data)
    normalised_aggregate_ranks = calculate_aggregate_rank(
        ranks.drop(columns=["ID", "Sequence"]),
    )

    octanoate_preference = pd.DataFrame({
        "ID": ranks["ID"].str.upper(),
        "Sequence": ranks["Sequence"],
        "Aggregate rank": scipy.stats.rankdata(normalised_aggregate_ranks),
        "Normalised aggregate rank": normalised_aggregate_ranks,
    })

    return octanoate_preference.sort_values(
        by=octanoate_preference.columns[-1],
        ignore_index=True,
    )
