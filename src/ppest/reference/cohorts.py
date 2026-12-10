"""Functions for defining and exporting experimental cohorts and selection methods.

This module provides the logic for assigning sequences to experimental rounds
(initial screen vs. prospective validation) and tracking the strategies used to
select candidates for testing.
"""

# Standard library imports.
import pathlib
import textwrap

# Third party imports.
import pandas as pd

# Local application/library specific imports.
from .utils import _format_paragraph, export_dataframe


def create_experimental_cohorts(
    ppest_df: pd.DataFrame,
    biofoundry_1550_df: pd.DataFrame,
    biofoundry_1780_df: pd.DataFrame,
) -> pd.DataFrame:
    """Creates a dataset identifying the experimental cohort for each sequence.

    This function assigns each sequence to an experimental round (0: unobserved,
    1: initial screen, 2: second screen) based on its presence in the BioFoundry
    screening datasets.

    Args:
        ppest_df: A `pd.DataFrame` containing all canonical sequences (must
            include a 'sequence' column).
        biofoundry_1550_df: A `pd.DataFrame` from the initial BioFoundry screen.
        biofoundry_1780_df: A `pd.DataFrame` from the second BioFoundry screen.

    Returns:
        A `pd.DataFrame` containing 'accession' and 'experimental_round'
        columns.
    """

    experiment_cohorts = ppest_df.copy()
    experiment_cohorts["experimental_round"] = 0

    idx = experiment_cohorts["sequence"].isin(set(biofoundry_1780_df["Name"]))
    experiment_cohorts.loc[idx, "experimental_round"] = 2

    idx = experiment_cohorts["sequence"].isin(set(biofoundry_1550_df["Name"]))
    experiment_cohorts.loc[idx, "experimental_round"] = 1

    return experiment_cohorts.drop(columns=["sequence"])


def _generate_experimental_cohorts_header(
    dataframe: pd.DataFrame,
) -> str:
    """Generates a formatted CSV header block for experimental cohorts data.

    The header includes a title, summary statistics (total counts per round),
    and column descriptions for the cohort identifiers.

    Args:
        dataframe: A `pd.DataFrame` containing the experimental cohort data.

    Returns:
        A formatted string containing the CSV comment header.
    """

    title = "Experimental cohorts for the PpEST-like clade of SGNH-hydrolases."

    description = _format_paragraph(
        """\
        This file records the specific screening campaign in which each sequence
        from the PpEST-like clade was observed.
        """
    )

    header = r"""
    # {title}
    #
    {description}
    #
    # Summary:
    #
    #     Total sequences:            {n_total}
    #     Initial screen (Feb 2025):  {n_round_1}
    #     Second screen (April 2025): {n_round_2}
    #     Unobserved:                 {n_unobserved}
    #
    # Column description:
    #
    #     accession: NCBI accession number (e.g., 'WP_003460012.1').
    #     experimental_round: Cohort identifier:
    #                             0: Not assayed (unobserved).
    #                             1: Assayed in the initial screen.
    #                             2: Assayed in the second screen.
    #
    """
    header = textwrap.dedent(header[1:]).format(
        title=title,
        description=description,
        n_total=len(dataframe),
        n_round_1=(dataframe["experimental_round"] == 1).sum(),
        n_round_2=(dataframe["experimental_round"] == 2).sum(),
        n_unobserved=(dataframe["experimental_round"] == 0).sum(),
    )

    return header


def experimental_cohorts_to_csv(
    target: str | pathlib.Path,
    dataframe: pd.DataFrame,
) -> None:
    """Exports experimental cohort data to a CSV file.

    This function generates a specific header block containing summary
    statistics for the screening rounds and writes the cohort DataFrame to the
    target path.

    Args:
        target: The file path where the processed CSV will be saved.
        dataframe: A `pd.DataFrame` containing the experimental cohort data.

    Raises:
        IOError: If the parent directory of `target` does not exist.
        TypeError: If any input is an invalid type.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("The input `dataframe` must be a pandas DataFrame.")

    if not isinstance(target, (str, pathlib.Path)):
        raise TypeError("The input `target` must be a string or path object.")

    target_path = pathlib.Path(target)
    if not target_path.parent.exists():
        raise IOError(
            f"The parent directory of '{target}' does not exist: "
            f"'{target_path.parent}'."
        )

    header = _generate_experimental_cohorts_header(dataframe)
    export_dataframe(target, header, dataframe)


def create_selection_methods_df(
    biofoundry_230_df: pd.DataFrame,
) -> pd.DataFrame:
    """Creates a dataset of selection strategies for the second cohort.

    This function prepares the raw selection data by standardising the accession
    column name and removing sequence information to ensure consistency with
    other reference datasets.

    Args:
        biofoundry_230_df: A `pd.DataFrame` containing the raw selection
            strategy data for the validation cohort.

    Returns:
        A cleaned and sorted `pd.DataFrame` indexed by accession.
    """
    selection_methods_df = biofoundry_230_df.rename(columns={"id": "accession"})
    selection_methods_df = selection_methods_df.drop(columns=["sequence"])
    selection_methods_df = selection_methods_df.sort_values(
        by="accession", ignore_index=True
    )
    return selection_methods_df


def _generate_selection_methods_header() -> str:
    """Generates a formatted CSV header block for selection methods data.

    The header includes a title, an overview of the selection strategy
    proposals, and detailed descriptions for the various model ranks.

    Returns:
        A formatted string containing the CSV comment header.
    """

    title = (
        "Sequences and selection strategies for the second experimental cohort."
    )

    description = _format_paragraph(
        """\
        This file identifies the sequences assayed in the second experimental
        cohort (April 2025) and documents the strategies used to select them.
        It specifies which strategy proposed each sequence. Proposals are not
        unique; it is possible for multiple strategies to nominate the same
        sequence.
        """
    )

    header = r"""
    # {title}
    #
    {description}
    #
    # Column description:
    #
    #     accession: NCBI accession number (e.g., 'WP_003460012.1').
    #     appearance_count:
    #         Number of times the sequence was proposed by any selection method.
    #     stratified_random_sample:
    #         1 if the sequence was selected via stratified random sampling,
    #         otherwise 0.
    #     overall_activity_pre_trained_model_rank:
    #         Rank for Overall Activity from the Pre-trained model (0 if not
    #         ranked by this method).
    #     thermostability_pre_trained_model_rank:
    #         Rank for Thermostability from the Pre-trained model (0 if not
    #         ranked by this method).
    #     octanoate_preference_pre_trained_model_rank:
    #         Rank for Octanoate Preference from the Pre-trained model (0 if not
    #         ranked by this method).
    #     overall_activity_cnn_rank:
    #         Rank for Overall Activity from the single CNN model (0 if not
    #         ranked by this method).
    #     thermostability_cnn_rank:
    #         Rank for Thermostability from the single CNN model (0 if not
    #         ranked by this method).
    #     octanoate_preference_cnn_rank:
    #         Rank for Octanoate Preference from the single CNN model (0 if not
    #         ranked by this method).
    #     overall_activity_cnn_ensemble_rank:
    #         Rank for Overall Activity from the CNN ensemble model (0 if not
    #         ranked by this method).
    #     thermostability_cnn_ensemble_rank:
    #         Rank for Thermostability from the CNN ensemble model (0 if not
    #         ranked by this method).
    #     octanoate_preference_cnn_ensemble_rank:
    #         Rank for Octanoate Preference from the CNN ensemble model (0 if
    #         not ranked by this method).
    #
    """
    header = textwrap.dedent(header[1:]).format(
        title=title,
        description=description,
    )

    return header


def selection_methods_to_csv(
    target: str | pathlib.Path,
    dataframe: pd.DataFrame,
) -> None:
    """Exports selection methods data to a CSV file.

    This function renames the DataFrame columns to snake_case, generates a
    descriptive header block explaining the selection strategies, and writes the
    results to the target path.

    Args:
        target: The file path where the processed CSV will be saved.
        dataframe: A `pd.DataFrame` containing selection method information.

    Raises:
        IOError: If the parent directory of `target` does not exist.
        TypeError: If any input is an invalid type.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("The input `dataframe` must be a pandas DataFrame.")

    if not isinstance(target, (str, pathlib.Path)):
        raise TypeError("The input `target` must be a string or path object.")

    target_path = pathlib.Path(target)
    if not target_path.parent.exists():
        raise IOError(
            f"The parent directory of '{target}' does not exist: "
            f"'{target_path.parent}'."
        )

    # Rename columns to snake_case
    dataframe.columns = [
        'accession',
        'appearance_count',
        'stratified_random_sample',
        'overall_activity_pre_trained_model_rank',
        'thermostability_pre_trained_model_rank',
        'octanoate_preference_pre_trained_model_rank',
        'overall_activity_cnn_rank',
        'thermostability_cnn_rank',
        'octanoate_preference_cnn_rank',
        'overall_activity_cnn_ensemble_rank',
        'thermostability_cnn_ensemble_rank',
        'octanoate_preference_cnn_ensemble_rank',
    ]

    header = _generate_selection_methods_header()
    export_dataframe(target, header, dataframe)
