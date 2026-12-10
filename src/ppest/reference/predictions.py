"""Functions for loading, processing, and exporting model predictions.

This module handles the collation of predictions from various machine learning
models (pre-trained baselines, CNNs, and ensembles) for the untested sequences
in the PpEST dataset.
"""

# Standard library imports.
import pathlib
import textwrap
import typing as T

# Third party imports.
import pandas as pd

# Local application/library specific imports.
from .io.fasta import  load_fasta_to_dataframe
from .utils import _format_paragraph, export_dataframe
from ppest.core.ranking import PredictionOrder

HIGH_IS_BETTER = PredictionOrder.HIGH_IS_BETTER
LOW_IS_BETTER  = PredictionOrder.LOW_IS_BETTER


def load_stratified_random(path: str | pathlib.Path) -> pd.DataFrame:
    """Loads a FASTA file containing stratified random sequences.

    This function reads a given FASTA file and returns a dataset with
    standardised column names ('accession' and 'sequence') to ensure consistency
    with other reference data.

    Args:
        path: The file path to the FASTA file.

    Returns:
        A `pd.DataFrame` containing the sequence accessions and string data.

    Raises:
        FileNotFoundError: If the specified file does not exist.
    """

    if not pathlib.Path(path).is_file():
        raise FileNotFoundError(f"The input path '{path}' does not exist.")

    df = load_fasta_to_dataframe(path)
    df = df.rename(
        columns={
            "ID": "accession",
            "Sequence": "sequence",
        }
    )

    return df


def load_AEB_CSV(
    path: str | pathlib.Path,
    ppest_df: pd.DataFrame,
    prediction_order: PredictionOrder = PredictionOrder.HIGH_IS_BETTER,
) -> pd.DataFrame:
    """Loads a pre-trained model prediction file in AEB format.

    This function reads a CSV containing model outputs, validates the expected
    columns, and merges the predictions with the canonical PpEST sequence
    dataset. It calculates both absolute and normalised ranks based on the
    specified prediction order.

    Args:
        path: The file path to the AEB-formatted CSV.
        ppest_df: A `pd.DataFrame` containing the full canonical sequence set.
        prediction_order: Specifies whether higher or lower values indicate
            better performance for ranking.

    Returns:
        A `pd.DataFrame` containing the merged accessions, raw predictions, and
        calculated ranks.

    Raises:
        FileNotFoundError: If the specified file does not exist.
        ValueError: If the CSV format is invalid or missing required columns.
    """

    if not pathlib.Path(path).is_file():
        raise FileNotFoundError(f"The input path '{path}' does not exist.")

    df = pd.read_csv(path)

    try:
        N_cols = 3
        if len(df.columns) != N_cols:
            raise ValueError(f"The data must have {N_cols} columns.")

        required_columns = ["protein_ID", "sequence"]
        for i, column in enumerate(required_columns):
            if df.columns[i] != column:
                msg = (f"Column {i} is named '{df.columns[0]}'. "
                       f"Expected '{column}'.")
                raise ValueError(msg)

        df = df.rename(
            columns={
                "protein_ID": "accession",
                df.columns[-1]: "prediction",
            }
        )

    except Exception as e:
        raise type(e)(f"Error loading file: '{path}'.\n\n{e}") from e

    # Rank based on the prediction value
    ascending = (prediction_order == LOW_IS_BETTER)
    df["rank"] = df["prediction"].rank(ascending=ascending, method="min")

    # Drop "accession" column (it will be added back during the merge).
    df = df.drop(columns=["accession"])

    df = pd.merge(ppest_df, df, how="left", on="sequence")
    df = df[["accession", "prediction", "rank"]]

    N = len(df)
    df["normalised_rank"] = df["rank"] / (N + 1)

    return df


def load_ADS_CSV(
    path: str | pathlib.Path,
    ppest_df: pd.DataFrame,
    prediction_order: PredictionOrder = PredictionOrder.HIGH_IS_BETTER,
) -> pd.DataFrame:
    """Loads a pre-trained model prediction file in ADS format.

    This function reads a CSV containing model outputs, validates the expected
    columns, and merges the predictions with the canonical PpEST sequence
    dataset. It calculates a normalised rank based on the raw ranks provided in
    the input file.

    Args:
        path: The file path to the ADS-formatted CSV.
        ppest_df: A `pd.DataFrame` containing the full canonical sequence set.
        prediction_order: Specifies whether higher or lower values indicate
            better performance (used for consistency across loading functions).

    Returns:
        A `pd.DataFrame` containing the merged accessions, raw predictions, and
        calculated ranks.

    Raises:
        FileNotFoundError: If the specified file does not exist.
        ValueError: If the CSV format is invalid or missing required columns.
    """

    if not pathlib.Path(path).is_file():
        raise FileNotFoundError(f"The input path '{path}' does not exist.")

    df = pd.read_csv(path)

    try:
        N_cols = 4
        if len(df.columns) != N_cols:
            raise ValueError(f"The data must have {N_cols} columns.")

        required_columns = ["Unnamed: 0", "rank", "prediction", "sequence"]
        for i, column in enumerate(required_columns):
            if df.columns[i] != column:
                msg = (f"Column {i} is named '{df.columns[0]}'. "
                       f"Expected '{column}'.")
                raise ValueError(msg)

        # Remove the unlabelled first column (row index).
        df = df.drop(columns=df.columns[0])

    except Exception as e:
        raise type(e)(f"Error loading file: '{path}'.\n\n{e}") from e

    df = pd.merge(ppest_df, df, how="left", on="sequence")
    df = df[["accession", "prediction", "rank"]]

    N = len(df)
    df["normalised_rank"] = df["rank"] / (N + 1)

    return df


def _load_predictions(
    stratified_samples_path: str | pathlib.Path,
    predictions_dir: str | pathlib.Path,
    ppest_df: pd.DataFrame,
) -> pd.DataFrame:
    """Loads and aggregates all model prediction files into a single dataset.

    This function reads raw prediction files from multiple sources (AEB and ADS
    formats), standardises the column names, and merges them into a single wide-
    format `pd.DataFrame`. It uses the provided `ppest_df` as the base to ensure
    all sequences and accessions are correctly aligned.

    Args:
        stratified_samples_path: Path to the FASTA file containing the
            stratified random samples.
        predictions_dir: Path to the directory containing the prediction data
            sub-folders ('AEB', 'ADS').
        ppest_df: A `pd.DataFrame` containing the canonical list of sequences.

    Returns:
        A single wide-format `pd.DataFrame` with an 'accession' column and
        corresponding value/rank columns for each model and task.
    """

    def load_aeb(fname, order):
        path = pathlib.Path(predictions_dir) / "AEB" / fname
        return load_AEB_CSV(path, ppest_df, order)

    def load_cnn(fname):
        path = pathlib.Path(predictions_dir) / "ADS/CNN" / fname
        return load_ADS_CSV(path, ppest_df)

    def load_ens(fname):
        path = pathlib.Path(predictions_dir) / "ADS/CNN_ensemble" / fname
        return load_ADS_CSV(path, ppest_df)

    def merge_model_df(main_df, pred_df, prefix):

        rank_name = f"{prefix}_rank"
        value_name = f"{prefix}_value"

        pred_df = pred_df.rename(
            columns={
                "rank": rank_name,
                "prediction": value_name,
            }
        )

        return pd.merge(
            main_df,
            pred_df[["accession", rank_name, value_name]],
            how="left",
            on="accession",
        )

    stratified_random = load_stratified_random(stratified_samples_path)

    aeb_overall = load_aeb("overall_activity_list_corrected.csv", LOW_IS_BETTER)
    aeb_thermo = load_aeb("thermostability_list.csv", HIGH_IS_BETTER)
    aeb_octanoate = load_aeb("octanoate_specificity_list.csv", LOW_IS_BETTER)

    cnn_overall = load_cnn("pred_overall_activity.csv")
    cnn_thermo = load_cnn("pred_thermal_stability.csv")
    cnn_octanoate = load_cnn("pred_octanoate_activity.csv")

    ens_overall = load_ens("pred_overall_activity_ens.csv")
    ens_thermo = load_ens("pred_thermal_stability_ens.csv")
    ens_octanoate = load_ens("pred_octanoate_activity_ens.csv")

    df = ppest_df[["accession"]].copy()

    df["stratified_random_sample"] = \
        df["accession"].isin(set(stratified_random["accession"])).astype(int)

    df = merge_model_df(df, aeb_overall, "pretrained_overall_activity")
    df = merge_model_df(df, aeb_thermo, "pretrained_thermostability")
    df = merge_model_df(df, aeb_octanoate, "pretrained_octanoate_preference")

    df = merge_model_df(df, cnn_overall, "cnn_overall_activity")
    df = merge_model_df(df, cnn_thermo, "cnn_thermostability")
    df = merge_model_df(df, cnn_octanoate, "cnn_octanoate_preference")

    df = merge_model_df(df, ens_overall, "cnn_ensemble_overall_activity")
    df = merge_model_df(df, ens_thermo, "cnn_ensemble_thermostability")
    df = merge_model_df(df, ens_octanoate, "cnn_ensemble_octanoate_preference")

    return df


def _load_prediction_column(
    column: T.Literal["value", "rank"],
    stratified_samples_path: str | pathlib.Path,
    predictions_dir: str | pathlib.Path,
    ppest_df: pd.DataFrame,
) -> pd.DataFrame:
    """Filters the aggregated predictions for a specific data column type.

    This helper function extracts either the raw prediction 'value' or the
    calculated 'rank' columns for all models and tasks. It also validates that
    no rows contain partial prediction data.

    Args:
        column: The type of data to extract ('value' or 'rank').
        stratified_samples_path: Path to the FASTA file containing the
            stratified random samples.
        predictions_dir: Path to directory containing the prediction data.
        ppest_df: A `pd.DataFrame` containing the canonical list of sequences.

    Returns:
        A `pd.DataFrame` containing sequence accessions, the stratified random
        sample identifier, and the requested prediction columns.

    Raises:
        AssertionError: If any row contains partial prediction data (some models
            missing for a sequence that was otherwise predicted).
    """

    collated_df = _load_predictions(
        stratified_samples_path,
        predictions_dir,
        ppest_df,
    )

    cols = [col for col in collated_df.columns if f"_{column}" in col]
    df = collated_df[["accession", "stratified_random_sample"] + cols]

    check_cols = df.filter(like=f"_{column}").columns
    has_any_pred = df[check_cols].notna().any(axis=1)
    predicted = df[has_any_pred]
    missing = predicted[check_cols].isna().any(axis=1)
    if missing.any():
        raise AssertionError("Found rows with partial prediction values.")

    return df


def load_prediction_values(
    stratified_samples_path: str | pathlib.Path,
    predictions_dir: str | pathlib.Path,
    ppest_df: pd.DataFrame,
) -> pd.DataFrame:
    """Loads the raw prediction values for each model and task.

    This function retrieves the unranked, continuous prediction values generated
    by all evaluated models across the three experimental tasks.

    Args:
        stratified_samples_path: Path to the FASTA file containing the
            stratified random samples.
        predictions_dir: Path to the directory containing the prediction data.
        ppest_df: A `pd.DataFrame` containing the canonical list of sequences.

    Returns:
        A `pd.DataFrame` containing sequence accessions and raw prediction
        values.
    """

    return _load_prediction_column(
        "value",
        stratified_samples_path,
        predictions_dir,
        ppest_df,
    )


def load_prediction_ranks(
    stratified_samples_path: str | pathlib.Path,
    predictions_dir: str | pathlib.Path,
    ppest_df: pd.DataFrame,
) -> pd.DataFrame:
    """Loads the prediction ranks for each model and task.

    This function retrieves the calculated ranks derived from the raw
    predictions generated by all evaluated models across the three experimental
    tasks.

    Args:
        stratified_samples_path: Path to the FASTA file containing the
            stratified random samples.
        predictions_dir: Path to the directory containing the prediction data.
        ppest_df: A `pd.DataFrame` containing the canonical list of sequences.

    Returns:
        A `pd.DataFrame` containing sequence accessions and calculated
        prediction ranks.
    """

    return _load_prediction_column(
        "rank",
        stratified_samples_path,
        predictions_dir,
        ppest_df,
    )


def _generate_prediction_values_header() -> str:
    """Generates a formatted CSV header block for model prediction values.

    The header includes a title, a description of the data split (training vs.
    test), and detailed column descriptions for the values generated by each
    selection strategy.

    Returns:
        A formatted string containing the CSV comment header.
    """

    title = "Model prediction values for unobserved sequences."

    paragraph_1 = _format_paragraph(
        """\
        This file contains prediction values for sequences that were not assayed
        in the initial experimental screen. Of the 2,123 sequences in the
        curated PpEST-like clade, 1,518 were selected for the initial
        characterisation that served as the training data for the sequence-based
        deep learning models (CNNs). This file contains the out-of-sample
        predictions for the remaining 605 untested sequences.
        """
    )

    paragraph_2 = _format_paragraph(
        """\
        These prediction values were generated by generalist pre-trained
        baselines and family-specific CNNs to prioritise candidates for the
        second experimental cohort (prospective validation).
        """
    )

    paragraph_3 = _format_paragraph(
        """\
        A NaN value indicates that the sequence was part of the initial training
        set or was not evaluated by that strategy.
        """
    )

    header = r"""
    # {title}
    #
    {paragraph_1}
    #
    {paragraph_2}
    #
    {paragraph_3}
    #
    # Column description:
    #
    #     accession: NCBI accession number (e.g., 'WP_003460012.1').
    #
    #     stratified_random_sample:
    #         1 if the sequence was selected via stratified random sampling,
    #         otherwise NaN.
    #
    #     pretrained_overall_activity_value:
    #         Predicted overall activity from the pre-trained models
    #         (aggregate rank score).
    #
    #     pretrained_thermostability_value:
    #         Predicted thermostability from the pre-trained models
    #         (DeepSTABp melting temperature).
    #
    #     pretrained_octanoate_preference_value:
    #         Predicted octanoate preference from the pre-trained models
    #         (aggregate rank score).
    #
    #     cnn_overall_activity_value:
    #         Predicted overall activity from the single CNN-HEV model
    #         (aggregate rank score).
    #
    #     cnn_thermostability_value:
    #         Predicted thermostability from the single CNN-HEV model
    #         (log-ratio).
    #
    #     cnn_octanoate_preference_value:
    #         Predicted octanoate preference from the single CNN-HEV model
    #         (log-ratio).
    #
    #     cnn_ensemble_overall_activity_value:
    #         Predicted overall activity from the CNN-UCB ensemble
    #         (aggregate rank score).
    #
    #     cnn_ensemble_thermostability_value:
    #         Predicted thermostability from the CNN-UCB ensemble (log-ratio).
    #
    #     cnn_ensemble_octanoate_preference_value:
    #         Predicted octanoate preference from the CNN-UCB ensemble
    #         (log-ratio).
    #
    """
    header = textwrap.dedent(header[1:]).format(
        title=title,
        paragraph_1=paragraph_1,
        paragraph_2=paragraph_2,
        paragraph_3=paragraph_3,
    )

    return header


def _generate_prediction_ranks_header() -> str:
    """Generates a formatted CSV header block for model prediction ranks.

    The header includes a title, a description of the data split (training vs.
    test), and detailed column descriptions for the ranks generated by each
    selection strategy.

    Returns:
        A formatted string containing the CSV comment header.
    """

    title = "Model prediction ranks for unobserved sequences."

    paragraph_1 = _format_paragraph(
        """\
        This file contains prediction rank for sequences that were not assayed
        in the initial experimental screen. Of the 2,123 sequences in the
        curated PpEST-like clade, 1,518 were selected for the initial
        characterisation that served as the training data for the sequence-based
        deep learning models (CNNs). This file contains the out-of-sample
        predictions for the remaining 605 untested sequences.
        """
    )

    paragraph_2 = _format_paragraph(
        """\
        These prediction ranks were generated by generalist pre-trained
        baselines and family-specific CNNs to prioritise candidates for the
        second experimental cohort (prospective validation).
        """
    )

    paragraph_3 = _format_paragraph(
        """\
        A NaN value indicates that the sequence was part of the initial training
        set or was not evaluated by that strategy.
        """
    )

    header = r"""
    # {title}
    #
    {paragraph_1}
    #
    {paragraph_2}
    #
    {paragraph_3}
    #
    # Column description:
    #
    #     accession: NCBI accession number (e.g., 'WP_003460012.1').
    #
    #     stratified_random_sample:
    #         1 if the sequence was selected via stratified random sampling,
    #         otherwise NaN.
    #
    #     pretrained_overall_activity_rank:
    #         Rank for overall activity from the pre-trained models.
    #
    #     pretrained_thermostability_rank:
    #         Rank for thermostability from the pre-trained models.
    #
    #     pretrained_octanoate_preference_rank:
    #         Rank for octanoate preference from the pre-trained models.
    #
    #     cnn_overall_activity_rank:
    #         Rank for overall activity from the single CNN-HEV model.
    #
    #     cnn_thermostability_rank:
    #         Rank for thermostability from the single CNN-HEV model.
    #
    #     cnn_octanoate_preference_rank:
    #         Rank for octanoate preference from the single CNN-HEV model.
    #
    #     cnn_ensemble_overall_activity_rank:
    #         Rank for overall activity from the CNN-UCB ensemble.
    #
    #     cnn_ensemble_thermostability_rank:
    #         Rank for thermostability from the CNN-UCB ensemble.
    #
    #     cnn_ensemble_octanoate_preference_rank:
    #         Rank for octanoate preference from the CNN-UCB ensemble.
    #
    """
    header = textwrap.dedent(header[1:]).format(
        title=title,
        paragraph_1=paragraph_1,
        paragraph_2=paragraph_2,
        paragraph_3=paragraph_3,
    )

    return header


def prediction_values_to_csv(
    target: str | pathlib.Path,
    dataframe: pd.DataFrame,
) -> None:
    """Exports prediction values data to a CSV file.

    This function generates a descriptive header block explaining the prediction
    sources and writes the values dataset to the target path.

    Args:
        target: The file path where the processed CSV will be saved.
        dataframe: A `pd.DataFrame` containing the aggregated prediction values.

    Raises:
        IOError: If the parent directory of `target` does not exist.
        TypeError: If any input is an invalid type.
    """

    if not isinstance(target, (str, pathlib.Path)):
        raise TypeError("The input `target` must be a string or path.")

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("The input `dataframe` must be a pandas DataFrame.")

    target_path = pathlib.Path(target)
    if not target_path.parent.exists():
        raise IOError(
            f"The parent directory of '{target}' does not exist: "
            f"'{target_path.parent}'."
        )

    header = _generate_prediction_values_header()
    export_dataframe(target, header, dataframe)


def prediction_ranks_to_csv(
    target: str | pathlib.Path,
    dataframe: pd.DataFrame,
) -> None:
    """Exports prediction ranks data to a CSV file.

    This function generates a descriptive header block explaining the prediction
    sources and writes the ranks dataset to the target path.

    Args:
        target: The file path where the processed CSV will be saved.
        dataframe: A `pd.DataFrame` containing the aggregated prediction ranks.

    Raises:
        IOError: If the parent directory of `target` does not exist.
        TypeError: If any input is an invalid type.
    """

    if not isinstance(target, (str, pathlib.Path)):
        raise TypeError("The input `target` must be a string or path.")

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("The input `dataframe` must be a pandas DataFrame.")

    target_path = pathlib.Path(target)
    if not target_path.parent.exists():
        raise IOError(
            f"The parent directory of '{target}' does not exist: "
            f"'{target_path.parent}'."
        )

    header = _generate_prediction_ranks_header()
    export_dataframe(target, header, dataframe)
