"""Functions for loading, verifying, and exporting experimental assay results.

This module provides the logic for processing raw BioFoundry replicate data and
generating the canonical reference datasets for individual assays and collated
statistics.
"""

# Standard library imports.
import pathlib
import textwrap
import typing as T

# Third party imports.
import pandas as pd

# Local application/library specific imports.
from .utils import _format_paragraph, export_dataframe


AssaySubstrate = T.Literal["acetate", "butyrate", "octanoate"]
AssayTemperature = T.Literal[60, 90]
DescriptiveStatistic = T.Literal[
    "replicates", "mean", "std", "min", "median", "max"
]


def load_replicates(replicates_path: str | pathlib.Path) -> pd.DataFrame:
    """Loads raw replicate assay data from a CSV file.

    This function reads replicate data, extracts well plate coordinates,
    sorts the data, and selects a predefined set of columns.

    Args:
        replicates_path: The path to the CSV file containing raw replicate data.

    Returns:
        A `pd.DataFrame` with processed and sorted replicate assay data.

    Raises:
        FileNotFoundError: If the file specified by `replicates_path` does not
            exist.
        TypeError: If `replicates_path` is an invalid type.
    """

    if not isinstance(replicates_path, (str, pathlib.Path)):
        raise TypeError("The input `replicates_path` must be a string or path.")

    if not pathlib.Path(replicates_path).is_file():
        raise FileNotFoundError(
            f"The file '{replicates_path}' does not exist."
        )

    # Load replicate data.
    df = pd.read_csv(replicates_path)

    # If the Well ID is excluded, use an empty string.
    df["Well ID"] = df["Well ID"].fillna("")

    # Rename columns.
    df = df.rename(columns={
        "PlateID": "plate id",
        "Well ID": "well id",
        "Well": "well",
        "Assay": "assay",
        "Name": "sequence",
        "Max V [Blanked Data]": "max V",
        "R-Squared [Blanked Data]": "r-squared",
        "t at Max V [Blanked Data]": "t at max V",
        "Lagtime [Blanked Data]": "lagtime",
        "First OD": "first od",
        "Last OD": "last od",
    })

    # Rename assays.
    df["assay"] = df["assay"].replace(
        {
            "15 mm pnp acetate": "pNP acetate",
            "15 mm pnp butyrate": "pNP butyrate",
            "15 mm pnp octanoate": "pNP octanoate",
            "60c 15 mm pnp butyrate": "pNP butyrate @ 60c",
            "90c 15 mm pnp butyrate": "pNP butyrate @ 90c"
        }
    )

    # Split "well" into row (character) and column (digit) sub-components.
    df[["row", "col"]] = df["well"].str.extract(r"([A-Za-z]+)(\d+)")
    df["col"] = df["col"].astype(int)

    # Sort by data by plate and well.
    df = df.sort_values(by=["plate id", "row", "col"], ignore_index=True)

    columns = [
        "plate id", "well id", "well", "assay", "sequence", "max V",
        "r-squared", "t at max V", "lagtime", "first od", "last od",
    ]
    df = df[columns]

    return df


def verify_replicates_consistency(
    old_replicates_path: str | pathlib.Path,
    new_replicates_path: str | pathlib.Path,
) -> None:
    """Verifies consistency of common data between two replicate datasets.

    This function loads two replicate datasets and asserts that for all wells
    present in both, the data is identical. This ensures that newer data exports
    have not altered the values of previously collected data.

    Args:
        old_replicates_path: Path to the older replicate CSV file.
        new_replicates_path: Path to the newer replicate CSV file.

    Raises:
        AssertionError: If duplicate wells are found in either dataset, or if
            the data for common wells differs between the two files.
        FileNotFoundError: If either of the provided paths does not exist.
        TypeError: If either path is an invalid type.
    """

    replicates_old = load_replicates(old_replicates_path)
    replicates_new = load_replicates(new_replicates_path)

    replicates_old_index = \
        replicates_old["plate id"] + "_" + replicates_old["well"]
    replicates_new_index = \
        replicates_new["plate id"] + "_" + replicates_new["well"]

    # Ensure uniqueness of well identifiers within each dataset.
    if len(replicates_old_index.unique()) != len(replicates_old):
        raise AssertionError(
            "Duplicate well identifiers found in old replicates dataset."
        )
    if len(replicates_new_index.unique()) != len(replicates_new):
        raise AssertionError(
            "Duplicate well identifiers found in new replicates dataset."
        )

    # Identify common wells.
    common = set(replicates_old_index) & set(replicates_new_index)

    # Filter for common wells and reset index for direct comparison.
    replicates_old_common = replicates_old[
        replicates_old_index.isin(common)
    ].reset_index(drop=True)

    replicates_new_common = replicates_new[
        replicates_new_index.isin(common)
    ].reset_index(drop=True)

    # Assert that the data for common wells is identical.
    pd.testing.assert_frame_equal(
        replicates_old_common,
        replicates_new_common,
    )


def _generate_replicates_header() -> str:
    """Generates a formatted CSV header block for processed replicate data.

    The header includes a title, a description of the assay methodology, and
    detailed column descriptions for the replicate measurements.

    Returns:
        A formatted string containing the CSV comment header.
    """

    title = (
        "Raw replicate assay measurements for the PpEST-like clade of "
        "SGNH-hydrolases."
    )

    paragraph_1 = _format_paragraph(
        """\
        This file contains the raw replicate measurement data for all assays
        performed on the PpEST-like clade of SGNH-hydrolases. Individual
        replicate measurements are indexed by 'plate id' and 'well'.
        """
    )

    paragraph_2 = _format_paragraph(
        """\
        Assays were monitored by measuring optical density (OD) at 410 nm using
        a BioteK Cytation 5 plate reader. The maximum reaction velocity (MaxV)
        was calculated by the Cytation Gen5 software from the mean slope of a
        linear regression over a five-point calculation zone.
        """
    )

    header = r"""
    # {title}
    #
    {paragraph_1}
    #
    {paragraph_2}
    #
    # Column description:
    #
    #     plate id:   Unique identifier for the assay plate.
    #
    #     well:       Plate well identifier (e.g., 'B10', 'B11').
    #
    #     accession:  NCBI accession number (e.g., 'WP_003460012.1').
    #
    #     assay:      The specific substrate and temperature condition (e.g.,
    #                 'pNP acetate', 'pNP butyrate @ 60c').
    #
    #     max V:      Maximum reaction velocity calculated via linear regression
    #                 (mOD/min).
    #
    #     r-squared:  Coefficient of determination for the linear fit.
    #
    #     t at max V: Time at which the maximum velocity calculation zone began
    #                 (format: H:MM:SS).
    #
    #     lagtime:    Lag time observed prior to the reaction zone
    #                 (format: H:MM:SS, or '?????' if not applicable).
    #
    #     first od:   Initial optical density reading in the calculation zone.
    #
    #     last od:    Final optical density reading in the calculation zone, or
    #                 'OVRFLW' if the detector saturated.
    #
    """
    header = textwrap.dedent(header[1:]).format(
        title=title,
        paragraph_1=paragraph_1,
        paragraph_2=paragraph_2,
    )

    return header


def replicates_to_csv(
    target: str | pathlib.Path,
    replicates_path: str | pathlib.Path,
    ppest_df: pd.DataFrame,
) -> None:
    """Exports BioFoundry assay replicate data to a CSV file.

    This function loads the raw replicate data, filters it for sequences present
    in the PpEST dataset, and joins it with canonical accession numbers before
    exporting to the target path with a descriptive header.

    Args:
        target: The file path where the processed CSV will be saved.
        replicates_path: The path to the CSV file containing raw replicate data.
        ppest_df: A `pd.DataFrame` containing the canonical PpEST sequence
            information (must include 'accession' and 'sequence' columns).

    Raises:
        FileNotFoundError: If `replicates_path` does not exist.
        IOError: If the parent directory of `target` does not exist.
        TypeError: If any input is an invalid type.
    """

    if not isinstance(target, (str, pathlib.Path)):
        raise TypeError("The input `target` must be a string or path.")

    if not isinstance(replicates_path, (str, pathlib.Path)):
        raise TypeError("The input `replicates_path` must be a string or path.")

    if not isinstance(ppest_df, pd.DataFrame):
        raise TypeError("The input `ppest_df` must be a pandas DataFrame.")

    target_path = pathlib.Path(target)
    if not target_path.parent.exists():
        raise IOError(
            f"The parent directory of '{target}' does not exist: "
            f"'{target_path.parent}'."
        )

    replicates = load_replicates(replicates_path)

    replicates = replicates[
        replicates["sequence"].isin(ppest_df["sequence"])
    ]

    replicates = pd.merge(
        ppest_df[["accession", "sequence"]],
        replicates,
        on="sequence",
        how="left",
    )

    replicates = replicates.drop(columns=["well id", "sequence"])

    new_column_order = [
        "plate id", "well", "accession", "assay", "max V",
        "r-squared", "t at max V", "lagtime", "first od", "last od",
    ]
    replicates = replicates[new_column_order]

    header = _generate_replicates_header()
    export_dataframe(target, header, replicates)


def extract_assay_data(
    ppest_df: pd.DataFrame,
    assay_df: pd.DataFrame,
    assay_name: str,
) -> pd.DataFrame:
    """Extracts assay data for a specific experiment and merges it with sequences.

    This function filters the provided assay data for a specific assay name,
    cleans the column headers, and performs a left-join with the PpEST sequence
    dataset. It calculates summary statistics and ensures consistent column
    naming for the final dataset.

    Args:
        ppest_df: A `pd.DataFrame` containing canonical PpEST sequence info.
        assay_df: A `pd.DataFrame` containing raw BioFoundry assay results.
        assay_name: The name of the assay to filter for (e.g., '15 mm pnp
            acetate').

    Returns:
        A `pd.DataFrame` containing merged and processed assay results.

    Raises:
        TypeError: If any input is an invalid type.
        ValueError: If `assay_name` is not found in the 'Assay' column of
            `assay_df`, or if the 'Assay' column is missing.
    """

    if not isinstance(ppest_df, pd.DataFrame):
        raise TypeError("The input `ppest_df` must be a pandas DataFrame.")

    if not isinstance(assay_df, pd.DataFrame):
        raise TypeError("The input `assay_df` must be a pandas DataFrame.")

    if not isinstance(assay_name, str):
        raise TypeError("The input `assay_name` must be a string.")

    if "Assay" not in assay_df.columns:
        raise ValueError(
            "The `assay_df` DataFrame must contain an 'Assay' column."
        )

    if assay_name not in assay_df["Assay"].unique():
        raise ValueError(
            f"Assay '{assay_name}' not found in the 'Assay' column of the "
            "input DataFrame."
        )

    df = assay_df[assay_df["Assay"] == assay_name].copy()
    df = df.drop(columns=["Assay",])
    df.columns = [c.replace("[Blanked Data] ", "") for c in df.columns]

    df = df.rename(columns={"Max V count": "replicates"})
    df["replicates"] = df["replicates"].astype(int)

    df = pd.merge(
        ppest_df,
        df,
        left_on="sequence",
        right_on="Name",
        how="left",
    )

    df = df.drop(columns=["sequence", "Name", "R-Squared mean"])
    df["replicates"] = df["replicates"].fillna(0).astype(int)
    df = df.rename(columns={
        "Max V mean": "mean",
        "Max V std": "std",
        "Max V min": "min",
        "Max V 50%": "median",
        "Max V max": "max",
    })

    return df


def _generate_assay_header(
    substrate: AssaySubstrate,
    temperature: T.Optional[AssayTemperature] = None,
) -> str:
    """Generates a formatted CSV header block for a specific pNP-ester assay.

    Args:
        substrate: The common name of the ester substrate.
        temperature: The temperature in Celsius (60 or 90). Defaults to `None`
            for standard assays.

    Returns:
        A formatted string containing the CSV comment header.

    Raises:
        TypeError: If `substrate` or `temperature` are invalid types.
        ValueError: If `temperature` is an unrecognised experimental
            temperature.
    """

    if ((not isinstance(substrate, str)) or
        (substrate not in T.get_args(AssaySubstrate))):
        raise TypeError(
            f"The input `substrate` must be one of {T.get_args(AssaySubstrate)}. "
            f"Received: {substrate!r}"
        )

    if temperature is not None:
        if not isinstance(temperature, int):
            raise TypeError(
                "The input `temperature` must be an integer or None."
            )
        if temperature not in T.get_args(AssayTemperature):
            raise ValueError(
                "The input `temperature` must be one of "
                f"{T.get_args(AssayTemperature)}. Received: {temperature!r}."
            )

    substrate_map = {
        "acetate": "p-nitrophenyl acetate (pNP-acetate)",
        "butyrate": "p-nitrophenyl butyrate (pNP-butyrate)",
        "octanoate": "p-nitrophenyl octanoate (pNP-octanoate)",
    }

    full_substrate_name = substrate_map.get(
        substrate.lower(),
        f"pNP {substrate}",
    )


    title = f"Reaction velocity assays on pNP-{substrate}"
    if temperature:
        title += f" at {temperature} °C"
    title += "."

    description = (
        "This file contains descriptive statistics for maximum reaction "
        "velocity (MaxV) assays performed on the PpEST-like clade of "
        f"SGNH-hydrolases. The assays used a {full_substrate_name} substrate"
    )

    if temperature:
        description += (
            f" after a 10-minute incubation at {temperature} °C to assess "
            "thermostability"
        )

    description += ". All statistics are calculated from multiple replicates."
    description = _format_paragraph(description)

    header = r"""
    # {title}
    #
    {description}
    #
    # Column description:
    #
    #     accession:  NCBI accession number (e.g., 'WP_003460012.1').
    #     replicates: Number of replicates.
    #     mean:       Mean MaxV of the replicates (mOD/min).
    #     std:        Standard deviation of the MaxV replicates (mOD/min).
    #     min:        Minimum MaxV observed across replicates (mOD/min).
    #     median:     Median MaxV of the replicates (mOD/min).
    #     max:        Maximum MaxV observed across replicates (mOD/min).
    #
    """
    header = textwrap.dedent(header[1:]).format(
        title=title,
        description=description,
    )

    return header


def assay_to_csv(
    target: str | pathlib.Path,
    ppest_df: pd.DataFrame,
    biofoundry_df: pd.DataFrame,
    substrate: AssaySubstrate,
    temperature: T.Optional[AssayTemperature] = None,
) -> pd.DataFrame:
    """Exports a BioFoundry assay for a specific substrate/temperature to a CSV file.

    This function processes raw assay results for a specific condition, joins
    them with the canonical PpEST sequence identifiers, and writes the results
    to a CSV file with a descriptive header block.

    Args:
        target: The file path where the processed CSV will be saved.
        ppest_df: A `pd.DataFrame` containing canonical PpEST sequence info.
        biofoundry_df: A `pd.DataFrame` containing raw BioFoundry assay results.
        substrate: The common name of the ester substrate.
        temperature: The temperature in Celsius (60 or 90). Defaults to `None`
            for standard assays.

    Returns:
        A `pd.DataFrame` containing the processed and exported assay data.

    Raises:
        IOError: If the parent directory of `target` does not exist.
        TypeError: If any input is an invalid type.
        ValueError: If `temperature` is an unrecognised experimental
            temperature.
    """

    if not isinstance(ppest_df, pd.DataFrame):
        raise TypeError("The input `ppest_df` must be a pandas DataFrame.")

    if not isinstance(biofoundry_df, pd.DataFrame):
        raise TypeError("The input `biofoundry_df` must be a pandas DataFrame.")

    if ((not isinstance(substrate, str)) or
        (substrate not in T.get_args(AssaySubstrate))):
        raise TypeError(
            f"The input `substrate` must be one of {T.get_args(AssaySubstrate)}. "
            f"Received: {substrate!r}"
        )

    if not isinstance(target, (str, pathlib.Path)):
        raise TypeError("The input `target` must be a string or path.")

    if temperature is not None:
        if not isinstance(temperature, int):
            raise TypeError(
                "The input `temperature` must be an integer or None."
            )
        if temperature not in T.get_args(AssayTemperature):
            raise ValueError(
                "The input `temperature` must be one of "
                f"{T.get_args(AssayTemperature)}. Received: {temperature!r}."
            )

    target_path = pathlib.Path(target)
    if not target_path.parent.exists():
        raise IOError(
            f"The parent directory of '{target}' does not exist: "
            f"'{target_path.parent}'."
        )

    if temperature:
        assay_name = f"{temperature}c 15 mm pnp {substrate}"
    else:
        assay_name = f"15 mm pnp {substrate}"

    header = _generate_assay_header(substrate, temperature=temperature)
    df = extract_assay_data(
        ppest_df,
        biofoundry_df,
        assay_name,
    )

    export_dataframe(
        target,
        header,
        df,
    )

    return df


def collate_assay_statistics(
    base_df: pd.DataFrame,
    acetate_df: pd.DataFrame,
    butyrate_df: pd.DataFrame,
    octanoate_df: pd.DataFrame,
    butyrate_60c_df: pd.DataFrame,
    butyrate_90c_df: pd.DataFrame,
    value_col: DescriptiveStatistic,
) -> pd.DataFrame:
    """Collates a specific descriptive statistic across all assays into one DataFrame.

    This function extracts a single statistic (e.g., 'mean' or 'std') from each
    of the five experimental assay datasets and merges them into a single wide
    `pd.DataFrame`, indexed by sequence accession.

    Args:
        base_df: A `pd.DataFrame` containing canonical sequence accessions.
        acetate_df: A `pd.DataFrame` containing acetate assay results.
        butyrate_df: A `pd.DataFrame` containing butyrate assay results.
        octanoate_df: A `pd.DataFrame` containing octanoate assay results.
        butyrate_60c_df: A `pd.DataFrame` containing butyrate 60 °C assay
            results.
        butyrate_90c_df: A `pd.DataFrame` containing butyrate 90 °C assay
            results.
        value_col: The name of the statistic column to extract from each assay
            dataset.

    Returns:
        A `pd.DataFrame` where the first column is 'accession', followed by one
        column for each assay condition containing the requested statistic.

    Raises:
        TypeError: If any input is an invalid type.
    """

    if not isinstance(base_df, pd.DataFrame):
        raise TypeError("The input `base_df` must be a pandas DataFrame.")

    assay_inputs = {
        "acetate": acetate_df,
        "butyrate": butyrate_df,
        "octanoate": octanoate_df,
        "butyrate_60c": butyrate_60c_df,
        "butyrate_90c": butyrate_90c_df,
    }

    for name, df in assay_inputs.items():
        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                f"The input `{name}_df` must be a pandas DataFrame."
            )

    if ((not isinstance(value_col, str)) or
        (value_col not in T.get_args(DescriptiveStatistic))):
        raise TypeError(
            f"The input `value_col` must be one of "
            f"{T.get_args(DescriptiveStatistic)}. Received: {value_col!r}"
        )

    collated_df = base_df[["accession"]].copy()

    for assay_name, assay_df in assay_inputs.items():
        assay_subset = assay_df[["accession", value_col]].rename(
            columns={value_col: assay_name}
        )

        collated_df = pd.merge(
            collated_df,
            assay_subset,
            on="accession",
            how="left"
        )

    return collated_df


def _generate_collated_header(statistic_name: DescriptiveStatistic) -> str:
    """Generates a formatted CSV header block for a collated assay statistics file.

    The header includes a title, a description of the dataset, and column
    descriptions specific to the statistic being collated.

    Args:
        statistic_name: The name of the statistic being collated.

    Returns:
        A formatted string containing the CSV comment header.

    Raises:
        TypeError: If `statistic_name` is an invalid type or unrecognised
            statistic.
    """

    if ((not isinstance(statistic_name, str)) or
        (statistic_name not in T.get_args(DescriptiveStatistic))):
        raise TypeError(
            f"The input `statistic_name` must be one of "
            f"{T.get_args(DescriptiveStatistic)}. Received: {statistic_name!r}"
        )

    stat_map = {
        "replicates": "number of replicates",
        "mean": "mean",
        "std": "standard deviation",
        "min": "minimum",
        "median": "median",
        "max": "maximum",
    }
    long_name = stat_map[statistic_name].lower()

    title = f"Aggregated {long_name} reaction velocities (MaxV)."
    stat_description = (
            f"{long_name} MaxV observed across all replicates for pNP-ester "
            "assays performed"
        )
    all_data = " All values are reported in mOD/min."
    column_name = f"{long_name.capitalize()} MaxV from"
    units = " (mOD/min)"

    if statistic_name == "std":
        title = f"Aggregated {long_name} of reaction velocities (MaxV)."
        stat_description = stat_description.replace("MaxV", "of the MaxV")
        column_name = f"{long_name.capitalize()} of MaxV from"
    elif statistic_name == "replicates":
        title = "Aggregated number of replicates for reaction velocity (MaxV) assays."
        stat_description = (
            "number of replicates performed for each pNP-ester assay conducted"
        )
        all_data = ""
        column_name = "Number of replicates for"
        units = ""

    description = _format_paragraph(
        """\
        This file consolidates the {stat_description} on the PpEST-like clade of
        SGNH-hydrolases. Each column (excluding 'accession') represents a
        specific assay condition.{all_data}""".format(
            stat_description=stat_description,
            all_data=all_data,
        )
    )

    header = r"""
    # {title}
    #
    {description}
    #
    # Column description:
    #
    #     accession:    NCBI accession number (e.g., 'WP_003460012.1').
    #     acetate:      {column_name} the pNP-acetate assay{units}.
    #     butyrate:     {column_name} the pNP-butyrate assay{units}.
    #     octanoate:    {column_name} the pNP-octanoate assay{units}.
    #     butyrate_60c: {column_name} the pNP-butyrate assay after 10-minute
    #                   incubation at 60 °C{units}.
    #     butyrate_90c: {column_name} the pNP-butyrate assay after 10-minute
    #                   incubation at 90 °C{units}.
    #
    """
    header = textwrap.dedent(header[1:]).format(
        title=title,
        description=description,
        column_name=column_name,
        units=units,
    )

    return header


def collated_assay_statistics_to_csv(
    target: str | pathlib.Path,
    statistic_name: DescriptiveStatistic,
    df_collated_statistic: pd.DataFrame,
) -> None:
    """Exports a collated assay statistic dataset to a CSV file.

    This function generates a specific header based on the statistic name and
    writes the collated DataFrame to the target path.

    Args:
        target: The file path where the processed CSV will be saved.
        statistic_name: The name of the statistic being collated.
        df_collated_statistic: A `pd.DataFrame` containing the collated assay
            statistics.

    Raises:
        IOError: If the parent directory of `target` does not exist.
        TypeError: If any input is an invalid type.
    """

    header = _generate_collated_header(statistic_name)
    export_dataframe(
        target,
        header,
        df_collated_statistic,
    )
