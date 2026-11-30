"""Utility functions for reading and processing FASTA sequence files.

This module provides helpers for loading sequence data into pandas DataFrames
and performing common sequence modifications.
"""

# Standard library imports.
import os
import pathlib
import typing as T

# Third party imports.
import Bio.SeqIO
import pandas as pd


SortByOption = T.Literal["id", "sequence"]


def load_fasta_to_dataframe(fasta_path: str | pathlib.Path) -> pd.DataFrame:
    """Loads sequences from a FASTA file into a `pd.DataFrame`.

    Args:
        fasta_path: The file path to the FASTA file.

    Returns:
        A `pd.DataFrame` with the following columns:
            - 'ID': The sequence identifier.
            - 'Sequence': The amino acid sequence as a string.

    Raises:
        FileNotFoundError: If the specified file does not exist.
    """

    if not os.path.isfile(fasta_path):
        msg = f"The input file does not exist: {fasta_path}."
        raise FileNotFoundError(msg)

    records = list(Bio.SeqIO.parse(fasta_path, "fasta"))
    data = [{
        "ID": record.id,
        "Sequence": str(record.seq)
    } for record in records]

    return pd.DataFrame(data)


def add_M_to_sequence(df: pd.DataFrame) -> pd.DataFrame:
    """Prefixes every sequence in the dataset with the character 'M'.

    This function modifies the provided `pd.DataFrame` by prepending 'M' to
    every string in the 'Sequence' column.

    Args:
        df: The `pd.DataFrame` containing sequence data (must include a
            'Sequence' column).

    Returns:
        The modified `pd.DataFrame` instance.
    """

    df["Sequence"] = "M" + df["Sequence"]
    return df
