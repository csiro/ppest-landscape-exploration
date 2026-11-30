"""Functions for loading, processing, and exporting PpEST sequence data.

This module provides the logic for merging non-aligned and aligned FASTA files,
standardising sequence identifiers, and exporting canonical reference datasets.
"""

# Standard library imports.
import os
import pathlib
import textwrap
import typing as T

# Third party imports.
import pandas as pd

# Local application/library specific imports.
from .io.fasta import load_fasta_to_dataframe
from .utils import _format_paragraph, export_dataframe


SortByOption = T.Literal["id", "sequence"]


AHMED_REFERENCE = \
"""\
#     {authors}
#     {title}
#     Protein Science. 2026 Jan;35(1):e70402.
#     https://doi.org/10.1002/pro.70402
""".format(
    authors=(
        "Ahmed, F. H., Esquirol, L., Royan, S., Birgan, M. M., French, N. G., "
        "Newton, S., Caputo, A. T., & Scott, C."
    ),
    title=(
        "Disordered N-termini enhance the thermostability of SGNH-hydrolase "
        "family polyesterases"
    ),
).strip()


def load_ppEST(
    ppEST_nonaligned_path: str | os.PathLike,
    ppEST_aligned_path: str | os.PathLike,
    sort_by: T.Optional[SortByOption] = None,
) -> pd.DataFrame:
    """Loads the PpEST clade from non-aligned and aligned FASTA files.

    Args:
        ppEST_nonaligned_path: Path to the FASTA file containing non-aligned
            PpEST sequences.
        ppEST_aligned_path: Path to the FASTA file containing aligned PpEST
            sequences.
        sort_by: Specifies the column to sort the `pd.DataFrame` by. If `None`,
            the ordering from the non-aligned file is retained.

    Returns:
        A `pd.DataFrame` containing the merged PpEST sequence data.

    Raises:
        FileNotFoundError: If either of the provided paths does not exist.
        TypeError: If `sort_by` is an invalid type.
        ValueError: If `sort_by` is an unrecognised value.
    """

    if sort_by is not None:
        if not isinstance(sort_by, str):
            raise TypeError(
                "The input `sort_by` must be a string or None. "
                f"Received: {sort_by!r} of type {type(sort_by).__name__}."
            )
        if sort_by.lower() not in T.get_args(SortByOption):
            raise ValueError(
                "The input `sort_by` must be one of "
                f"{T.get_args(SortByOption)} (case-insensitive), or None. "
                f"Received: {sort_by!r}."
            )
        sort_by = sort_by.lower()
    else:
        sort_by = None

    # Load sequence information.
    ppEST_nonaligned = load_fasta_to_dataframe(ppEST_nonaligned_path)
    ppEST_aligned = load_fasta_to_dataframe(ppEST_aligned_path)
    assert len(ppEST_nonaligned) == len(ppEST_aligned)
    assert len(ppEST_nonaligned) == len(set(ppEST_nonaligned["ID"]))
    assert set(ppEST_nonaligned["ID"]) == set(ppEST_aligned["ID"])

    # Merge non-aligned and aligned sequence data.
    ppEST = pd.merge(
        ppEST_nonaligned,
        ppEST_aligned,
        on=["ID"],
    )
    assert len(ppEST) == len(ppEST_nonaligned) == len(ppEST_aligned)
    assert len(ppEST) == len(set(ppEST["ID"]))
    assert set(ppEST["ID"]) == set(ppEST_nonaligned["ID"])

    # Extract the accession number from the fasta file ID field.
    ppEST["ID"] = ppEST["ID"].str.extract(r"^'?(WP_\d+\.\d+)")

    # Make joined columns more readable.
    ppEST = ppEST.rename(
        columns={
            "Sequence_x": "Sequence",
            "Sequence_y": "Aligned",
        }
    )

    # Ensure aligned sequences match the non-aligned sequences.
    stripped = ppEST["Aligned"].str.replace("-", "", regex=False)
    assert ppEST["Sequence"].equals(stripped)

    # Standardise sequence prefix.
    ppEST["Sequence"] = "M" + ppEST["Sequence"]

    if sort_by == "id":
        ppEST = ppEST.sort_values(by="ID").reset_index(drop=True)

    elif sort_by == "sequence":
        ppEST = ppEST.sort_values(by="Sequence").reset_index(drop=True)

    return ppEST


def _generate_sequences_header() -> str:
    """Generates a formatted CSV header block for the sequence dataset.

    The header includes a title, a detailed description of the sequences within
    the dataset (including their origin and structure), a publication reference,
    and column definitions.

    Returns:
        A formatted string containing the CSV comment header.
    """

    title = "Sequences for the PpEST-like clade of SGNH-hydrolases."

    description = _format_paragraph(
        """\
        This dataset contains sequences of bacterial polyesterases belonging to
        the SGNH-hydrolase superfamily, specifically identified as homologs of
        the PBAT-degrading enzyme PpEST from Pseudomonas oleovorans. The
        collection focuses on enzymes from thermophilic bacteria, such as
        Chloracidobacterium thermophilum and Rhodothermus profundi, which
        demonstrate hydrolysis activity against polyesters including PBAT and
        PBSA. Notably, the dataset includes both full-length wild-type sequences
        and engineered N-terminal truncations used to characterise a novel
        thermal stabilisation mechanism mediated by intrinsically disordered
        regions.
        """
    )

    header = r"""
    # {title}
    #
    {description}
    #
    # For further details, please refer to:
    #
    {publication}
    #
    # Column description:
    #
    #     accession: NCBI accession number (e.g., 'WP_003460012.1').
    #     sequence:  Amino acid sequence.
    #
    """
    header = textwrap.dedent(header[1:]).format(
        title=title,
        description=description,
        publication=AHMED_REFERENCE,
    )

    return header


def sequences_to_csv(
    target: str | pathlib.Path,
    dataframe: pd.DataFrame,
) -> None:
    """Exports canonical PpEST sequences to a CSV file.

    This function generates a descriptive header block explaining the sequence
    collection and writes the accession numbers and sequence data to the target
    path.

    Args:
        target: The file path where the processed CSV will be saved.
        dataframe: A `pd.DataFrame` containing the canonical sequence data.

    Raises:
        IOError: If the parent directory of `target` does not exist.
        TypeError: If any input is an invalid type.
    """

    if not isinstance(target, (str, pathlib.Path)):
        raise TypeError("The input `target` must be a string or path object.")

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("The input `dataframe` must be a pandas DataFrame.")

    target_path = pathlib.Path(target)
    if not target_path.parent.exists():
        raise IOError(
            f"The parent directory of '{target}' does not exist: "
            f"'{target_path.parent}'."
        )

    header = _generate_sequences_header()
    export_dataframe(
        target,
        header,
        dataframe[["accession", "sequence"]],
    )


def _generate_aligned_sequences_header(sequence_target_filename: str) -> str:
    """Generates a formatted CSV header block for aligned sequences.

    The header includes a title, a description of the alignment methodology, a
    cross-reference to the unaligned sequence source file, and column
    definitions.

    Args:
        sequence_target_filename: The filename of the corresponding unaligned
            sequence file (to be referenced in the header).

    Returns:
        A formatted string containing the CSV comment header.
    """

    title = (
        "Multiple sequence alignment for the PpEST-like clade of "
        "SGNH-hydrolases."
    )

    paragraph_1 = _format_paragraph(
        """\
        This dataset contains the multiple sequence alignment (MSA) for the
        PpEST-like clade of SGNH-hydrolases. This alignment is derived from the
        unaligned sequences located in the file:
        """
    )

    paragraph_2 = _format_paragraph(
        """\
        The alignment was generated using MUSCLE and MAFFT.
        """
    )

    header = r"""
    # {title}
    #
    {paragraph_1}
    #
    #     ./{target}
    #
    {paragraph_2}
    #
    # For further details, please refer to:
    #
    {publication}
    #
    # Column description:
    #
    #     accession:        NCBI accession number (e.g., 'WP_003460012.1').
    #     aligned_sequence: Aligned amino acid sequence (gaps denoted by "-").
    #
    """
    header = textwrap.dedent(header[1:]).format(
        title=title,
        paragraph_1=paragraph_1,
        target=sequence_target_filename,
        paragraph_2=paragraph_2,
        publication=AHMED_REFERENCE,
    )

    return header


def aligned_sequences_to_csv(
    target: str | pathlib.Path,
    dataframe: pd.DataFrame,
    sequence_target_filename: str | pathlib.Path,
) -> None:
    """Exports aligned PpEST sequences to a CSV file.

    This function generates a descriptive header block referencing the source
    unaligned sequences and writes the accession numbers and aligned sequence
    data to the target path.

    Args:
        target: The file path where the processed CSV will be saved.
        dataframe: A `pd.DataFrame` containing canonical sequence data (must
            include 'accession' and 'aligned_sequence' columns).
        sequence_target_filename: The filename or path of the unaligned sequence
            file to be referenced in the CSV header.

    Raises:
        IOError: If the parent directory of `target` does not exist.
        TypeError: If any input is an invalid type.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("The input `dataframe` must be a pandas DataFrame.")

    if not isinstance(target, (str, pathlib.Path)):
        raise TypeError("The input `target` must be a string or path object.")

    if not isinstance(sequence_target_filename, (str, pathlib.Path)):
        raise TypeError(
            "The input `sequence_target_filename` must be a string or path "
            "object."
        )

    target_path = pathlib.Path(target)
    if not target_path.parent.exists():
        raise IOError(
            f"The parent directory of '{target}' does not exist: "
            f"'{target_path.parent}'."
        )

    header = _generate_aligned_sequences_header(sequence_target_filename)
    export_dataframe(
        target,
        header,
        dataframe[["accession", "aligned_sequence"]],
    )
