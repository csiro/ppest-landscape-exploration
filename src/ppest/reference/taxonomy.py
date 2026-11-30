"""Functions for fetching and correcting taxonomic information from NCBI.

This module provides the logic for retrieving protein metadata via the Entrez
utility, applying curated corrections to inconsistent taxonomic lineages, and
exporting canonical reference datasets.
"""

# Standard library imports.
import pathlib
import textwrap
import time
import typing as T

# Third party imports.
import Bio.Entrez
import Bio.SeqIO
import numpy as np
import pandas as pd

# Local application/library specific imports.
from .utils import _format_paragraph, export_dataframe


def batch_accessions(
    accessions: list[str],
    batch_size: int = 500,
) -> T.Iterator[list[str]]:
    """Yields successive chunks of accession numbers from a list.

    Args:
        accessions: The list of accession numbers to chunk.
        batch_size: The maximum size of each chunk.

    Yields:
        A list of accession numbers with a maximum length of `batch_size`.
    """

    for i in range(0, len(accessions), batch_size):
        yield accessions[i:i + batch_size]


def _fetch_taxonomy_batch(
    batch: list[str],
    email: str,
) -> list[dict[str, T.Any]]:
    """Fetches taxonomy information for a batch of accession numbers via NCBI Entrez.

    Args:
        batch: The list of protein accession numbers to process.
        email: The user's email address required for NCBI Entrez access.

    Returns:
        A list of dictionaries. Each dictionary contains the 'id' (accession),
        'scientific_name', 'taxonomy', and 'taxid' for a protein. An empty list
        is returned if a network or parsing error occurs.
    """

    print(f"    Fetching batch of {len(batch)} accessions...")
    Bio.Entrez.email = email
    try:
        handle = Bio.Entrez.efetch(
            db="protein",
            id=batch,
            rettype="gb",
            retmode="text",
        )

        records = Bio.SeqIO.parse(handle, "gb")
        results = []

        for record in records:
            accession = record.id
            scientific_name = record.annotations.get("organism", "Unknown")
            taxonomy = "; ".join(record.annotations.get("taxonomy", []))
            taxid = None

            for feature in record.features:
                if feature.type == "source":
                    db_xrefs = feature.qualifiers.get("db_xref", [])
                    for xref in db_xrefs:
                        if xref.startswith("taxon:"):
                            taxid = xref.split(":")[1]
                            break

            results.append({
                "id": accession,
                "taxid": taxid,
                "scientific_name": scientific_name,
                "taxonomy": taxonomy
            })

        return results

    except Exception as e:
        print(f"Error fetching batch: {e}")
        return []


def fetch_taxonomy_for_accessions(
    accessions: list[str],
    email: str,
    batch_size: int = 500,
) -> pd.DataFrame:
    """Fetches and assembles taxonomy information for multiple accessions.

    This function chunks the input list of accessions, retrieves metadata for
    each batch via NCBI Entrez, and consolidates the results into a single
    standardised dataset. It incorporates a delay between requests to respect
    NCBI rate limits.

    Args:
        accessions: The list of protein accession numbers to process.
        email: The user's email address required for NCBI Entrez access.
        batch_size: The number of accessions to fetch in each batch.

    Returns:
        A `pd.DataFrame` containing the aggregated taxonomy metadata,
        standardised with integer taxids.
    """

    all_results = []
    total_batches = (len(accessions) + batch_size - 1) // batch_size
    for i, batch in enumerate(batch_accessions(accessions, batch_size)):
        print(f"Processing batch {i + 1}/{total_batches}...")
        result = _fetch_taxonomy_batch(batch, email)
        all_results.extend(result)

        # Respect NCBI rate limits.
        time.sleep(1)

    taxonomy_df = pd.DataFrame(all_results)
    taxonomy_df["taxid"] = taxonomy_df["taxid"].astype(int)

    return taxonomy_df


def update_taxonomy_entry(
    taxonomy_df: pd.DataFrame,
    *,
    original_scientific_name: str,
    original_taxid: int,
    new_scientific_name: T.Optional[str] = None,
    new_taxid: T.Optional[int] = None,
    new_taxonomy: T.Optional[str] = None,
) -> pd.DataFrame:
    """Updates specific taxonomy entries based on scientific name and tax ID.

    This function identifies rows matching the provided original name and ID,
    verifies that they refer to the same set of records, and applies the
    requested updates.

    Args:
        taxonomy_df: The `pd.DataFrame` containing taxonomy metadata.
        original_scientific_name: The scientific name to search for.
        original_taxid: The tax ID used to verify the record selection.
        new_scientific_name: The new scientific name to assign.
        new_taxid: The new tax ID to assign.
        new_taxonomy: The new taxonomy string to assign.

    Returns:
        The modified `pd.DataFrame` with the updated entries.

    Raises:
        AssertionError: If the rows identified by the scientific name do not
            match the rows identified by the tax ID.
    """

    # Find rows matching the original scientific name and tax ID.
    name_idx = taxonomy_df["scientific_name"] == original_scientific_name
    taxid_idx = taxonomy_df["taxid"] == original_taxid

    # Verify that the indices found by name and taxid are identical.
    error_msg = (
        f"Mismatch between scientific name '{original_scientific_name}' "
        f"and taxid '{original_taxid}'"
    )
    assert np.array_equal(name_idx, taxid_idx), error_msg

    # Update the scientific name and taxid for the matched rows.
    if new_scientific_name is not None:
        taxonomy_df.loc[name_idx, "scientific_name"] = new_scientific_name

    # Update the taxonomy ID.
    if new_taxid is not None:
        taxonomy_df.loc[name_idx, "taxid"] = new_taxid

    # Update the taxonomy string.
    if new_taxonomy is not None:
        taxonomy_df.loc[name_idx, "taxonomy"] = new_taxonomy

    return taxonomy_df


def replace_taxonomy_string(
    df: pd.DataFrame,
    old_string: str,
    new_string: str,
) -> pd.DataFrame:
    """Replaces a specific substring within the 'taxonomy' column.

    Args:
        df: The input `pd.DataFrame`.
        old_string: The substring to search for.
        new_string: The string to replace `old_string` with.

    Returns:
        A copy of the `pd.DataFrame` with the replacements applied.
    """

    df_copy = df.copy()
    df_copy["taxonomy"] = df_copy["taxonomy"].str.replace(
        old_string,
        new_string,
        regex=False,
    )

    return df_copy

def apply_taxonomy_corrections(taxonomy_df: pd.DataFrame) -> pd.DataFrame:
    """Applies curated corrections to the taxonomy metadata.

    This function executes a series of hard-coded updates and string
    replacements to standardise inconsistent or incorrect taxonomic lineages
    identified in the source data.

    Args:
        taxonomy_df: The `pd.DataFrame` containing fetched taxonomy metadata.

    Returns:
        A copy of the `pd.DataFrame` with corrections applied.
    """

    df = taxonomy_df.copy()

    df = update_taxonomy_entry(
        df,
        original_scientific_name="Brucella/Ochrobactrum group",
        original_taxid=2826938,
        new_scientific_name="Brucella",
        new_taxid=234,
        new_taxonomy=(
            "Bacteria; Pseudomonadati; Pseudomonadota; Alphaproteobacteria; "
            "Hyphomicrobiales; Brucellaceae; Brucella/Ochrobactrum group"
        ),
    )

    df = update_taxonomy_entry(
        df,
        original_scientific_name="Citrobacter europaeus",
        original_taxid=1914243,
        new_scientific_name="Citrobacter",
        new_taxid=544,
        new_taxonomy=(
            "Bacteria; Pseudomonadati; Pseudomonadota; Gammaproteobacteria; "
            "Enterobacterales; Enterobacteriaceae"
        ),
    )

    replacements = [
        "Sphingobiaceae",
        "Sphingorhabdaceae",
        "Sphingopyxidaceae",
        "Rhizorhabdaceae"
    ]

    for r in replacements:
        df = replace_taxonomy_string(
            df,
            r,
            "Sphingomonadaceae",
        )

    df = replace_taxonomy_string(
        df,
        "Sphingomonadales; Sphingomicrobiaceae; Allosphingosinicella",
        "Sphingomonadales; Sphingomonadaceae; Allosphingosinicella",
    )

    df = replace_taxonomy_string(
        df,
        "Sphingomonadales; Sphingomonadaceae; Edaphosphingomonas",
        "Sphingomonadales; Rhizorhabdaceae; Edaphosphingomonas",
    )
    return df


def _generate_taxonomy_header() -> str:
    """Generates a formatted CSV header block for the taxonomy dataset.

    The header includes a title, a description of the protein classifications,
    and detailed column descriptions for the taxonomic metadata.

    Returns:
        A formatted string containing the CSV comment header.
    """

    title = "Taxonomic information for the PpEST-like clade of SGNH-hydrolases."

    description = _format_paragraph(
        """\
        This dataset provides taxonomic classifications for protein accessions
        belonging to the PpEST-like clade of SGNH-hydrolases. Each entry
        includes the NCBI accession, scientific name, full lineage taxonomy
        string, and NCBI Taxonomy ID.
        """
    )

    header = r"""
    # {title}
    #
    {description}
    #
    # Column description:
    #
    #     accession:       NCBI accession number (e.g., 'WP_003460012.1').
    #     taxid:           NCBI Taxonomy ID.
    #     scientific_name: Scientific name of the organism.
    #     taxonomy:        Full taxonomic lineage (e.g., "Bacteria; ...; Genus").
    #
    """
    header = textwrap.dedent(header[1:]).format(
        title=title,
        description=description,
    )

    return header


def taxonomy_to_csv(
    target: str | pathlib.Path,
    taxonomy_df: pd.DataFrame,
) -> None:
    """Exports taxonomic information to a CSV file.

    This function standardises the accession column name, generates a
    descriptive header block explaining the metadata, and writes the results to
    the target path.

    Args:
        target: The file path where the processed CSV will be saved.
        taxonomy_df: A `pd.DataFrame` containing the taxonomy metadata.

    Raises:
        IOError: If the parent directory of `target` does not exist.
        TypeError: If any input is an invalid type.
    """
    if not isinstance(taxonomy_df, pd.DataFrame):
        raise TypeError("The input `taxonomy_df` must be a pandas DataFrame.")

    if not isinstance(target, (str, pathlib.Path)):
        raise TypeError("The input `target` must be a string or path object.")

    target_path = pathlib.Path(target)
    if not target_path.parent.exists():
        raise IOError(
            f"The parent directory of '{target}' does not exist: "
            f"'{target_path.parent}'."
        )

    header = _generate_taxonomy_header()
    export_dataframe(
        target,
        header,
        taxonomy_df.rename(columns={"id": "accession"}),
    )
