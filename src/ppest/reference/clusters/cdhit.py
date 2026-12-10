"""Functions for parsing and exporting CD-HIT sequence clusters.

This module provides the logic for reading CD-HIT `.clstr` files, standardising
accession numbers, and exporting the resulting cluster assignments to CSV
format.
"""

# Standard library imports.
import os
import re
import textwrap

# Third party imports.
import pandas as pd

# Local application/library specific imports.
from ..utils import _format_paragraph, export_dataframe


def _parse_cdhit_clstr(file_path: str | os.PathLike) -> dict[int, list[str]]:
    """Parses a CD-HIT `.clstr` file to extract cluster members.

    Args:
        file_path: The path to the source `.clstr` file.

    Returns:
        A mapping of cluster identifiers to their member sequence accessions.
    """

    clusters = {}
    current_cluster_id = -1

    # This regex will look for '>WP_', followed by 9 digits, a dot, and one or
    # more digits. The search will stop at the next non-digit. A capture group
    # is used to return only the ID.
    seq_id_regex = re.compile(r">(\bWP_\d{9}\.\d+)")

    with open(file_path, 'r') as f:
        for line in f:

            # Start new cluster.
            if line.startswith(">Cluster"):
                current_cluster_id = int(line.strip().split()[-1])
                clusters[current_cluster_id] = []

            # Add sequence to cluster.
            else:
                cluster_number, member = line.split("\t")
                assert int(cluster_number) == len(clusters[current_cluster_id])
                match = seq_id_regex.search(member)
                if match:
                    seq_id = match.group(1)
                    clusters[current_cluster_id].append(seq_id)

    return clusters


def _clusters_to_dataframe(clusters: dict[int, list[str]]) -> pd.DataFrame:
    """Converts a mapping of CD-HIT clusters into a `pd.DataFrame`.

    Args:
        clusters: A mapping of cluster identifiers to lists of sequence
            accession numbers.

    Returns:
        A sorted `pd.DataFrame` containing the sequence accessions and their
        assigned cluster IDs.
    """

    records = []
    for cluster_id, sequence_ids in clusters.items():
        for seq_id in sequence_ids:
            records.append({'accession': seq_id, 'cluster': cluster_id})

    df = pd.DataFrame(records)
    return df.sort_values(by="accession", ignore_index=True)


def load_cdhit_clusters(file_path: str | os.PathLike) -> pd.DataFrame:
    """Loads a CD-HIT `.clstr` file into a `pd.DataFrame`.

    Args:
        file_path: The path to the source `.clstr` file.

    Returns:
        A sorted `pd.DataFrame` containing sequence accessions and their
        assigned cluster IDs.

    Raises:
        FileNotFoundError: If the specified file does not exist.
    """

    if not os.path.isfile(file_path):
        msg = f"The path '{file_path}' is not a file."
        raise FileNotFoundError(msg)

    clusters_dict = _parse_cdhit_clstr(file_path)
    return _clusters_to_dataframe(clusters_dict)


def _generate_cdhit_clusters_header(
    n_clusters: int,
    min_id: int,
    max_id: int,
) -> str:
    """Generates a formatted CSV header block for CD-HIT cluster data.

    The header includes a title, a description of the clustering parameters
    (specifically the 40% threshold), summary statistics for the clusters
    identified, and column definitions.

    Args:
        n_clusters: The total number of clusters identified.
        min_id: The minimum cluster ID assigned.
        max_id: The maximum cluster ID assigned.

    Returns:
        A formatted string containing the CSV comment header.
    """

    title = (
        "CD-HIT sequence clusters for the PpEST-like clade of SGNH-hydrolases."
    )

    description = _format_paragraph(
        """\
        This file contains the results of CD-HIT clustering for sequences from
        the PpEST-like clade of SGNH-hydrolases, performed at a 40% sequence
        identity threshold. A total of {n_clusters} clusters were identified,
        with IDs assigned from {min_id} to {max_id}. Each sequence is assigned
        to a cluster based on its similarity to other sequences. Sequences not
        assigned to a cluster by CD-HIT are assigned a cluster ID of -1.
        """.format(
            n_clusters=n_clusters,
            min_id=min_id,
            max_id=max_id,
        )
    )

    header = r"""
    # {title}
    #
    {description}
    #
    # Column description:
    #
    #     accession: NCBI accession number (e.g., 'WP_003460012.1').
    #     cluster:   The cluster number assigned to the sequence. A value of -1
    #                indicates the sequence was not assigned to any cluster.
    #
    """
    header = textwrap.dedent(header[1:]).format(
        title=title,
        description=description,
    )

    return header


def cdhit_cluster_to_csv(
    target: str | os.PathLike,
    dataframe: pd.DataFrame,
    n_clusters: int,
    min_id: int,
    max_id: int,
) -> None:
    """Exports CD-HIT cluster data to a CSV file.

    This function generates a specific header block based on the clustering
    parameters and writes the provided `pd.DataFrame` to the target path.

    Args:
        target: The file path where the processed CSV will be saved.
        dataframe: A `pd.DataFrame` containing the cluster information.
        n_clusters: The total number of clusters identified.
        min_id: The minimum cluster ID assigned.
        max_id: The maximum cluster ID assigned.
    """
    header = _generate_cdhit_clusters_header(n_clusters, min_id, max_id)
    export_dataframe(target, header, dataframe)
