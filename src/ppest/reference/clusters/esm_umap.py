"""Functions for generating and exporting ESM-UMAP clusters.

This module provides the logic for creating standardised CSV headers and
exporting spectral clustering labels and 2D UMAP projections to file.
"""

# Standard library imports.
import pathlib
import textwrap

# Third party imports.
import pandas as pd

# Local application/library specific imports.
from ..utils import _format_paragraph, export_dataframe


def _generate_esm_umap_clusters_header() -> str:
    """Generates a formatted CSV header block for ESM-UMAP cluster data.

    The header includes a title, a description of the spectral clustering and
    UMAP projection methodology, and detailed column definitions for the
    resulting coordinates and cluster labels.

    Returns:
        A formatted string containing the CSV comment header.
    """

    title = (
        "ESM-UMAP clusters and 2D projection for the PpEST-like "
        "clade of SGNH-hydrolases."
    )

    description = _format_paragraph(
        """\
        This file contains spectral clustering labels for the ESM2 embeddings of
        the PpEST-like clade of SGNH-hydrolases. It also includes the same ESM2
        embeddings projected down to a 2D manifold for visualisation.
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
    #     cluster:   The cluster ID assigned by Spectral Clustering.
    #     x:         The x-coordinate in the 2D UMAP projection.
    #     y:         The y-coordinate in the 2D UMAP projection.
    #
    """
    header = textwrap.dedent(header[1:]).format(
        title=title,
        description=description,
    )

    return header


def esm_umap_clusters_to_csv(
    target: str | pathlib.Path,
    dataframe: pd.DataFrame,
) -> None:
    """Exports ESM-UMAP cluster data to a CSV file.

    This function generates a descriptive header block and writes the provided
    `pd.DataFrame` containing spectral cluster labels and UMAP coordinates to
    the target path.

    Args:
        target: The file path where the processed CSV will be saved.
        dataframe: A `pd.DataFrame` containing the cluster information (must
            include 'accession', 'cluster', 'x', and 'y' columns).

    Raises:
        TypeError: If any input is an invalid type.
        ValueError: If the DataFrame columns do not match the expected format.
    """
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("The input `dataframe` must be a pandas DataFrame.")

    required_cols = ["accession", "cluster", "x", "y"]
    if not tuple(dataframe.columns) == tuple(required_cols):
        raise ValueError(
            f"DataFrame must contain the following columns: {required_cols}"
        )

    header = _generate_esm_umap_clusters_header()
    export_dataframe(target, header, dataframe)
