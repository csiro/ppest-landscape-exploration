import pathlib
import typing as T

import numpy as np
import pandas as pd

import sklearn.cluster
import scipy.spatial

import matplotlib
import matplotlib.axes
import matplotlib.patches
import matplotlib.pyplot as plt


def savefig(
    fig: matplotlib.figure.Figure,
    fname: str | pathlib.Path,
    dpi: int = 300,
    bbox_inches: str | None = "tight",
    transparent: bool = False,
) -> None:
    """Save a Matplotlib figure to a file.

    This is a thin wrapper around `fig.savefig` that sets standard publication-
    quality defaults, such as a high DPI and tight bounding box to prevent
    clipping.

    Args:
        fig: The Matplotlib figure object to save.
        fname: Path or filename where the figure will be saved.
        dpi: Resolution in dots per inch. Defaults to 300 for high quality.
        bbox_inches: Bounding box in inches. 'tight' (default) ensures all
            elements fit within the frame.
        transparent: If True, the background of the figure will be
            transparent. Defaults to False.
    """

    fig.savefig(
        fname,
        dpi=dpi,
        bbox_inches=bbox_inches,
        transparent=transparent,
    )


def compare_densities(
    ax: matplotlib.axes.Axes,
    xs: T.Iterable[np.typing.ArrayLike],
    density: bool = True,
    **kwargs: T.Any,
) -> None:
    """Plot side-by-side histograms for one or more 1D datasets.

    Args:
        ax: Matplotlib axes to draw on.
        xs: One or more 1D numeric datasets (e.g. arrays, lists, or Series).
            NaNs are automatically dropped.
        density: If True, the first element of the return tuple will be the
            counts normalised to form a probability density.
        **kwargs: Keyword arguments passed to `ax.hist` (e.g., `bins`, `label`).
    """

    # Clean/validate inputs.
    cleaned: list[np.ndarray] = []
    for x in xs:
        arr = np.asarray(x, dtype=float)
        arr = arr[np.isfinite(arr)]
        cleaned.append(arr)

    # Side-by-side histogram bars.
    ax.hist(
        cleaned,
        density=density,
        histtype="bar",
        stacked=False,
        **kwargs,
    )

    ax.grid(True, axis="both", linestyle=":")
    ax.legend()


def plot_mean_vs_std_grid(
    df: pd.DataFrame,
) -> tuple[matplotlib.figure.Figure, np.ndarray]:
    """Plot a grid of mean vs standard deviation for all five pNP assays.

    This function creates a 2x3 grid of scatter plots comparing the mean and
    standard deviation of reaction velocities for Acetate, Butyrate (at three
    temperatures), and Octanoate.

    Args:
        df: A DataFrame containing the assay data. It must contain columns
            for each assay (e.g., 'acetate') and its corresponding standard
            deviation (e.g., 'acetate_std').

    Returns:
        A tuple containing:
            - fig: The Matplotlib Figure object.
            - axs: A 1D array of Matplotlib Axes objects.
    """

    # Define the assay names which correspond to column prefixes
    assays = [
        "acetate",
        "butyrate",
        "octanoate",
        "butyrate_60c",
        "butyrate_90c",
    ]

    # Map column prefixes to plot titles
    assay_titles = {
        "acetate": "pNP acetate",
        "butyrate": "pNP butyrate",
        "octanoate": "pNP octanoate",
        "butyrate_60c": "60c pNP butyrate",
        "butyrate_90c": "90c pNP butyrate",
    }

    # Check that all required columns are present
    for assay in assays:
        mean_col = assay
        std_col = f"{assay}_std"

        assert mean_col in df.columns, \
            f"Required column '{mean_col}' not found in DataFrame."

        assert std_col in df.columns, \
            f"Required column '{std_col}' not found in DataFrame."

    nrows, ncols = 2, 3
    figsize = 3 * np.array((2*ncols, 2*nrows))
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, dpi=100)
    axs = axs.flatten()

    # Plot each assay
    for i, assay in enumerate(assays):
        ax = axs[i]
        mean_col = assay
        std_col = f"{assay}_std"

        x = df[mean_col]
        y = df[std_col]

        finite_mask = np.isfinite(x) & np.isfinite(y)
        ax.plot(x[finite_mask], y[finite_mask], ".", alpha=0.7)
        ax.set_title(assay_titles[assay])

    # Set identical axes for all subplots
    for ax in axs:
        ax.set_xlabel("Mean Max V")
        ax.set_ylabel("Std Dev Max V")
        ax.set_xlim([-100, 3000])
        ax.set_ylim([-10, 600])
        ax.grid()

    # Hide any unused subplots
    for k in range(len(assays), len(axs)):
        axs[k].axis("off")

    fig.subplots_adjust(wspace=0.25, hspace=0.25)

    return fig, axs


def pairplot(
    df: pd.DataFrame,
    x_lim: T.Optional[tuple[float, float]] = None,
    y_lim: T.Optional[tuple[float, float]] = None,
    hue: T.Optional[np.typing.ArrayLike] = None,
    vmin: T.Optional[float] = None,
    vmax: T.Optional[float] = None,
    palette: str = "magma",
    cbar_label: T.Optional[str] = None,
    alpha: float = 0.5,
    marker: str = ".",
    figsize_per_plot: float = 3.0,
) -> tuple[
    matplotlib.figure.Figure,
    np.ndarray,
    T.Optional[matplotlib.colorbar.Colorbar]
]:
    """Create a pairplot (scatter matrix) of numeric columns in a DataFrame.

    This function generates a grid of scatter plots for all numeric columns in
    the input DataFrame. The upper triangle is left empty. If `hue` is provided,
    points are coloured based on its values and a colorbar is added.

    Args:
        df: The DataFrame to plot. Only numeric columns will be included.
        x_lim: Optional (min, max) limits for the x-axes.
        y_lim: Optional (min, max) limits for the y-axes.
        hue: Optional array-like object of the same length as `df` used to
            colour the points.
        vmin: Minimum value for the colour scale. Calculated from `hue` if None.
        vmax: Maximum value for the colour scale. Calculated from `hue` if None.
        palette: The name of the Matplotlib colourmap to use.
        cbar_label: The label for the colorbar.
        alpha: The transparency of the points.
        marker: The marker style for the scatter plots.
        figsize_per_plot: The size (in inches) of each individual subplot.

    Returns:
        A tuple containing:
            - fig: The Matplotlib Figure object.
            - axs: A 2D array of Matplotlib Axes objects.
            - cbar: The Matplotlib Colorbar object (or None if `hue` is None).

    Raises:
        ValueError: If `df` contains no numeric columns or if `hue` length
            does not match `df`.
    """

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    n = len(numeric_cols)
    if n == 0:
        raise ValueError("No numeric columns to plot.")

    if hue is not None:
        hue = np.asarray(hue)
        if len(hue) != len(df):
            raise ValueError("`hue` must have the same length as `df`")
        finite_hue = hue[np.isfinite(hue)]
        vmin = finite_hue.min() if vmin is None else vmin
        vmax = finite_hue.max() if vmax is None else vmax
        cmap = matplotlib.colormaps.get_cmap(palette)
        norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)

    fig, axs = plt.subplots(
        nrows=n, ncols=n,
        figsize=(figsize_per_plot * n, figsize_per_plot * n),
        squeeze=False
    )

    cb_hndl = None
    for i, ycol in enumerate(numeric_cols):
        for j, xcol in enumerate(numeric_cols):
            ax = axs[i, j]

            if i < j:
                ax.axis("off")
                continue

            if hue is None:
                ax.scatter(
                    df[xcol],
                    df[ycol],
                    alpha=alpha,
                    marker=marker,
                )
            else:
                sc = ax.scatter(
                    df[xcol],
                    df[ycol],
                    c=hue,
                    cmap=cmap,
                    norm=norm,
                    alpha=alpha,
                    marker=marker,
                )
                if cb_hndl is None:
                    cb_hndl = sc

            if x_lim is not None:
                ax.set_xlim(x_lim)

            if y_lim is not None:
                ax.set_ylim(y_lim)

            if i == n - 1:
                ax.set_xlabel(xcol, fontsize=10)
            else:
                ax.tick_params(axis="x", which="both", labelbottom=False)

            if j == 0:
                ax.set_ylabel(ycol, fontsize=10)
            else:
                ax.tick_params(axis="y", which="both", labelleft=False)

            ax.grid(True, linewidth=0.3, alpha=0.3)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    if cb_hndl is not None:
        tick_locs = np.linspace(vmin, vmax, 6)
        cbar = fig.colorbar(cb_hndl, ax=axs[:, -1], ticks=tick_locs, shrink=0.85)
        if cbar_label is not None:
            cbar.set_label(cbar_label, rotation=270, labelpad=15)

    return fig, axs, cbar


def plot_clusters(
    ax: matplotlib.axes.Axes,
    df: pd.DataFrame,
    colourmap: T.Optional[T.Union[matplotlib.colors.Colormap, dict]] = None,
    plot_points: bool = True,
    plot_hull: bool = False,
    plot_order: T.Optional[list] = None,
    legend_order: T.Optional[list] = None,
    wild_type: T.Optional[str] = None,
    wild_type_label: T.Optional[str] = None,
    legend_title: str = "Cluster",
    subcluster: bool = False,
    combine_sub_clusters: bool = False,
    scatter_kwargs: T.Optional[dict] = None,
    dbscan_kwargs: T.Optional[dict] = None,
    polygon_kwargs: T.Optional[dict] = None,
    markers: T.Optional[T.Union[str, list, dict]] = None,
) -> None:
    """Plot clustered data points on a 2D projection (e.g., UMAP).

    This function visualises clusters of sequences. It can plot individual
    points, convex hulls around clusters, and highlight a specific 'wild-type'
    sequence. It also supports sub-clustering within identified groups using
    DBSCAN.

    Args:
        ax: Matplotlib axes to draw on.
        df: DataFrame containing 'accession', 'cluster', 'x', and 'y' columns.
        colourmap: Optional Matplotlib Colormap or a dictionary mapping cluster
            IDs to colours.
        plot_points: Whether to plot the individual scatter points.
        plot_hull: Whether to draw a convex hull (polygon) around each cluster.
        plot_order: Optional list of cluster IDs to determine plotting order
            (z-order).
        legend_order: Optional list of cluster IDs to determine legend order.
        wild_type: Optional accession ID of a sequence to highlight.
        wild_type_label: The label to use for the highlighted wild-type.
        legend_title: The title for the plot legend.
        subcluster: If True, uses DBSCAN to identify and plot disjoint hulls
            within a single cluster ID.
        combine_sub_clusters: If True and `subcluster` is True, significant
            sub-clusters are combined into a single hull per cluster ID.
        scatter_kwargs: Optional dict of keyword arguments for `ax.scatter`.
        dbscan_kwargs: Optional dict of keyword arguments for
            `sklearn.cluster.DBSCAN`.
        polygon_kwargs: Optional dict of keyword arguments for
            `matplotlib.patches.Polygon`.
        markers: Optional marker style (str), list of styles, or dict mapping
            cluster IDs to styles.

    Raises:
        TypeError: If `df` is not a DataFrame or `markers` type is invalid.
        ValueError: If required columns are missing or if provided IDs/wild_type
            are not found in the data.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("The input `dataframe` must be a pandas DataFrame.")

    required_cols = ["accession", "cluster", "x", "y"]
    if not set(required_cols).issubset(set(df.columns)):
        raise ValueError(f"DataFrame must contain: {required_cols}")

    unique_clusters = sorted(df["cluster"].unique())

    # Determine the order in which to plot clusters for z-ordering.
    clusters_to_plot = unique_clusters
    if plot_order is not None:
        clusters_to_plot = plot_order
        if not set(plot_order).issubset(set(unique_clusters)):
            raise ValueError(
                "All items in `plot_order` must be present in the 'cluster' "
                "column."
            )

    # Determine the desired order for the legend.
    legend_labels_ordered = unique_clusters
    if legend_order is not None:
        legend_labels_ordered = legend_order
        if not set(legend_order).issubset(set(unique_clusters)):
            raise ValueError(
                "All items in `legend_order` must be present in the "
                "'cluster' column."
            )

    assert set(clusters_to_plot) == set(legend_labels_ordered)

    if wild_type is not None and wild_type not in df["accession"].to_list():
        raise ValueError(f"Wild type '{wild_type}' not in DataFrame.")

    if scatter_kwargs is None:
        scatter_kwargs = {"s": 30, "linewidths": 0, "alpha": 0.75}

    if dbscan_kwargs is None:
        dbscan_kwargs = {}

    if polygon_kwargs is None:
        polygon_kwargs = {"alpha": 0.4, "linewidth": 1.5}


    if isinstance(colourmap, dict):
        cluster_to_colour = colourmap
    else:
        if colourmap is None:
            colourmap = plt.get_cmap("tab20", len(unique_clusters))

        if plot_order is not None:
            cluster_to_colour = {
                label: colourmap(i) for i, label in enumerate(plot_order)
            }
        else:
            cluster_to_colour = {
                label: colourmap(i) for i, label in enumerate(unique_clusters)
            }

    cluster_to_marker = {}
    if markers is not None:
        if isinstance(markers, str):
            cluster_to_marker = {label: markers for label in unique_clusters}
        elif isinstance(markers, dict):
            cluster_to_marker = markers
        elif isinstance(markers, list):
            ordered_for_markers = plot_order if plot_order is not None else unique_clusters
            cluster_to_marker = {
                label: markers[i % len(markers)] for i, label in enumerate(ordered_for_markers)
            }
            for label in unique_clusters:
                if label not in cluster_to_marker:
                    cluster_to_marker[label] = markers[len(cluster_to_marker) % len(markers)]
        else:
            raise TypeError("`markers` must be a string, list, dict, or None.")

    if plot_points:
        for cluster_label in clusters_to_plot:
            c_df = df[df["cluster"] == cluster_label]
            colour = cluster_to_colour[cluster_label]

            cluster_scatter_kwargs = scatter_kwargs.copy()
            cluster_scatter_kwargs["color"] = colour
            if not plot_hull:
                cluster_scatter_kwargs["label"] = f"{cluster_label}"

            if markers is not None and cluster_label in cluster_to_marker:
                cluster_scatter_kwargs["marker"] = cluster_to_marker[cluster_label]

            ax.scatter(
                c_df["x"],
                c_df["y"],
                **cluster_scatter_kwargs,
            )

    if plot_hull:
        for cluster_label in clusters_to_plot:
            c_df = df[df["cluster"] == cluster_label]
            colour = cluster_to_colour[cluster_label]

            cluster_points = c_df[['x', 'y']].values
            hull_label = f"{cluster_label}"

            cluster_polygon_kwargs = polygon_kwargs.copy()
            cluster_polygon_kwargs["facecolor"] = colour
            cluster_polygon_kwargs["edgecolor"] = colour

            if "facealpha" in cluster_polygon_kwargs:
                facecolour = list(cluster_polygon_kwargs["facecolor"])
                facecolour[-1] = cluster_polygon_kwargs["facealpha"]
                cluster_polygon_kwargs["facecolor"] = facecolour
                del cluster_polygon_kwargs["facealpha"]

            if "edgealpha" in cluster_polygon_kwargs:
                edgecolour = list(cluster_polygon_kwargs["edgecolor"])
                edgecolour[-1] = cluster_polygon_kwargs["edgealpha"]
                cluster_polygon_kwargs["edgecolour"] = edgecolour
                del cluster_polygon_kwargs["edgealpha"]

            def draw_hull(points, label):
                hull = scipy.spatial.ConvexHull(points)
                polygon = matplotlib.patches.Polygon(
                    points[hull.vertices],
                    label=label,
                    **cluster_polygon_kwargs,
                )
                ax.add_patch(polygon)

            if subcluster:
                if len(cluster_points) < dbscan_kwargs["min_samples"]:
                    continue

                dbscan = sklearn.cluster.DBSCAN(**dbscan_kwargs)
                dbscan = dbscan.fit(cluster_points)

                subclusters = dbscan.labels_
                unique_subclusters = np.unique(subclusters[subclusters != -1])

                significant_subclusters = []
                for sc in unique_subclusters:
                    subcluster_members = subclusters == sc
                    if len(subcluster_members) > dbscan_kwargs["min_samples"]:
                        significant_subclusters.append(sc)

                if combine_sub_clusters:
                    mask = np.isin(subclusters, significant_subclusters)
                    draw_hull(cluster_points[mask], hull_label)
                else:
                    for i, sc in enumerate(significant_subclusters):
                        label = hull_label if i == 0 else None
                        subcluster_members = subclusters == sc
                        subcluster_points = cluster_points[subcluster_members]
                        draw_hull(subcluster_points, label)

            else:
                draw_hull(cluster_points, hull_label)

    ax.autoscale_view()

    # Highlight the wild-type sequence if present.
    if wild_type is not None:
        if wild_type_label is None:
            wild_type_label = "Wild type"

        wt_df = df[df["accession"] == wild_type]
        ax.scatter(
            wt_df["x"],
            wt_df["y"],
            marker="o",
            s=50,
            color="red",
            edgecolors="black",
            linewidths=1.0,
            label=wild_type_label,
            zorder=10
        )

    # Add legend and title.
    handles, labels = ax.get_legend_handles_labels()

    # Create a dict to map labels to handles for reordering.
    label_handle_map = dict(zip(labels, handles))

    # Reorder handles and labels for the legend.
    final_handles = []
    final_labels = []

    # Add cluster labels in the specified order.
    for label in legend_labels_ordered:
        str_label = str(label)
        if str_label in label_handle_map:
            final_handles.append(label_handle_map[str_label])
            final_labels.append(str_label)

    # Add the 'Wild-type' label at the end if it exists.
    if  wild_type is not None:
        final_handles.append(label_handle_map[wild_type_label])
        final_labels.append(wild_type_label)

    ax.legend(
        final_handles,
        final_labels,
        title=legend_title,
        bbox_to_anchor=(1.05, 1),
        loc="upper left",
    )
