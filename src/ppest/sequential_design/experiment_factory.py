"""Factory for initialising sequential design experiments.

This module provides utility functions for instantiating the components required
for a simulation run, including the task definition (data and ground truth) and
the selection policy (the active learning strategy).
"""

import pathlib
import typing as T

import pandas as pd

from ppest.core.ranking import PredictionOrder

from ppest.sequential_design.data import (
    OverallActivityTask,
    ThermostabilityTask,
    OctanoatePreferenceTask,
)

from ppest.sequential_design.policies import (
    RandomPolicy,
    StaticRankPolicy,
    CNNPolicy,
    CNNEnsemblePolicy,
)


type Tasks = T.Literal[
    "overall_activity",
    "thermostability",
    "octanoate_preference",
]

type Policies = T.Literal["random", "pretrained", "cnn", "cnn_ensemble"]


def load_pretrained_policy(
    path: str,
    task: Tasks,
    sequences: T.Optional[T.Iterable[str]] = None,
    sequences_path: T.Optional[str] = None,
) -> StaticRankPolicy:
    """Loads a static ranking policy from a CSV file containing pre-computed predictions.

    Reads either the curated simulation rank table
    (`PpEST_simulation_pretrained_ranks.csv`) or a raw pre-trained prediction
    CSV and creates a `StaticRankPolicy` that selects sequences based on these
    fixed rankings.

    Args:
        path: The file path to the CSV containing pre-trained ranks or model
            predictions.
        task: The specific task for which to load predictions. This determines
            which column or calculation is used to derive the rank.
        sequences: An optional iterable of sequences to filter the predictions
            by. If provided, only the specified sequences will be retained in
            the policy.
        sequences_path: Optional path to `PpEST_sequences.csv` used to map
            `accession` identifiers to amino-acid sequences when loading a
            curated rank table.

    Returns:
        A `StaticRankPolicy` configured with the predictions from the file.

    Raises:
        FileNotFoundError: If the file at `path` does not exist.
        Exception: If the provided `task` is not recognised.
    """

    csv_path = pathlib.Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"The pretrained data path '{path}' does not exist."
        )

    ptm = pd.read_csv(csv_path, comment="#")
    curated_rank_col = f"pretrained_{task}_rank"

    if curated_rank_col in ptm.columns:
        if "sequence" not in ptm.columns:
            resolved_seq_path = (
                pathlib.Path(sequences_path)
                if sequences_path is not None
                else csv_path.resolve().parent.parent
                / "reference/PpEST_sequences.csv"
            )
            seq_df = pd.read_csv(resolved_seq_path, comment="#")[
                ["accession", "sequence"]
            ]
            ptm = ptm.merge(seq_df, on="accession", how="inner")

        task_ = ptm[["sequence", curated_rank_col]].dropna(
            subset=[curated_rank_col]
        )
        if sequences is not None:
            task_ = task_[task_["sequence"].isin(sequences)].reset_index(
                drop=True
            )
        return StaticRankPolicy(
            task_,
            "sequence",
            curated_rank_col,
            order=PredictionOrder.LOW_IS_BETTER,
        )

    # Legacy fallback: compute task ranking from raw pre-trained model output.
    ptm = ptm.sort_values(by=["sequence", "Substrate"])

    # Filter pretrained model output by input sequences.
    if sequences is not None:
        idx = ptm["sequence"].isin(sequences)
        ptm = ptm[idx].reset_index()

    # Calculate task ranking from pretrained model output.
    match task:
        case "overall_activity":
            from ppest.reference.pretrained import calculate_overall_activity
            task_ = calculate_overall_activity(ptm)
            rank_col = "Aggregate rank"

        case "thermostability":
            from ppest.reference.pretrained import calculate_thermostability
            task_ = calculate_thermostability(ptm)
            rank_col = "Rank"

        case "octanoate_preference":
            from ppest.reference.pretrained import calculate_octanoate_preference
            task_ = calculate_octanoate_preference(ptm)
            rank_col = "Aggregate rank"

        case _:
            raise Exception(f"The task '{task}' is not recognised.")

    policy = StaticRankPolicy(
        task_,
        "Sequence",
        rank_col,
        order=PredictionOrder.LOW_IS_BETTER,
    )

    return policy


def create_experiment(
    data_path: str,
    task: Tasks,
    policy: Policies,
    hit_percentile: float = 95.0,
):
    """Initialises the task and policy components for a simulation experiment.

    Constructs the requested `TaskAdapter` (defining the dataset and ground
    truth) and `SelectionPolicy` (defining the active learning strategy) based
    on string identifiers.

    Args:
        data_path: The root directory containing the project data files.
        task: The name of the experimental task to simulate (e.g.,
            "overall_activity").
        policy: The name of the selection policy to employ (e.g., "cnn").
        hit_percentile: The percentile threshold used to define "hits"
            (successful outcomes) in the dataset. Defaults to 95.0 (top 5%).

    Returns:
        A tuple containing the initialised `TaskAdapter` and `SelectionPolicy`
        objects.

    Raises:
        FileNotFoundError: If `data_path` is not a valid directory.
        ValueError: If `hit_percentile` is not between 0 and 100.
        Exception: If the `task` or `policy` names are not recognised.
    """

    root = pathlib.Path(data_path)
    if not root.is_dir():
        raise FileNotFoundError(f"The path {data_path} is not a directory.")

    if (not isinstance(hit_percentile, float) or (hit_percentile < 0) or
        (hit_percentile > 100)):
        raise ValueError("`hit_percentile` must be between 0 and 100 inclusive.")

    # Paths to reference data.
    sequences_path = root / "reference/PpEST_sequences.csv"

    overall_activity_path = root / "reference/PpEST_task_mean_activity.csv"
    thermostability_path = root / "reference/PpEST_task_thermostability.csv"
    octanoate_preference_path = root / "reference/PpEST_task_octanoate_preference.csv"

    pretrained_path = root / "simulation/PpEST_simulation_pretrained_ranks.csv"

    match task:
        case "overall_activity":
            task_ = OverallActivityTask(
                str(overall_activity_path),
                str(sequences_path),
                hit_percentile,
            )
        case "thermostability":
            task_ = ThermostabilityTask(
                str(thermostability_path),
                str(sequences_path),
                hit_percentile,
            )
        case "octanoate_preference":
            task_ = OctanoatePreferenceTask(
                str(octanoate_preference_path),
                str(sequences_path),
                hit_percentile,
            )
        case _:
            raise Exception(f"The task '{task}' is not recognised.")

    match policy:
        case "random":
            policy_ = RandomPolicy(order=task_.order)
        case "pretrained":
            policy_ = load_pretrained_policy(
                str(pretrained_path),
                task,
                task_.sequences,
                sequences_path=str(sequences_path),
            )
        case "cnn":
            policy_ = CNNPolicy(order=task_.order)
        case "cnn_ensemble":
            policy_ = CNNEnsemblePolicy(order=task_.order)
        case _:
            raise Exception(f"The policy '{policy}' is not recognised.")

    return task_, policy_
