"""Simulation Entry Point.

This script executes a single sequential design (active learning) simulation.
It initialises a specific task (environment) and policy (agent), then runs a
closed-loop experiment for a specified number of rounds.

The script supports:
- Multiple tasks: 'overall_activity', 'thermostability', 'octanoate_preference'.
- Multiple policies: 'random', 'pretrained', 'cnn', 'cnn_ensemble'.
- Flexible initialisation: Start from a random/best/worst set or a specific FASTA file.

Usage:
    python scripts/run_simulation.py --data ./data --target ./results ...
"""

import click
import pathlib

import numpy as np
import torch

from ppest.reference.io.fasta import load_fasta_to_dataframe, add_M_to_sequence
from ppest.sequential_design.experiment_factory import create_experiment
from ppest.sequential_design.simulator import SequentialDesignRunner


@click.command()
@click.option(
    "--data",
    "data_path",
    type=click.Path(exists=True, file_okay=False, path_type=pathlib.Path),
    required=True,
    help="Path to data directory."
)
@click.option(
    "--target",
    type=click.Path(exists=True, file_okay=False, path_type=pathlib.Path),
    required=True,
    help="Directory to save results and logs."
)
@click.option(
    "--task-name",
    type=click.Choice(["overall_activity", "thermostability",
                       "octanoate_preference"]),
    required=True,
)
@click.option(
    "--policy-name",
    type=click.Choice(["random", "pretrained", "cnn", "cnn_ensemble"]),
    required=True,
)
@click.option(
    "--batch-size",
    type=int,
    required=True,
    help="Number of sequences to select at each round.",
)
@click.option(
    "--rounds",
    type=int,
    default=10,
    required=True,
    help="Number of simulation rounds.",
)
@click.option(
    "--hit-percentile",
    type=click.FloatRange(min=0.0, max=100.0),
    required=True,
    help=("Percentile used to set a threshold for calculating hits. If set to"
          "set to 95, the top 5% performing samples will be considered hits. "
          "The percentile DOES NOT need to be adjusted for the task "
          "(high-is-better vs low-is-better)."),
)
@click.option(
    "--initial-selection-method",
    type=click.Choice(["random", "best", "worst"]),
    required=False,
    default=None,
    help=(
        "Method for selecting K initial sequences from the dataset. Can be "
        "set to \"best\", \"worst\", or \"random\" where the K-best, K-worst or "
        "K-random sequences will be selected as initial training data. The "
        "argument `--initial-size` specifies the size, 'K', of the initial "
        "data."
    ),
)
@click.option(
    "--initial-size",
    type=int,
    required=False,
    help="Size of the starting dataset.",
)
@click.option(
    "--initial-fasta",
    type=click.Path(
        exists=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
        path_type=pathlib.Path,
    ),
    required=False,
    default=None,
    help="FASTA file specifying the initial sequences.",
)
@click.option(
    "--initial-fasta-add-m",
    is_flag=True,
    required=False,
    default=False,
    help="Prefix every sequence in the FASTA dataset with the letter 'M'.",
)
@click.option(
    "--seed",
    type=int,
    required=False,
    default=0,
    help="Random seed for reproducibility.",
)
@click.option(
    "--overwrite",
    is_flag=True,
    required=False,
    default=False,
    help="Allow writing into a non-empty target directory.",
)
def main(
    data_path,
    target,
    task_name,
    policy_name,
    batch_size,
    rounds,
    hit_percentile,
    initial_selection_method,
    initial_size,
    initial_fasta,
    initial_fasta_add_m,
    seed,
    overwrite,
):
    """Executes the simulation experiment."""

    if not overwrite and any(target.iterdir()):
        raise click.ClickException(
            f"Target directory '{target}' is not empty. "
            "Specify an empty directory or pass --overwrite."
        )

    np.random.seed(seed)
    torch.manual_seed(seed)

    task, policy = create_experiment(
        data_path,
        task_name,
        policy_name,
        hit_percentile=hit_percentile,
    )

    # Create initial observations.
    if initial_selection_method is None and initial_fasta is None:
        msg = (
            "Set initial data using `--initial-selection-method` or "
            "`--initial-fasta`."
        )
        raise RuntimeError(msg)

    elif initial_selection_method is not None and initial_fasta is not None:
        msg = "Use only one method for setting the initial data."
        raise RuntimeError(msg)

    elif initial_selection_method is not None:
        initial_indices = set(
            task.get_k_indices(
                initial_size,
                method=initial_selection_method,
                seed=seed,
            ).tolist()
        )

    else:
        fasta_df = load_fasta_to_dataframe(initial_fasta)
        if initial_fasta_add_m:
            fasta_df = add_M_to_sequence(fasta_df)

        sequences = fasta_df["Sequence"].to_numpy()
        initial_indices = set(task.sequence_indices(sequences).tolist())

        if len(initial_indices) == 0:
            msg = "Could not locate any common sequences with the FASTA data."
            raise RuntimeError(msg)

    runner = SequentialDesignRunner(
        target=target,
        task=task,
        policy=policy,
        initial_data=initial_indices,
        batch_size=batch_size,
        rounds=rounds,
    )

    runner()


if __name__ == "__main__":
    main()
