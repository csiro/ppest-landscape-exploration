"""Sequential design simulation runner.

This module provides the orchestrator for running closed-loop active learning
simulations. It manages the iterative process of model training, sequence
selection, and performance logging across multiple experimental rounds.
"""

import bz2
import pathlib
import pickle
import time
import typing as T

import numpy as np
import torch

from ..logging import create_logger
from .data import TaskAdapter
from .metrics import RoundPerformance
from .policies import SelectionPolicy


class SequentialDesignRunner:
    """Orchestrates a sequential design (active learning) simulation.

    This class manages the interaction between a `TaskAdapter` (the
    environment/dataset) and a `SelectionPolicy` (the agent). It executes a
    defined number of experimental rounds, managing the flow of data, model
    training, candidate selection, and metric logging.
    """

    def __init__(
        self,
        *,
        task: TaskAdapter,
        policy: SelectionPolicy,
        initial_data: set[int],
        batch_size: int,
        rounds: int,
        target: T.Optional[str] = None,
    ):
        """Initialises the runner.

        Args:
            task: The task adapter encapsulating the dataset and ground truth.
            policy: The selection policy to be evaluated.
            initial_data: A set of integer indices representing the initial set
                of observed sequences.
            batch_size: The number of new sequences to select and label in each
                simulation round.
            rounds: The total number of simulation rounds to run.
            target: An optional directory path to save experiment outputs. If
                `None`, logging is directed to stdout/stderr only.

        Raises:
            TypeError: If arguments are of incorrect types.
            ValueError: If `batch_size` or `rounds` are not positive, or if
                `initial_data` contains invalid indices.
            IOError: If the `target` directory does not exist.
        """

        if not isinstance(task, TaskAdapter):
            raise TypeError(
                "The input `task` must be an instance of `TaskAdapter.`"
            )

        if not isinstance(policy, SelectionPolicy):
            raise TypeError(
                "The input `policy` must be an instance of `SelectionPolicy.`"
            )

        if not isinstance(initial_data, set):
            raise TypeError("The input `initial_data` must be a set.`")
        if not initial_data.issubset(set(np.arange(len(task)))):
            raise ValueError(
                "The `initial_data` must be a subset of indices from the "
                "dataset.`"
            )

        if not isinstance(batch_size, int):
            raise TypeError("The input `batch_size` must be an int.`")
        if batch_size <= 0:
            raise ValueError(
                "The input `batch_size` must be greater than zero.`"
            )

        if not isinstance(rounds, int):
            raise TypeError("The input `rounds` must be an int.`")
        if rounds <= 0:
            raise ValueError("The input `rounds` must be greater than zero.`")

        if target is not None:
            self.__target = pathlib.Path(target)
            if not self.__target.is_dir():
                raise IOError(f"The target path '{target}' does not exist.")
            self.__logger = create_logger(str(self.__target / "experiment.log"))
        else:
            self.__target = None
            self.__logger = create_logger()

        self.__data = task
        self.__policy = policy

        self.__initial_data = initial_data
        self.__batch_size = batch_size
        self.__rounds = rounds

    def __call__(self) -> None:
        """Executes the simulation loop.

        Runs the simulation for the configured number of rounds. In each round,
        the method:

            - Retrieves the current labelled (training) and unlabelled (pool)
              data.

            - Trains the policy (if trainable) on the labelled data.

            - Uses the policy to score and select candidates from the pool.

            - "Reveals" the true values for the selected candidates (simulating
              experimentation).

            - Updates the labelled set and records performance metrics.

            - Saves checkpoints and round data to the target directory (if
              configured).
        """

        compresslevel = 9

        N = len(self.__data)
        all_sequences = self.__data.sequences
        all_targets = self.__data.targets

        indices_all = set(np.arange(N))
        indices_labelled = self.__initial_data

        initial_hits = self.__data.hits.get_hits(indices_labelled)

        self.__logger.info(80 * "-")
        self.__logger.info("Initialising Simulation")
        self.__logger.info(80 * "-")
        self.__logger.info(f"Policy:        {self.__policy.name}")
        self.__logger.info(f"Task:          {self.__data.name}")
        self.__logger.info(f"Order:         {self.__data.order}\n")
        self.__logger.info("Total:")
        self.__logger.info(f"    Sequences: {len(self.__data)}")
        self.__logger.info(f"    Hits:      {len(self.__data.hits)}\n")
        self.__logger.info("Initial training data:")
        self.__logger.info(f"    N:         {len(indices_labelled)}")
        self.__logger.info(f"    Hits:      {len(initial_hits)}")
        self.__logger.info(f"    Indices:   {sorted(list(indices_labelled))}\n")

        if self.__target is not None:
            fname = self.__target / "initial_conditions.pkl.bz2"
            with bz2.open(fname, "wb", compresslevel=compresslevel) as f:
                pickle.dump(
                    {
                        "N": N,
                        "labelled_indices": sorted(list(indices_labelled)),
                        "hits": [h.index for h in self.__data.hits.get_all_hits()],
                    },
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )

        round_performance = RoundPerformance(
            order=self.__data.order,
            static_hits=self.__data.hits,
            all_sequences=all_sequences,
            all_targets=all_targets,
            initial_labelled_indices=indices_labelled,
        )

        for round_counter in range(self.__rounds):
            self.__logger.info(80 * "-")
            self.__logger.info(f"Round {round_counter + 1:>2}")
            self.__logger.info(80 * "-")
            self.__logger.info(f"Policy:        {self.__policy.name}")
            self.__logger.info(f"Task:          {self.__data.name}")
            self.__logger.info(f"Order:         {self.__data.order}")

            round_start_time = time.time()

            if indices_labelled == indices_all:
                self.__logger.info("All sequences have been labelled. Halting.")
                break

            # Get data for the current round.
            round_data = self.__data.get_round_data(indices_labelled)
            remaining_hits = self.__data.hits.get_hits(
                round_data.pool.indices.tolist()
            )

            self.__logger.info("Remaining:")
            self.__logger.info(f"    Sequences: {len(round_data.pool)}")
            self.__logger.info(f"    Hits:      {len(remaining_hits)}\n")

            train_start_time = time.time()
            if self.__policy.is_trainable:
                self.__logger.info(f"Training model (N={len(round_data.train)}).")
                model, training_history = self.__policy.fit(
                    sequences_train=round_data.train.sequences,
                    X_train=round_data.train.X,
                    y_train=round_data.train.y,
                    sequences_test=round_data.pool.sequences,
                    X_test=round_data.pool.X,
                    y_test=round_data.pool.y,
                )

                elapsed_time = time.time() - train_start_time
                self.__logger.info(f"Training elapsed time: {elapsed_time:1.2f}")
                self.__logger.info("")

                if self.__policy.can_predict:
                    self.__logger.info(
                        f"Predicting on unlabelled data (N={len(round_data.pool)})",
                    )
                    y_pred = self.__policy.predict(
                        model,
                        round_data.pool.sequences,
                        round_data.pool.X,
                    )
            else:
                model = None
                training_history = None
                y_pred = np.nan * np.ones(len(round_data.pool))

            # Score predictions.
            scores = self.__policy.score(
                round_data.pool.sequences,
                y_pred,
            )

            # Select batch of data for next observation.
            idx = self.__policy.select(
                round_data.pool.sequences,
                scores,
                self.__batch_size,
            )

            indices_chosen = round_data.pool.indices[idx]
            indices_chosen_set = set(indices_chosen.tolist())

            # Assert that no selecting indices where in the training set.
            assert len(indices_chosen_set & indices_labelled) == 0

            N_c = len(indices_chosen)
            self.__logger.info("Selected data for observation:")
            self.__logger.info(f"    N:         {N_c}")
            self.__logger.info(f"    Indices:   {list(indices_chosen_set)}")

            # Calculate round performance.
            indices_train = np.array(list(indices_labelled))
            round_performance.update(
                indices_train,
                all_sequences[indices_train],
                all_targets[indices_train],
                indices_chosen,
                all_sequences[indices_chosen],
                all_targets[indices_chosen],
            )

            self.__logger.info("")
            for l in str(round_performance).split("\n"):
                self.__logger.info(l.rstrip())

            # Save data for round.
            if self.__target is not None:
                round_dir = self.__target / f"round_{round_counter + 1:03d}"
                round_dir.mkdir(exist_ok=True)

                self.__logger.info("Saving round data.")
                round_save_data = {
                    "train_data": round_data.train.as_dict(),
                    "pool_data": round_data.pool.as_dict(),
                    "pool_scores": scores.tolist(),
                    "pool_chosen": list(indices_chosen_set),
                    "metrics": round_performance.as_dict(index=-1),
                }

                # Save model.
                if (model is not None) and (training_history is not None):
                    torch.save(model.state_dict(), round_dir / "model.pt")
                    fname = round_dir / "training_history.pkl.bz2"
                    with bz2.open(fname, "wb", compresslevel=compresslevel) as f:
                        pickle.dump(
                            training_history,
                            f,
                            protocol=pickle.HIGHEST_PROTOCOL,
                        )

                    round_save_data["pool_predictions"] = y_pred.tolist()

                # Save round data.
                fname = round_dir / "round_data.pkl.bz2"
                with bz2.open(fname, "wb", compresslevel=compresslevel) as f:
                    pickle.dump(
                        round_save_data,
                        f,
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )

            elapsed_time = time.time() - round_start_time
            self.__logger.info(f"Round elapsed time: {elapsed_time:1.2f}\n")

            # Add selected batch to training data for next iteration.
            indices_labelled |= indices_chosen_set
