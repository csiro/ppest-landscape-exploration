"""Data handling for sequential design tasks.

This module provides the `TaskAdapter` base class and its specialised
implementations for defining experimental tasks. It manages the loading of
assay data, sequence encoding, and the preparation of round-specific training
and pool datasets while preventing ground-truth leakage.
"""

import dataclasses
import typing as T

import numpy as np
import numpy.typing as npt
import pandas as pd

from .metrics import HitInfo, StaticHits
from ppest.core.ranking import PredictionOrder
from ppest.core.ranking import compute_ranks, calculate_aggregate_rank
from ppest.models.tokenise import encode_sequence
import ppest.core.ranking


MAX_LEN = 260


class DataDict(T.TypedDict):
    """A dictionary representation of a dataset.

    Attributes:
        indices: A list of integer indices identifying the sequences.
        sequences: A list of sequence strings (e.g., amino acid sequences).
        X: A list of list of integers representing encoded sequences.
        y: A list of float target values.
    """
    indices: list[int]
    sequences: list[str]
    X: list[list[int]]
    y: list[float]


@dataclasses.dataclass
class Data:
    """A container for sequence data and associated targets.

    This class holds the indices, raw sequences, encoded features, and target
    values for a subset of the data. It ensures that all arrays have the same
    length.

    Attributes:
        indices: An array of unique integer identifiers for the sequences.
        sequences: An array of string sequences.
        X: An array of integer-encoded sequences (e.g., for model input).
        y: An array of floating-point target values.
    """
    indices: npt.NDArray[np.int_]
    sequences: npt.NDArray[np.str_]
    X: npt.NDArray[np.int_]
    y: npt.NDArray[np.floating]

    def __post_init__(self):
        assert len(self.indices) == len(self.sequences)
        assert len(self.indices) == len(self.X)
        assert len(self.indices) == len(self.y)

    def __len__(self):
        return len(self.indices)

    def as_dict(self) -> DataDict:
        """Converts the data container to a dictionary.

        Returns:
            A `DataDict` containing the data converted to standard Python lists.
        """

        return {
            "indices": np.asarray(self.indices, dtype=int).tolist(),
            "sequences": np.asarray(self.sequences, dtype=str).tolist(),
            "X": np.asarray(self.X, dtype=int).tolist(),
            "y": np.asarray(self.y, dtype=float).tolist(),
        }


@dataclasses.dataclass
class RoundData:
    """Holds the data split for a single simulation round.

    Attributes:
        train: The labelled data available for training the model.
        pool: The unlabelled data available for selection (scoring).
    """
    train: Data
    pool: Data

    def as_dict(self) -> dict[str, DataDict]:
        """Converts the round data to a dictionary.

        Returns:
            A dictionary with keys 'train' and 'pool', each containing a
            `DataDict`.
        """

        return {
            "train": self.train.as_dict(),
            "pool": self.pool.as_dict(),
        }


class TaskAdapter:
    """Base class for defining experimental tasks.

    A `TaskAdapter` encapsulates the dataset (sequences and ground truth
    targets) and defines how data is exposed to the agent during the
    simulation. It handles sequence encoding and the definition of "hits"
    (successful outcomes).

    Attributes:
        name: The name of the task.
        max_len: The maximum sequence length used for encoding.
        sequences: The array of all sequences in the task.
        targets: The array of all ground truth target values.
        encoded: The array of all integer-encoded sequences.
        hits: The collection of sequences defined as "hits".
        order: The prediction order (high-is-better or low-is-better).
    """

    def __init__(
        self,
        *,
        name: str,
        sequences: npt.NDArray[np.str_],
        targets: npt.NDArray[np.floating],
        hits: StaticHits,
        max_len: T.Optional[int] = MAX_LEN,
        order: PredictionOrder = PredictionOrder.HIGH_IS_BETTER,
    ):
        """Initialises the task adapter.

        Args:
            name: The descriptive name of the task.
            sequences: An array of sequence strings.
            targets: An array of corresponding target values.
            hits: A `StaticHits` object defining the success criteria.
            max_len: The maximum length for sequence encoding. Defaults to 260.
            order: The direction of optimisation. Defaults to HIGH_IS_BETTER.

        Raises:
            AssertionError: If sequences and targets have different lengths.
        """

        self.__name = name
        self.__sequences = sequences
        self.__targets = targets
        self.__hits = hits

        assert len(self.__sequences) == len(self.__targets)

        if max_len is None:
            self.__max_len = max(map(len, self.__sequences))
        else:
            self.__max_len = max_len

        Z = [encode_sequence(s, max_len=self.max_len) for s in self.__sequences]
        self.__encoded = np.vstack(Z, dtype=int)

        assert len(self.__sequences) == len(self.__encoded)

        self.__predictionorder = order

        self.__all_indices = set(range(len(self.__sequences)))

    def __len__(self) -> int:
        return len(self.__sequences)

    @property
    def name(self) -> str:
        return self.__name

    @property
    def max_len(self) -> int:
        return self.__max_len

    @property
    def sequences(self) -> np.ndarray:
        return self.__sequences

    @property
    def targets(self) -> np.ndarray:
        return self.__targets

    @property
    def encoded(self) -> np.ndarray:
        return self.__encoded

    @property
    def hits(self) -> StaticHits:
        return self.__hits

    @property
    def order(self) -> PredictionOrder:
        return self.__predictionorder

    @order.setter
    def order(self, new_order: PredictionOrder):
        if not isinstance(new_order, PredictionOrder):
            raise TypeError("Value must be a `PredictionOrder`.")
        self.__predictionorder = new_order

    def _create_static_hits(
        self,
        dataframe: pd.DataFrame,
        hit_mask: pd.Series,
        sequence_col: str,
        rank_col: str,
        rank_type: T.Type = int,
    ) -> StaticHits:
        """Creates a collection of hit metadata from a dataset.

        This helper method identifies sequences designated as "hits" based on a
        provided boolean mask and extracts their associated metadata. The
        resulting `StaticHits` object is used during simulations to track when
        an agent successfully discovers high-performing sequences.

        Args:
            dataframe: The source DataFrame containing sequence and rank data.
            hit_mask: A boolean series indicating which rows in the DataFrame
                are considered hits.
            sequence_col: The name of the column containing sequence strings.
            rank_col: The name of the column containing global ranks. These
                ranks are used for reporting the quality of discovered hits.
            rank_type: The type to cast the rank values to. Defaults to `int`.

        Returns:
            A `StaticHits` object encapsulating `HitInfo` for all sequences
            identified by the mask.
        """

        if not hit_mask.any():
            return StaticHits([])

        hit_indices = np.where(hit_mask)[0]
        hits_seq = dataframe[sequence_col].iloc[hit_indices].values
        hits_ranks = dataframe[rank_col].iloc[hit_indices].values

        hit_info_list = [
            HitInfo(index=int(idx), sequence=seq, rank=rank_type(rnk))
            for idx, seq, rnk in zip(hit_indices, hits_seq, hits_ranks)
        ]
        return StaticHits(hit_info_list)

    def get_round_data(
        self,
        labelled_indices: set[int]
    ) -> RoundData:
        """Splits the dataset into training (labelled) and pool (unlabelled) sets.

        This method prepares the data for a simulation round. Crucially, it
        transforms the training targets to prevent data leakage. The agent never
        sees the true oracle values; instead, it sees a normalised ranking
        derived *only* from the currently observed training data. This ensures
        the agent learns relative orderings rather than memorising absolute
        values.

        Args:
            labelled_indices: The set of indices corresponding to sequences
                that have been "observed" (labelled).

        Returns:
            A `RoundData` object containing the `train` and `pool` datasets.

        Raises:
            ValueError: If the training set is empty.
        """

        pool_indices = self.__all_indices - labelled_indices

        idx_train = np.array(list(labelled_indices))
        idx_pool = np.array(list(pool_indices))

        if len(idx_train) == 0:
            raise ValueError("Training set is empty.")

        round_data = RoundData(
            train=Data(
                indices=idx_train,
                sequences=self.__sequences[idx_train],
                X=self.__encoded[idx_train],
                y=self.__targets[idx_train]
            ),
            pool=Data(
                indices=idx_pool,
                sequences=self.__sequences[idx_pool],
                X=self.__encoded[idx_pool],
                y=self.__targets[idx_pool],
            )
        )

        return round_data

    def sequence_indices(
        self,
        sequences: npt.NDArray[np.str_],
    ) -> npt.NDArray[np.int_]:
        """Return the unique indices of sequences shared with the input array.

        Given an input array of strings, this method computes the set-style
        intersection with `self.sequences` and returns the positions of the
        matching elements in `self.sequences`. Duplicate values in either array
        are ignored; each shared string contributes at most one index. The
        resulting indices are returned in ascending order.

        Args:
            sequences: NumPy array of strings to match against `self.sequences`.

        Returns:
            A 1-D NumPy array of integer indices into `self.sequences` for the
            unique common values. Returns an empty array if there are no
            matches.

        Raises:
            TypeError: If `sequences` is not a NumPy array of strings.

        """

        if (
            not isinstance(sequences, np.ndarray) or
            not np.issubdtype(sequences.dtype, object) or
            not all(isinstance(el, str) for el in sequences.flat)
        ):
            raise TypeError("The input must be a numpy array of strings.")

        # Find location of common sequences. Note that only the unique common
        # values are returned.
        _, idx_in_input, idx_in_task = np.intersect1d(
            sequences,
            self.sequences,
            return_indices=True,
        )

        if len(idx_in_task) == 0:
            return np.array([], dtype=int)

        # This is unnecessary (we trust `intersect1d`). Use this test to show
        # which indices and arrays should be associated.
        for a, b in zip(idx_in_input, idx_in_task):
            assert sequences[a] == self.sequences[b]

        # Return the indices to the unique, common indices in the task sequence
        # set.
        return np.sort(idx_in_task)

    def get_k_indices(
        self,
        k: int,
        *,
        method: T.Literal["random", "best", "worst"] = "random",
        seed: T.Optional[int] = None,
    ) -> npt.NDArray[np.int_]:
        """Return the indices of K-random, K-best, or K-worst data.

        Args:
            k: Number of indices to return. Must be a positive integer.
            method: Selection method.
                - "random": sample K distinct indices uniformly at random.
                - "best": top-K according to ``self.order``.
                - "worst": bottom-K according to ``self.order``.
            seed: Random seed used when ``method="random"``. If None, a fresh
                generator is used.

        Returns:
            1-D ndarray of length K with integer indices.

        """

        if not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be a positive integer. Received k={k}.")

        n = len(self)
        k = min(k, n)

        if method not in {"random", "best", "worst"}:
            raise ValueError(
                "The selection `method` must be one of "
                f"{'random', 'best', 'worst'}. Received method={method!r}."
            )

        # Sample without replacement.
        if method == "random":

            if seed is not None:
                rng = np.random.default_rng(seed)
            else:
                rng = np.random.default_rng()

            return rng.choice(n, size=k, replace=False).astype(int)

        # Return indices or sorted targets (low-to-high).
        sorted_indices = np.argsort(self.__targets)

        # Return K-best data.
        if method == "best":

            if self.order is PredictionOrder.HIGH_IS_BETTER:
                # Reverse order (high-to-low).
                selected = sorted_indices[::-1][:k]
            else:
                selected = sorted_indices[:k]

        # Return K-worst data.
        else:
            if self.order is PredictionOrder.HIGH_IS_BETTER:
                selected = sorted_indices[:k]
            else:
                # Reverse order (high-to-low).
                selected = sorted_indices[::-1][:k]

        return np.asarray(selected, dtype=int)


class OverallActivityTask(TaskAdapter):
    """Task definition for 'Overall Activity'.

    This task evaluates enzyme activity across multiple substrates (Acetate,
    Butyrate, Octanoate).

    The ground truth is calculated by aggregating the ranks of the individual
    substrates. This task operates in a 'High is Better' mode.


    """

    def __init__(
        self,
        task_data_path: str,
        sequences_path: str,
        hit_percentile: float,
    ):
        """Initialises the Overall Activity task.

        Args:
            task_data_path: Path to the task data CSV (PpEST_task_mean_activity.csv).
            sequences_path: Path to the sequences CSV (PpEST_sequences.csv).
            hit_percentile: The percentile of top performers to label as hits.
        """

        task_df = pd.read_csv(task_data_path, comment="#")
        sequences_df = pd.read_csv(sequences_path, comment="#")

        # Merge sequence data.
        merged_df = pd.merge(
            task_df,
            sequences_df,
            on="accession",
            how="inner",
        )

        # Store (valid) substrate data for local rank calculations.
        substrate_cols = ["acetate", "butyrate", "octanoate"]
        merged_df = merged_df.dropna(subset=substrate_cols).reset_index(drop=True)
        self.__acetate = merged_df["acetate"].to_numpy()
        self.__butyrate = merged_df["butyrate"].to_numpy()
        self.__octanoate = merged_df["octanoate"].to_numpy()

        # Calculate ranks for each substrate (high activity -> rank 1).
        true_substrate_ranks = pd.DataFrame({
            "acetate": compute_ranks(self.__acetate, ascending=False),
            "butyrate": compute_ranks(self.__butyrate, ascending=False),
            "octanoate": compute_ranks(self.__octanoate, ascending=False),
        })

        # Calculate aggregate rank score. Note that 0 is best and 1 is
        # worst. Invert the score so that higher is better.
        agg_score = calculate_aggregate_rank(true_substrate_ranks).to_numpy()
        targets = 1.0 - agg_score

        sequence_column = "sequence"
        target_column = "aggregate_rank"
        rank_column = "rank"

        # Define a rank column for the hits object. Note that 1 is best.
        # We can rank the targets descending.
        merged_df[target_column] = targets
        merged_df["rank"] = merged_df[target_column].rank(ascending=False, method="min")

        # Calculate hits.
        hit_threshold = np.percentile(merged_df[target_column], hit_percentile)
        hit_mask = merged_df[target_column] >= hit_threshold
        hits = self._create_static_hits(
            dataframe=merged_df,
            hit_mask=hit_mask,
            sequence_col=sequence_column,
            rank_col=rank_column,
            rank_type=int,
        )

        super().__init__(
            name="overall activity",
            sequences=merged_df[sequence_column].to_numpy(),
            targets=merged_df[target_column].to_numpy(),
            hits=hits,
            max_len=MAX_LEN,
            order=PredictionOrder.HIGH_IS_BETTER,
        )

    def get_round_data(
        self,
        labelled_indices: set[int]
    ) -> RoundData:
        """Gets round data with re-computed aggregate ranks for the training set.

        Overrides the base method to ensure that the training targets are
        ranked and aggregated based *only* on the current training set.
        """

        # Manually construct `RoundData`. The targets (aggregate ranks) are not
        # "global" values - they need to be calculated as a function of the data
        # that has been observed.
        pool_indices = self._TaskAdapter__all_indices - labelled_indices
        idx_train = np.array(list(labelled_indices))
        idx_pool = np.array(list(pool_indices))

        if len(idx_train) == 0:
            raise ValueError("Training set is empty.")

        # Get substrates for training set.
        sub_acetate = self.__acetate[idx_train]
        sub_butyrate = self.__butyrate[idx_train]
        sub_octanoate = self.__octanoate[idx_train]

        # Calculate ranks for each substrate (high activity -> rank 1).
        observed_ranks = pd.DataFrame({
            "acetate": compute_ranks(sub_acetate, ascending=False),
            "butyrate": compute_ranks(sub_butyrate, ascending=False),
            "octanoate": compute_ranks(sub_octanoate, ascending=False),
        })

        # Calculate aggregate rank score. Note that 0 is best and 1 is
        # worst. Invert the score so that higher is better.
        agg_score = calculate_aggregate_rank(observed_ranks).to_numpy()
        y_train = 1.0 - agg_score

        # Use the global ground truth targets.
        y_pool = self.targets[idx_pool]

        round_data = RoundData(
            train=Data(
                indices=idx_train,
                sequences=self.sequences[idx_train],
                X=self.encoded[idx_train],
                y=y_train
            ),
            pool=Data(
                indices=idx_pool,
                sequences=self.sequences[idx_pool],
                X=self.encoded[idx_pool],
                y=y_pool,
            )
        )

        return round_data


class ThermostabilityTask(TaskAdapter):
    """Task definition for 'Thermostability'.

    This task evaluates the ratio of activity at high temperature vs. room
    temperature. High ratios indicate better thermostability.

    This task operates in a 'High is Better' mode.
    """

    def __init__(
        self,
        task_data_path: str,
        sequences_path: str,
        hit_percentile: float,
    ):
        """Initialises the Thermostability task.

        Args:
            task_data_path: Path to the task data CSV (PpEST_task_thermostability.csv).
            sequences_path: Path to the sequences CSV (PpEST_sequences.csv).
            hit_percentile: The percentile of top performers to label as hits.
        """

        task_df = pd.read_csv(task_data_path, comment="#")
        sequences_df = pd.read_csv(sequences_path, comment="#")

        merged_df = pd.merge(
            task_df,
            sequences_df,
            on="accession",
            how="inner",
        )

        # Filter out NaN targets (where log_ratio couldn't be calculated)
        merged_df = merged_df.dropna(subset=["log_ratio"]).reset_index(drop=True)

        sequence_column = "sequence"
        target_column = "log_ratio"
        rank_column = "rank"

        merged_df[rank_column] = merged_df[target_column].rank(
            ascending=False,
            method="min",
        )

        # Calculate hits.
        hit_threshold = np.percentile(merged_df[target_column], hit_percentile)
        hit_mask = merged_df[target_column] >= hit_threshold
        hits = self._create_static_hits(
            dataframe=merged_df,
            hit_mask=hit_mask,
            sequence_col=sequence_column,
            rank_col=rank_column,
            rank_type=int,
        )

        super().__init__(
            name="thermostability",
            sequences=merged_df[sequence_column].to_numpy(),
            targets=merged_df[target_column].to_numpy(),
            hits=hits,
            max_len=MAX_LEN,
            order=PredictionOrder.HIGH_IS_BETTER,
        )


class OctanoatePreferenceTask(TaskAdapter):
    """Task definition for 'Octanoate Preference'.

    This task evaluates the preference for Octanoate (C8) over Acetate (C2).
    High values indicate a stronger preference for the longer chain substrate.

    This task operates in a 'High is Better' mode.
    """

    def __init__(
        self,
        task_data_path: str,
        sequences_path: str,
        hit_percentile: float,
    ):
        """Initialises the Octanoate Preference task.

        Args:
            task_data_path: Path to the task data CSV (PpEST_task_octanoate_preference.csv).
            sequences_path: Path to the sequences CSV (PpEST_sequences.csv).
            hit_percentile: The percentile of top performers to label as hits.
        """

        task_df = pd.read_csv(task_data_path, comment="#")
        sequences_df = pd.read_csv(sequences_path, comment="#")

        merged_df = pd.merge(
            task_df,
            sequences_df,
            on="accession",
            how="inner",
        )

        # Filter out NaN targets
        merged_df = merged_df.dropna(subset=["log_ratio"]).reset_index(drop=True)

        sequence_column = "sequence"
        target_column = "log_ratio"
        rank_column = "rank"

        merged_df[rank_column] = merged_df[target_column].rank(
            ascending=False,
            method="min",
        )

        # Calculate hits.
        hit_threshold = np.percentile(merged_df[target_column], hit_percentile)
        hit_mask = merged_df[target_column] >= hit_threshold
        hits = self._create_static_hits(
            dataframe=merged_df,
            hit_mask=hit_mask,
            sequence_col=sequence_column,
            rank_col=rank_column,
            rank_type=int,
        )

        super().__init__(
            name="octanoate preference",
            sequences=merged_df[sequence_column].to_numpy(),
            targets=merged_df[target_column].to_numpy(),
            hits=hits,
            max_len=MAX_LEN,
            order=PredictionOrder.HIGH_IS_BETTER,
        )
