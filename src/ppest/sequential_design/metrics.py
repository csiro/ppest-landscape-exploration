import typing as T
import dataclasses

import numpy as np
import numpy.typing as npt

from ppest.core.ranking import PredictionOrder


@dataclasses.dataclass(frozen=True)
class HitInfo:
    index: int
    sequence: str
    rank: float | int


class StaticHits:

    def __init__(self, hits: list[HitInfo]):

        self.__index_to_hit: dict[int, HitInfo] = {h.index: h for h in hits}
        self.__all_hit_indices = set(self.__index_to_hit.keys())

    def __len__(self) -> int:
        return len(self.__index_to_hit)

    def get_all_hits(self) -> list[HitInfo]:
        return list(self.__index_to_hit.values())

    def get_hits(self, chosen_indices: T.Iterable[int]) -> list[HitInfo]:
        indices = self.__all_hit_indices & set(chosen_indices)
        return [self.__index_to_hit[idx] for idx in indices]


class BatchPerformance:

    def __init__(self, static_hits: StaticHits):

        self.N: list[int] = []
        self.min: list[float] = []
        self.q1: list[float] = []
        self.median: list[float] = []
        self.mean: list[float] = []
        self.q3: list[float] = []
        self.max: list[float] = []

        self._static_hits = static_hits
        self.hits: list[list[HitInfo]] = []
        self.hit_rate: list[float] = []
        self.hit_proportion: list[float] = []

    def __len__(self) -> int:
        return len(self.min)

    def update(self, indices: np.ndarray, X: np.ndarray, y: np.ndarray):

        assert len(indices) == len(X) == len(y)

        self.N.append(int(len(indices)))

        self.min.append(float(np.min(y)))
        self.q1.append(float(np.percentile(y, 25)))
        self.median.append(float(np.median(y)))
        self.mean.append(float(np.mean(y)))
        self.q3.append(float(np.percentile(y, 75)))
        self.max.append(float(np.max(y)))

        hits = self._static_hits.get_hits(indices)
        self.hits.append(hits)
        self.hit_rate.append(len(hits) / len(X))
        self.hit_proportion.append(len(hits) / len(self._static_hits))

    def as_dict(self, index: T.Optional[int] = None) -> dict[str, T.Any]:

        if index is None:
            return {
                "N": self.N,

                "min": self.min,
                "q1": self.q1,
                "median": self.median,
                "mean": self.mean,
                "q3": self.q3,
                "max": self.max,

                "hits": [
                    [dataclasses.asdict(h) for h in hit_list]
                    for hit_list in self.hits
                ],
                "hit_rate": self.hit_rate,
                "hit_proportion": self.hit_proportion,
            }

        if not len(self):
            raise ValueError("Cannot get data. No data has been recorded.")

        try:
            return {
                "N": self.N[index],

                "min": self.min[index],
                "q1": self.q1[index],
                "median": self.median[index],
                "mean": self.mean[index],
                "q3": self.q3[index],
                "max": self.max[index],

                "hits": [dataclasses.asdict(h) for h in self.hits[index]],
                "hit_rate": self.hit_rate[index],
                "hit_proportion": self.hit_proportion[index],
            }
        except IndexError:
            raise IndexError(
                f"Index {index} is out of bounds for data of length "
                f"{len(self.min)}."
            )

    def __str__(self) -> str:

        if not self.min:
            return "Performance not calculated."

        return (

            "Stats:\n"
            f"    N:     {self.N[-1]}\n\n"
            f"    min:   {self.min[-1]:1.3f}\n"
            f"    q1:    {self.q1[-1]:1.3f}\n"
            f"    q2:    {self.median[-1]:1.3f}\n"
            f"    mean:  {self.mean[-1]:1.3f}\n"
            f"    q3:    {self.q3[-1]:1.3f}\n"
            f"    max:   {self.max[-1]:1.3f}\n\n"
            "Hits:\n"
            f"    N:     {len(self.hits[-1])}\n"
            f"    rate:  {self.hit_rate[-1]:1.3f}\n"
            f"    %:     {100 * self.hit_proportion[-1]:1.3f}\n"
            f"    ranks: {list(sorted([h.rank for h in self.hits[-1]]))}\n"
        )


class Regret:

    def __init__(
        self,
        *,
        order: PredictionOrder,
        all_sequences: npt.NDArray[np.str_],
        all_targets: npt.NDArray[np.floating],
        initial_labelled_indices: T.Optional[set[int]] = None,
    ):
        if len(all_sequences) != len(all_targets):
            raise ValueError(
                "Initialization failed: `all_sequences` and `all_targets` "
                "must have the same length."
            )

        self._order = order
        self._all_sequences = all_sequences
        self._all_targets = all_targets
        self._all_indices = np.arange(len(all_targets))

        # Initialise state with the starting indices
        if initial_labelled_indices is None:
            self._labelled_indices = set()
        else:
            self._labelled_indices = initial_labelled_indices.copy()

        # Calculate the global best value for simple regret.
        if self._order is PredictionOrder.HIGH_IS_BETTER:
            self._true_best_single = float(np.max(self._all_targets))
        else:
            self._true_best_single = float(np.min(self._all_targets))

        self.simple: list[float] = []
        self.instant: list[float] = []
        self.cumulative: list[float] = []

    def __len__(self) -> int:
        return len(self.simple)

    def update(
        self,
        chosen_indices: npt.NDArray[np.int_],
        chosen_sequences: npt.NDArray[np.str_],
        chosen_targets: npt.NDArray[np.floating]
    ):

        batch_size = len(chosen_indices)
        if not (batch_size == len(chosen_sequences) == len(chosen_targets)):
            raise ValueError(
                f"Inconsistent batch sizes provided to update: "
                f"{len(chosen_indices)} indices, "
                f"{len(chosen_sequences)} sequences, "
                f"{len(chosen_targets)} targets."
            )

        # Ensure chosen data is unique.
        if len(chosen_indices) != len(set(chosen_indices)):
            raise ValueError(
                "The `chosen_indices` array contains duplicate values."
            )

        # Ensure no chosen data has already been observed.
        already_seen = self._labelled_indices.intersection(chosen_indices)
        if already_seen:
            raise ValueError(
                f"The following indices have already been labelled in previous "
                f"rounds: {sorted(list(already_seen))}"
            )

        # Verify that the provided inputs and targets match the internal
        # dataset.
        internal_sequences = self._all_sequences[chosen_indices]
        internal_targets = self._all_targets[chosen_indices]
        if not np.array_equal(chosen_sequences, internal_sequences):
            raise ValueError(
                "The provided `chosen_sequences` do not match the sequences "
                "stored for the given indices."
            )
        if not np.allclose(chosen_targets, internal_targets):
            raise ValueError(
                "The provided `chosen_targets` do not match the targets "
                "stored for the given indices."
            )

        # Data from the pool before this round's selection.
        pool_indices = np.setdiff1d(
            self._all_indices,
            list(self._labelled_indices),
            assume_unique=True,
        )
        y_pool = self._all_targets[pool_indices]
        v_chosen = float(np.sum(chosen_targets))

        # Data for all labelled items including this round's selection.
        self._labelled_indices.update(chosen_indices)
        y_labelled = self._all_targets[list(self._labelled_indices)]

        # Perform regret calculations.
        #
        # Simple regret:
        #
        #     Measures the gap between the single, global best value and the
        #     best single item found so far:
        #
        #         global best - best found so far
        #
        # Instantaneous regret:
        #
        #     Measures the gap between the sum of the top-k values (batch) from
        #     the available pool and the sum of values in the selected batch:
        #
        #         Sum of top-k unlabelled - sum of chosen batch
        #
        # Cumulative regret:
        #
        #     Measures the total performance gap accumulated over the entire
        #     experiment. Cumulative regret is calculated by summing all
        #     instantaneous regret calculations up to the current round.
        #
        k = min(batch_size, len(y_pool))
        if self._order is PredictionOrder.HIGH_IS_BETTER:
            cumulative_best = float(np.max(y_labelled))
            simple_regret = self._true_best_single - cumulative_best
            v_optimal_from_pool = np.sum(np.sort(y_pool)[-k:])
            instantaneous_regret = v_optimal_from_pool - v_chosen
        else:
            cumulative_best = float(np.min(y_labelled))
            simple_regret = cumulative_best - self._true_best_single
            v_optimal_from_pool = np.sum(np.sort(y_pool)[:k])
            instantaneous_regret = v_chosen - v_optimal_from_pool

        self.simple.append(simple_regret)
        self.instant.append(instantaneous_regret)
        if not self.cumulative:
            self.cumulative.append(instantaneous_regret)
        else:
            self.cumulative.append(self.cumulative[-1] + instantaneous_regret)

    def as_dict(self, index: T.Optional[int] = None) -> dict[str, T.Any]:

        if index is None:
            return {
                "simple_regret": self.simple,
                "instant_regret": self.instant,
                "cumulative_regret": self.cumulative,
            }

        if not len(self):
            raise ValueError("Cannot get data. No data has been recorded.")

        try:
            return {
                "simple_regret": self.simple[index],
                "instant_regret": self.instant[index],
                "cumulative_regret": self.cumulative[index],
            }
        except IndexError:
            raise IndexError(
                f"Index {index} is out of bounds for data of length "
                f"{len(self.min)}."
            )

    def __str__(self) -> str:

        if not self.simple:
            return "Regret not calculated."

        return (
            "Regret:\n"
            f"    Simple:    {self.simple[-1]:.4f}\n"
            f"    Instant:   {self.instant[-1]:.4f}\n"
            f"    Cumulatve: {self.cumulative[-1]:.4f}"
        )


class RoundPerformance:

    def __init__(
        self,
        *,
        order: PredictionOrder,
        static_hits: StaticHits,
        all_sequences: npt.NDArray[np.str_],
        all_targets: npt.NDArray[np.floating],
        initial_labelled_indices: T.Optional[set[int]] = None,
    ):
        self.batch = BatchPerformance(static_hits)
        self.cumulative = BatchPerformance(static_hits)

        self.regret = Regret(
            order=order,
            all_sequences=all_sequences,
            all_targets=all_targets,
            initial_labelled_indices=initial_labelled_indices,
        )

    def __len__(self) -> int:
        return len(self.batch)

    def update(
        self,
        indices_labelled: np.ndarray,
        X_labelled: np.ndarray,
        y_labelled: np.ndarray,
        indices_chosen: np.ndarray,
        X_chosen: np.ndarray,
        y_chosen: np.ndarray,
    ):

        # Calculate decision performance only for data in the current batch.
        self.batch.update(indices_chosen, X_chosen, y_chosen)

        # Calculate decision performance for training data AND data in the
        # current batch.
        self.cumulative.update(
            np.concatenate((indices_labelled, indices_chosen)),
            np.concatenate((X_labelled, X_chosen)),
            np.concatenate((y_labelled, y_chosen))
        )

        # Calculate regret.
        self.regret.update(indices_chosen, X_chosen, y_chosen)

    def as_dict(self, index: T.Optional[int] = None) -> dict[str, T.Any]:

        return {
            "batch": self.batch.as_dict(index=index),
            "cumulative": self.cumulative.as_dict(index=index),
            "regret": self.regret.as_dict(index=index),
        }

    def __str__(self) -> str:

        batch_s = str(self.batch)
        cumulative_s = str(self.cumulative)
        regret_s = str(self.regret)

        s = "Batch performance:\n"
        s += "\n".join(f"    {l.rstrip()}" for l in batch_s.split("\n"))
        s += "\nCumulative performance:\n"
        s += "\n".join(f"    {l.rstrip()}" for l in cumulative_s.split("\n"))
        s += f"\n{regret_s}\n"

        return s
