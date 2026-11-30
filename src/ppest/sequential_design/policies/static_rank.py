import logging
import typing as T

import numpy as np
import numpy.typing as npt
import pandas as pd

from ppest.core.ranking import PredictionOrder
from .policy import SelectionPolicy


class StaticRankPolicy(SelectionPolicy):

    def __init__(
        self,
        df: pd.DataFrame,
        sequence_col: str,
        rank_col: str,
        order: PredictionOrder,
        logger: T.Optional[logging.Logger] = None,
    ):
        super().__init__(
            name="static rank",
            is_trainable=False,
            can_predict=False,
            order=order,
            logger=logger,
        )

        assert sequence_col in df
        assert rank_col in df

        self._df = df
        self._sequence_col = sequence_col
        self._rank_col = rank_col

    def score(
        self,
        sequences: npt.NDArray[np.str_],
        y_pred: npt.NDArray[np.floating],
    ) -> npt.NDArray:

        # Select data by input sequence.
        filtered = self._df.copy().set_index(self._sequence_col)
        filtered = filtered.loc[sequences]

        # Return rank column as score.
        score = filtered[self._rank_col].to_numpy()

        # Assert scored data has same ordering as input sequences.
        assert len(score) == len(sequences)
        assert np.array_equal(filtered.index, sequences)

        return score

    def select(
        self,
        sequences: npt.NDArray[np.str_],
        scores: npt.NDArray,
        K: int,
    ) -> npt.NDArray:

        return super().select(
            sequences,
            scores,
            K,
        )
