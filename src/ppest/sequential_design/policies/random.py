import logging
import typing as T

import numpy as np
import numpy.typing as npt

from ppest.core.ranking import PredictionOrder
from .policy import SelectionPolicy


class RandomPolicy(SelectionPolicy):

    def __init__(
        self,
        order: PredictionOrder,
        logger: T.Optional[logging.Logger] = None,
    ):

        super().__init__(
            name="random",
            is_trainable=False,
            can_predict=False,
            order=order,
            logger=logger,
        )

    def score(
        self,
        sequences: npt.NDArray[np.str_],
        y_pred: npt.NDArray[np.floating],
    ) -> npt.NDArray:

        # Score each item using a random number. The base `select` method will
        # pick the items with the lowest/highest random scores.
        return np.random.rand(len(sequences))
