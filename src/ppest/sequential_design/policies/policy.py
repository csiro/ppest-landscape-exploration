"""Base definitions for selection policies.

This module defines the abstract base class for all selection policies used in
sequential design simulations. Policies define the strategy for scoring and
selecting the next batch of sequences for observation.
"""

import logging
import typing as T

import numpy as np
import numpy.typing as npt

import torch.nn

import ppest.models.train
from ppest.core.ranking import PredictionOrder
from ...logging import create_logger


class SelectionPolicy:
    """Abstract base class for sequence selection policies.

    A `SelectionPolicy` defines the agent's strategy for selecting the next
    batch of sequences to observe. It can be trainable (e.g., a neural network)
    or fixed (e.g., random sampling).

    Attributes:
        name: A descriptive name for the policy.
        is_trainable: Boolean indicating if the policy requires training.
        can_predict: Boolean indicating if the policy can make predictions on
            unseen data.
        order: The optimisation order (HIGH_IS_BETTER or LOW_IS_BETTER).
    """

    def __init__(
        self,
        name: str,
        is_trainable: bool,
        can_predict: bool,
        order: PredictionOrder,
        logger: T.Optional[logging.Logger] = None,
    ):
        """Initialises the selection policy.

        Args:
            name: The policy name.
            is_trainable: Whether the policy learns from data.
            can_predict: Whether the policy predicts scores.
            order: The direction of optimisation.
            logger: Optional logger.

        Raises:
            TypeError: If `order` is not a `PredictionOrder` or `logger` is
            invalid.
        """

        self.__name = name
        self.__is_trainable = is_trainable
        self.__can_predict = can_predict

        if not isinstance(order, PredictionOrder):
            raise TypeError(
                "The input `order` must be an instance of `PredictionOrder.`",
            )
        self.__order = order

        if logger is None:
            logger = create_logger(None)
        elif not isinstance(logger, logging.Logger):
            raise TypeError(
                "The input `logger` must be an instance of `logging.Logger.`",
            )

        self._logger = logger

    @property
    def name(self) -> str:
        return self.__name

    @property
    def is_trainable(self) -> bool:
        return self.__is_trainable

    @property
    def can_predict(self) -> bool:
        return self.__can_predict

    @property
    def order(self) -> PredictionOrder:
        return self.__order

    def fit(
        self,
        sequences_train: npt.NDArray[np.str_],
        X_train: npt.NDArray[np.int_],
        y_train: npt.NDArray[np.floating],
        *,
        sequences_test: npt.NDArray[np.str_],
        X_test: T.Optional[npt.NDArray[np.int_]] = None,
        y_test: T.Optional[npt.NDArray[np.floating]] = None,
    ) -> tuple[torch.nn.Module, ppest.models.train.TrainingHistory]:
        """Trains the policy's underlying model on the observed data.

        Args:
            sequences_train: Array of training sequence strings.
            X_train: Array of encoded training sequences (features).
            y_train: Array of training target values.
            sequences_test: Array of test/pool sequence strings.
            X_test: Optional encoded test sequences.
            y_test: Optional test target values (for validation).

        Returns:
            A tuple of (trained_model, training_history).

        Raises:
            RuntimeError: If the policy is not trainable.
        """

        if self.can_predict is False:
            raise RuntimeError("This policy is not configured to train.")

    def predict(
        self,
        model: torch.nn.Module,
        sequences: npt.NDArray[np.str_],
        xs: npt.NDArray[np.int_],
    ) -> npt.NDArray:
        """Predicts scores for unobserved sequences using the trained model.

        Args:
            model: The trained PyTorch model.
            sequences: Array of sequence strings to predict.
            xs: Array of encoded sequences (features).

        Returns:
            An array of predicted scores.

        Raises:
            RuntimeError: If the policy is not configured to predict.
        """

        raise RuntimeError("This policy is not configured to predict.")

    def score(
        self,
        sequences: npt.NDArray[np.str_],
        y_pred: npt.NDArray[np.floating],
    ) -> npt.NDArray:
        """Computes the final selection scores for the candidate sequences.

        This method can transform the raw model predictions (e.g., adding
        uncertainty sampling, acquisition functions). By default, it passes
        through the raw predictions.

        Args:
            sequences: Array of candidate sequences.
            y_pred: Array of raw model predictions.

        Returns:
            An array of scores used for ranking/selection.

        Raises:
            RuntimeError: If the policy is not configured to predict.
        """

        if self.can_predict is False:
            raise RuntimeError("This policy is not configured to predict.")

        return y_pred

    def select(
        self,
        sequences: npt.NDArray[np.str_],
        scores: npt.NDArray,
        K: int,
    ) -> npt.NDArray:
        """Selects the top K sequences based on the provided scores.

        Args:
            sequences: Array of candidate sequences.
            scores: Array of scores corresponding to the sequences.
            K: The number of sequences to select.

        Returns:
            An array of integer indices (0 to len(scores)-1) of the selected
            sequences.

        Raises:
            ValueError: If `scores` is not 1D.
        """

        if scores.ndim != 1:
            raise ValueError("`scores` must be a 1D array")

        K = min(K, len(scores))

        # Sort ascending by default.
        idx = np.argsort(scores, kind="stable")

        # Flip sort order (to descending) for HIGH_IS_BETTER.
        if self.__order is PredictionOrder.HIGH_IS_BETTER:
            idx = idx[::-1]

        return idx[:K]