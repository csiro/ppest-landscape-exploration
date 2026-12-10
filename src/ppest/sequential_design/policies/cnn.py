"""Convolutional Neural Network (CNN) selection policy.

This module implements a selection policy based on a CNN architecture
designed for amino acid sequences.
"""

import logging
import typing as T

import numpy as np
import numpy.typing as npt

import torch
import torch.nn
import torch.optim
import torch.utils.data

from .policy import SelectionPolicy
from ppest.core.ranking import PredictionOrder
from ppest.models.nn import CNNRegression
import ppest.models.train


class CNNPolicy(SelectionPolicy):
    """A selection policy based on a Convolutional Neural Network (CNN).

    This policy trains a `CNNRegression` model on the encoded amino acid
    sequences to predict their activity/rank. It uses an uncertainty-aware
    training process (weighted MSE) to handle data imbalance.
    """

    def __init__(
        self,
        order: PredictionOrder,
        logger: T.Optional[logging.Logger] = None,
        batch_size=128,
        epochs=200,
        learning_rate=0.001,
        weight_decay=0.1,
        device: T.Optional[str] = None,
    ):
        """Initialises the CNN policy.

        Args:
            order: The optimisation direction (high/low is better).
            logger: Optional logger.
            batch_size: Training batch size. Defaults to 128.
            epochs: Training epochs. Defaults to 200.
            learning_rate: Learning rate for AdamW. Defaults to 0.001.
            weight_decay: Weight decay for AdamW. Defaults to 0.1.
            device: PyTorch device string (auto-detected if None).
        """

        super().__init__(
            name="cnn",
            is_trainable=True,
            can_predict=True,
            order=order,
            logger=logger,
        )

        self._batch_size = batch_size
        self._epochs = epochs
        self._learning_rate = learning_rate
        self._weight_decay = weight_decay

        if device is None:
            device = (
                str(torch.accelerator.current_accelerator())
                if torch.accelerator.is_available()
                else "cpu"
            )
        self._device = device

    def __make_train_dataloader(
        self,
        X_train: npt.NDArray[np.int_],
        y_train: npt.NDArray[np.floating],
    ):
        """Creates a weighted dataloader for training.

        Computes sample weights inversely proportional to the square root of the
        target density (histogram density). This ensures that rare target values
        (often the high performers) are sampled more frequently during training.

        Args:
            X_train: Encoded training features.
            y_train: Training targets.

        Returns:
            A PyTorch DataLoader.
        """

        n_bins = 20
        hist, bin_edges = np.histogram(y_train, bins=n_bins)
        bin_weights = 1.0 / np.maximum(hist, 1e-5)**0.5
        bin_weights /= bin_weights.sum()
        bins = np.digitize(y_train, bin_edges[1:-1], right=False)
        weights = bin_weights[np.clip(bins, 0, n_bins - 1)]

        X_t = torch.tensor(X_train, dtype=torch.long)
        y_t = torch.tensor(y_train, dtype=torch.float32)
        W_t = torch.tensor(weights, dtype=torch.float32)
        assert len(X_t) == len(y_t) == len(W_t)

        return torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(X_t, y_t, W_t),
            batch_size=self._batch_size,
            shuffle=True,
        )

    def __make_test_dataloader(
        self,
        X_test: npt.NDArray[np.int_],
        y_test: npt.NDArray[np.floating],
    ):
        """Creates a dataloader for validation/testing (no weights)."""

        X_t = torch.tensor(X_test, dtype=torch.long)
        y_t = torch.tensor(y_test, dtype=torch.float32)
        assert len(X_t) == len(y_t)

        return torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(X_t, y_t),
            batch_size=len(X_t),
            shuffle=False,
        )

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
        """Trains the CNN model.

        Initialises the `CNNRegression` model and `WeightedMSELoss`, then runs
        the training loop.
        """

        dataloader_train = self.__make_train_dataloader(X_train, y_train)

        if (X_test is not None) and (y_test is not None):
            dataloader_test = self.__make_test_dataloader(X_test, y_test)
        else:
            dataloader_test = None

        model = CNNRegression()
        model.to(self._device)

        optimiser = torch.optim.AdamW(
            model.parameters(),
            lr=self._learning_rate,
            weight_decay=self._weight_decay,
        )

        criterion = ppest.models.train.WeightedMSELoss()

        model, training_history = ppest.models.train.train_model(
            model,
            optimiser,
            criterion,
            dataloader_train,
            self._epochs,
            self._device,
            dataloader_test=dataloader_test,
            logger=self._logger,
        )

        return model, training_history

    @torch.no_grad()
    def predict(
        self,
        model: torch.nn.Module,
        sequences: npt.NDArray[np.str_],
        xs: npt.NDArray[np.int_],
    ) -> npt.NDArray:
        """Generates predictions for the input sequences."""

        xs_t = torch.tensor(xs, dtype=torch.long).to(self._device)

        model.eval()
        y_pred = model(xs_t).detach().cpu().numpy()

        return y_pred
