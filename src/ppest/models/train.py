import dataclasses
import logging
import typing as T

import numpy as np

import torch
import torch.nn
import torch.optim
import torch.utils.data

import scipy.stats
import sklearn.metrics

from ..logging import create_logger


class TrainingHistory(T.TypedDict):
    """Tracks performance metrics and losses across training epochs.

    Attributes:
        epoch: A list of epoch numbers.
        loss: A list of mean training losses per epoch.
        train: A dictionary mapping metric names to lists of their values
            evaluated on the training set.
        test: A dictionary mapping metric names to lists of their values
            evaluated on the test/validation set.
    """
    epoch: list[int]
    loss: list[float]
    train: dict[str, list[T.Any]]
    test: dict[str, list[T.Any]]


class WeightedMSELoss(torch.nn.Module):
    """Calculates the weighted mean squared error loss."""

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Computes the weighted MSE between predictions and targets.

        Args:
            y_pred: A tensor of predicted values.
            y_true: A tensor of ground truth target values.
            weights: A tensor of weights corresponding to each sample. Must
                be broadcastable with `y_pred` and `y_true`.

        Returns:
            A scalar tensor representing the mean weighted squared error.
        """
        return (weights * (y_pred - y_true) ** 2).mean()


@dataclasses.dataclass
class TrainingMetricHistory:
    """Stores the history of performance metrics across training epochs.

    This class provides a container for recording epoch numbers, mean squared
    error (MSE), R2 score, and Spearman correlation values.

    Attributes:
        epoch: A list of recorded epoch numbers.
        mse: A list of mean squared error values.
        r2: A list of R2 coefficients of determination.
        spearman: A list of Spearman rank correlation coefficients.
    """
    epoch: list[int] = dataclasses.field(default_factory=list)
    mse: list[float] = dataclasses.field(default_factory=list)
    r2: list[float] = dataclasses.field(default_factory=list)
    spearman: list[float] = dataclasses.field(default_factory=list)

    def update(self, **kwargs: T.Any) -> None:
        """Appends new metric values to their corresponding attribute lists.

        Args:
            **kwargs: Metric values to record. Keys must match existing
                attribute names.

        Raises:
            KeyError: If a provided key does not match an attribute of the
                class.
        """
        for k, v in kwargs.items():
            if not hasattr(self, k):
                raise KeyError(f"Unknown metric: {k}")
            getattr(self, k).append(v)

    def as_dict(self) -> dict[str, list[T.Any]]:
        """Converts the metric history to a dictionary.

        Returns:
            A dictionary mapping attribute names to their recorded lists.
        """
        return dataclasses.asdict(self)


def _calculate_metrics(
    metric_history: TrainingMetricHistory,
    epoch: int,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    """Calculates and records performance metrics for a given epoch.

    Computes the Mean Squared Error (MSE), R2 score, and Spearman rank
    correlation between true and predicted values, appending them to the
    provided metric history object.

    Args:
        metric_history: The history object to update with the new metrics.
        epoch: The current training epoch number.
        y_true: A 1D array of ground truth target values.
        y_pred: A 1D array of predicted values.
    """
    metric_history.update(
        epoch=epoch,
        mse=float(sklearn.metrics.mean_squared_error(y_true, y_pred)),
        r2=float(sklearn.metrics.r2_score(y_true, y_pred)),
        spearman=float(scipy.stats.spearmanr(y_true, y_pred)[0]),
    )


@torch.no_grad()
def _model_eval(
    epoch: int,
    dataloader: torch.utils.data.DataLoader,
    model: torch.nn.Module,
    metric_history: TrainingMetricHistory,
    device: str | torch.device,
) -> None:
    """Evaluates a model on a dataset and updates the metric history.

    Iterates over the provided dataloader to generate predictions, then
    computes and records the evaluation metrics for the current epoch.

    Args:
        epoch: The current training epoch number.
        dataloader: A DataLoader providing the evaluation data.
        model: The model to evaluate.
        metric_history: The history object to update with new metrics.
        device: The target device for tensor computation (e.g., 'cuda' or 'cpu').
    """
    model.eval()
    ys, yhats = [], []
    for batch in dataloader:
        if len(batch) == 3:
            X, y, _ = batch
        else:
            X, y = batch

        X = X.to(device)
        y = y.to(device)

        yhat = model(X)

        ys.append(y.detach().cpu().numpy().flatten())
        yhats.append(yhat.detach().cpu().numpy().flatten())

    y_true = np.concatenate(ys)
    y_pred = np.concatenate(yhats)

    _calculate_metrics(metric_history, epoch, y_true, y_pred)


def train_model(
    model: torch.nn.Module,
    optimiser: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    dataloader_train: torch.utils.data.DataLoader,
    epochs: int,
    device: str | torch.device,
    dataloader_test: T.Optional[torch.utils.data.DataLoader] = None,
    update: int = 25,
    logger: T.Optional[logging.Logger] = None,
) -> tuple[torch.nn.Module, TrainingHistory]:
    """Trains a model and evaluates it across epochs.

    This function executes a standard training loop. It supports both standard
    batches `(inputs, labels)` and weighted batches `(inputs, labels, weights)`
    by checking the length of the batches yielded by the dataloader. After each
    epoch, it evaluates the model on the training set and optionally a test set,
    recording metrics to a history dictionary.

    Args:
        model: The model to train.
        optimiser: The optimiser.
        criterion: The loss function module.
        dataloader_train: DataLoader providing training batches.
        epochs: Total number of training epochs to run.
        device: The compute device (e.g., 'cpu', 'cuda').
        dataloader_test: Optional DataLoader for validation/testing.
        update: Interval (in epochs) at which to log training progress.
        logger: Optional logger for emitting training progress.

    Returns:
        A tuple containing:
            - model: The trained model.
            - training_history: A dictionary containing losses and
              evaluation metrics across all epochs.

    Raises:
        TypeError: If an invalid logger is provided.
        RuntimeError: If dataloader batches contain an unexpected number of
            elements.
    """

    if logger is None:
        logger = create_logger(None)
    elif not isinstance(logger, logging.Logger):
        raise TypeError(
            "The input `logger` must be an instance of `logging.Logger.`",
        )

    train_metrics = TrainingMetricHistory()
    test_metrics = TrainingMetricHistory()

    training_history: TrainingHistory = {
        "epoch": [],
        "loss": [],
        "train": {},
        "test": {},
    }

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch in dataloader_train:
            optimiser.zero_grad()

            inputs = batch[0]
            labels = batch[1]

            outputs = model(inputs.to(device))

            if len(batch) == 2:
                loss = criterion(
                    outputs.flatten().to(device),
                    labels.to(device),
                )

            elif len(batch) == 3:
                weights = batch[2]
                loss = criterion(
                    outputs.flatten().to(device),
                    labels.to(device),
                    weights.to(device),
                )

            else:
                # Shouldn't reach this condition.
                raise RuntimeError("Number of elements in batch not expected.")

            loss.backward()
            optimiser.step()
            running_loss += loss.item()

        mean_loss = running_loss / len(dataloader_train)
        training_history["epoch"].append(epoch)
        training_history["loss"].append(mean_loss)

        _model_eval(
            epoch,
            dataloader_train,
            model,
            train_metrics,
            device,
        )

        if dataloader_test is not None:
            _model_eval(
                epoch,
                dataloader_test,
                model,
                test_metrics,
                device,
            )

        if (epoch == 0) or ((epoch + 1) % update == 0) or (epoch == epochs - 1):
            status = f"Epoch [{epoch+1:>4}/{epochs:>4}]: Loss={mean_loss:7.4f}."
            status += " Train: "
            status += f"MSE={train_metrics.mse[-1]:7.4f}, "
            status += f"R²={train_metrics.r2[-1]:7.4f}, "
            status += f"Spearman={train_metrics.spearman[-1]:7.4f}."

            if dataloader_test is not None:
                status += " Test: "
                status += f"MSE={test_metrics.mse[-1]:7.4f}, "
                status += f"R²={test_metrics.r2[-1]:7.4f}, "
                status += f"Spearman={test_metrics.spearman[-1]:7.4f}."

            logger.info(status)

    training_history["train"] = train_metrics.as_dict()
    training_history["test"] = test_metrics.as_dict()

    return model, training_history
