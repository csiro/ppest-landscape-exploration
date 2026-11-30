import logging
import typing as T

import numpy as np
import numpy.typing as npt

import torch
import torch.nn
import torch.optim
import torch.utils.data

import ppest.models.train
from ppest.core.ranking import PredictionOrder
from ppest.models.nn import CNNRegression, EnsembleModel
from .policy import SelectionPolicy


class CNNEnsemblePolicy(SelectionPolicy):

    def __init__(
        self,
        order: PredictionOrder,
        logger: T.Optional[logging.Logger] = None,
        batch_size: int = 128,
        epochs: int = 200,
        learning_rate=0.001,
        weight_decay=0.1,
        ensemble_size: int = 10,
        quantile: T.Optional[float] = 0.9,
        test_time_samples: int = 10,
        device: T.Optional[str] = None,
    ):

        super().__init__(
            name="cnn_ensemble",
            is_trainable=True,
            can_predict=True,
            order=order,
            logger=logger,
        )

        self._batch_size = batch_size
        self._epochs = epochs
        self._learning_rate = learning_rate
        self._weight_decay = weight_decay

        self._ensemble_size = ensemble_size
        self._quantile = quantile
        self._tts = test_time_samples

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

        X_t = torch.tensor(X_train, dtype=torch.long)
        y_t = torch.tensor(y_train, dtype=torch.float32)
        assert len(X_t) == len(y_t)

        return torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(X_t, y_t),
            batch_size=self._batch_size,
            shuffle=True,
        )

    def __make_test_dataloader(
        self,
        X_test: npt.NDArray[np.int_],
        y_test: npt.NDArray[np.floating],
    ):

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

        dataloader_train = self.__make_train_dataloader(X_train, y_train)

        if (X_test is not None) and (y_test is not None):
            dataloader_test = self.__make_test_dataloader(X_test, y_test)
        else:
            dataloader_test = None

        model = EnsembleModel(
            base_class=CNNRegression,
            init_kwargs={},
            ensemble_size=self._ensemble_size,
        )
        model.to(self._device)

        optimiser = torch.optim.AdamW(
            model.parameters(),
            lr=self._learning_rate,
            weight_decay=self._weight_decay,
        )

        criterion = torch.nn.MSELoss()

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

        xs_t = torch.tensor(xs, dtype=torch.long).to(self._device)

        model.eval()
        if self._quantile is None:
            y = model(xs_t)
        else:
            y = model.quantile(
                xs_t,
                q=self._quantile,
                test_time_samples=self._tts,
            )

        return y.detach().cpu().numpy()
