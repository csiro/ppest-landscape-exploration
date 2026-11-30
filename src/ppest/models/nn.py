import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Batch-first sinusoidal positional encoding.

    Adds information about the relative or absolute position of the tokens
    in the sequence. The positional encodings have the same dimension as
    the embeddings so that the two can be summed.
    """

    def __init__(self, emb_size: int, maxlen: int = 5000) -> None:
        """Initialises the positional encoding layer.

        Args:
            emb_size: The embedding dimension size.
            maxlen: The maximum sequence length to pre-compute encodings for.
        """
        super(PositionalEncoding, self).__init__()
        den = torch.exp(
            -torch.arange(0, emb_size, 2) * math.log(10000) / emb_size
        )
        pos = torch.arange(0, maxlen).reshape(maxlen, 1)
        pos_embedding = torch.zeros((maxlen, emb_size))
        pos_embedding[:, 0::2] = torch.sin(pos * den)
        pos_embedding[:, 1::2] = torch.cos(pos * den)
        pos_embedding = pos_embedding.unsqueeze(0)

        self.register_buffer("pos_embedding", pos_embedding)

    def forward(
        self, token_embedding: torch.Tensor, pos_ind: int = 0
    ) -> torch.Tensor:
        """Adds positional encodings to the input token embeddings.

        Args:
            token_embedding: A tensor of shape (batch_size, sequence_length,
                embedding_dim) containing the token embeddings.
            pos_ind: The starting position index. Defaults to 0.

        Returns:
            A tensor of the same shape as `token_embedding` with positional
            encodings added.
        """
        if token_embedding.ndim < 2:
            inds = torch.tensor([pos_ind])
        else:
            inds = torch.arange(pos_ind, pos_ind + token_embedding.size(1))
        return token_embedding + self.pos_embedding[:, inds, :]


class CNNRegression(nn.Module):
    """A 1D Convolutional Neural Network for sequence regression.

    This model comprises an embedding layer with positional encoding, followed
    by two 1D convolutional layers with LeakyReLU activation, max pooling, and
    dropout. The output is produced by a fully connected regression head after
    global average pooling.
    """

    def __init__(
        self,
        alpha_len: int = 21,
        embedding_dim: int = 16,
        ckernel: int = 7,
        xkernel: int = 2,
        xstride: int = 2,
        cfilter_size: int = 128,
        linear_size: int = 64,
    ) -> None:
        """Initialises the CNN regression model.

        Args:
            alpha_len: The size of the amino acid alphabet (vocabulary size).
            embedding_dim: The dimensionality of the token embeddings.
            ckernel: The kernel size for the 1D convolutional layers.
            xkernel: The kernel size for the max pooling layers.
            xstride: The stride for the max pooling layers.
            cfilter_size: The number of output channels for the conv layers.
            linear_size: The number of hidden units in the first linear layer.
        """
        super().__init__()
        self.embedding = nn.Sequential(
            nn.Embedding(num_embeddings=alpha_len, embedding_dim=embedding_dim),
            PositionalEncoding(emb_size=embedding_dim, maxlen=1000),
        )

        self.conv_layers = nn.Sequential(
            nn.Conv1d(
                in_channels=embedding_dim,
                out_channels=cfilter_size,
                kernel_size=ckernel,
            ),
            nn.LeakyReLU(),
            nn.MaxPool1d(kernel_size=xkernel, stride=xstride),
            nn.Dropout(0.5),
            nn.Conv1d(
                in_channels=cfilter_size,
                out_channels=cfilter_size,
                kernel_size=ckernel,
            ),
            nn.LeakyReLU(),
            nn.MaxPool1d(kernel_size=xkernel, stride=xstride),
            nn.Dropout(0.5),
        )

        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

        self.fc_layers = nn.Sequential(
            nn.Linear(cfilter_size, linear_size),
            nn.Dropout(0.5),
            nn.LeakyReLU(),
            nn.Linear(linear_size, 1),
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Performs a forward pass on the input sequence indices.

        Args:
            X: A tensor of shape (batch_size, sequence_length) containing
                integer-encoded amino acid tokens.

        Returns:
            A 1D tensor of shape (batch_size,) containing the predicted
            regression values.
        """
        X = self.embedding(X).permute(0, 2, 1)
        X = self.conv_layers(X)
        X = self.global_avg_pool(X)
        X = self.fc_layers(X).squeeze()
        return X


class EnsembleModel(nn.Module):
    """Wrapper for creating an ensemble of models."""

    def __init__(
        self,
        base_class: torch.nn.Module,
        init_kwargs: dict,
        ensemble_size: int = 10,
    ) -> None:
        """Initialises the ensemble model.

        Args:
            base_class: The class of the underlying model (e.g., `CNNRegression`).
            init_kwargs: A dictionary of keyword arguments passed to the
                `base_class` constructor.
            ensemble_size: The number of model instances to create.
        """
        super().__init__()
        self.init_kwargs = init_kwargs
        self.ensemble_size = ensemble_size
        self.ensemble = torch.nn.ModuleList(
            [base_class(**init_kwargs) for _ in range(ensemble_size)]
        )

    def forward(
        self,
        X: torch.Tensor,
        return_samples: bool = False,
    ) -> torch.Tensor:
        """Performs a forward pass across all ensemble members.

        Args:
            X: Input tensor of indices or features.
            return_samples: If True, returns the individual predictions from
                each member. If False, returns the ensemble mean.

        Returns:
            If `return_samples` is True, a tensor of shape (batch_size,
            ensemble_size). Otherwise, a tensor of shape (batch_size,)
            containing the mean prediction.
        """
        samples = torch.vstack([m(X).squeeze() for m in self.ensemble]).T
        if not return_samples:
            return samples.mean(dim=1)
        else:
            return samples

    def quantile(
        self,
        X: torch.Tensor,
        q: float,
        test_time_samples: int = 0,
    ) -> torch.Tensor:
        """Computes the q-th empirical quantile of the ensemble predictions.

        This method supports both epistemic uncertainty (via the ensemble)
        and optionally aleatoric/MC-dropout uncertainty if the members
        behave stochastically during training mode.

        Args:
            X: Input tensor of indices or features.
            q: The quantile to compute (between 0 and 1).
            test_time_samples: The number of additional stochastic passes
                (in training mode) to perform per ensemble member.

        Returns:
            A 1D tensor of shape (batch_size,) containing the q-th quantile.
        """
        self.eval()
        samples0 = self.forward(X, return_samples=True)
        samples = [samples0]
        self.train()
        for _ in range(test_time_samples):
            samples.append(self.forward(X, return_samples=True))
        self.eval()
        samples = torch.hstack(samples)
        eq = torch.quantile(samples, q=q, dim=1)
        return eq
