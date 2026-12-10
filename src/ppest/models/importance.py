import torch
import typing as T
from torch import nn
from captum.attr import IntegratedGradients


def _get_token_embedding_layer(member: nn.Module) -> nn.Embedding:
    """Extracts the token embedding layer from a model member.

    Args:
        member: A model instance (e.g., `CNNRegression`) that contains an
            `embedding` attribute where the first element is an `nn.Embedding`.

    Returns:
        The extracted `nn.Embedding` layer.
    """
    return member.embedding[0]  # type: ignore


def position_importance_ensemble_IG(
    ensemble_model: nn.Module,
    X_idx: torch.Tensor,
    n_steps: int = 128,
    agg: T.Literal["abs_sum", "l2", "signed_sum"] = "signed_sum",
    normalise_per_seq: bool = False,
    baseline: T.Literal["zero", "current"] = "zero",
    get_embedding_layer: T.Callable[
        [nn.Module], nn.Embedding
    ] = _get_token_embedding_layer,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Compute Integrated Gradients attribution for an ensemble model.

    Calculates the importance of each sequence position by averaging the
    attribution scores across all members of the ensemble. Attribution is
    computed with respect to the input embeddings.

    Args:
        ensemble_model: The ensemble model containing a list of members.
        X_idx: A tensor of integer-encoded sequences with shape (batch, length).
        n_steps: The number of approximation steps used by Integrated Gradients.
        agg: The method for aggregating attributions across the embedding
            dimension. Must be one of 'abs_sum', 'l2', or 'signed_sum'.
        normalise_per_seq: If True, scores for each sequence are min-max
            normalised to the range [0, 1].
        baseline: The baseline input for attribution. 'zero' uses an all-zero
            embedding (representing the padding token), while 'current'
            effectively cancels attribution (not recommended for standard IG).
        get_embedding_layer: A function that extracts the embedding layer from
            a model member.

    Returns:
        A tuple containing:
            - mean_importance: The average attribution across the ensemble
              with shape (batch, length).
            - member_importances: A list of attribution tensors for each
              individual member of the ensemble.

    Raises:
        ValueError: If an invalid `agg` or `baseline` is provided.
    """

    pos_import_members = []
    for member in ensemble_model.ensemble:
        # init embedding input & baseline
        emb0 = get_embedding_layer(member)(X_idx)  # (B, L, D) float
        emb0 = emb0.detach().requires_grad_(True)
        if baseline == "zero":
            base = torch.zeros_like(emb0)
        elif baseline == "current":
            base = (
                emb0.detach() * 0
            )  # current-point baseline isn't standard IG, but allowed
        else:
            raise ValueError("baseline ∈ {'zero','current'}")

        ig = IntegratedGradients(
            lambda emb_in, xidx: _forward_with_emb_input(member, emb_in, xidx)
        )

        # (B, L, D) attributions wrt embedding input
        attrs = ig.attribute(
            inputs=emb0,
            baselines=base,
            additional_forward_args=(X_idx,),
            n_steps=n_steps,
            return_convergence_delta=False,
        )

        # reduce over D -> (B, L)
        if agg == "abs_sum":
            pos_scores = attrs.abs().sum(dim=-1)
        elif agg == "l2":
            pos_scores = torch.linalg.vector_norm(attrs, ord=2, dim=-1)
        elif agg == "signed_sum":
            pos_scores = attrs.sum(dim=-1)
        else:
            raise ValueError("agg must be one of {'abs_sum','l2','signed_sum'}")

        if normalise_per_seq:
            mins = pos_scores.min(dim=1, keepdim=True).values
            maxs = pos_scores.max(dim=1, keepdim=True).values
            pos_scores = (pos_scores - mins) / (maxs - mins).clamp_min(1e-12)

        pos_import_members.append(pos_scores)

    pos_import_mean = torch.stack(pos_import_members, dim=0).mean(
        dim=0
    )  # (B, L)
    return pos_import_mean, pos_import_members


def _forward_with_emb_input(
    member: nn.Module,
    emb_input: torch.Tensor,
    X_idx: torch.Tensor,
) -> torch.Tensor:
    """Inject precomputed embeddings at the Embedding layer for attribution.

    This helper function monkey-patches the model's embedding layer to return
    provided embeddings instead of looking them up. This is required by
    Captum's Integrated Gradients when computing attribution with respect to
    embeddings rather than discrete tokens.

    Args:
        member: The model member whose embedding layer will be patched.
        emb_input: The precomputed embeddings to inject.
        X_idx: The original input indices (provided as context for the forward
            pass).

    Returns:
        The model output (e.g., a scalar prediction per sample).
    """
    emb_layer = _get_token_embedding_layer(member)

    class _EmbedShim(nn.Module):
        def __init__(self, ret):
            super().__init__()
            self.ret = ret

        def forward(self, idx):
            return self.ret

    orig = emb_layer.forward
    emb_layer.forward = _EmbedShim(emb_input).forward
    try:
        out = member(X_idx)  # scalar per sample
    finally:
        emb_layer.forward = orig
    return out
