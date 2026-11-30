"""Functions for generating and exporting ESM2 protein embeddings.

This module provides the logic for loading pre-trained ESM2 models, processing
protein sequences in batches, and saving high-dimensional embeddings to CSV
format.
"""

# Standard library imports.
import os
import pathlib
import textwrap

# Third party imports.
import numpy as np
import pandas as pd
import torch
import transformers

# Local application/library specific imports.
from .utils import _format_paragraph, export_dataframe


def load_esm_model(
    model_name: str = "facebook/esm2_t33_650M_UR50D",
    use_last4: bool = True,
    transformers_cache: str | pathlib.Path | None = None,
    device: torch.device | None = None,
) -> tuple[transformers.PreTrainedModel, transformers.PreTrainedTokenizerBase]:
    """Initialises and returns an ESM model and its associated tokeniser.

    This function loads a pre-trained ESM2 model from Hugging Face, configures
    it for inference, and moves it to the specified compute device.

    Args:
        model_name: The Hugging Face identifier for the ESM model.
        use_last4: If `True`, the model is configured to output all hidden
            states, enabling downstream averaging of the final four layers.
        transformers_cache: Optional path to the Hugging Face cache directory.
        device: The `torch.device` to load the model onto. If `None`, 'cuda' is
            used if available, otherwise 'cpu'.

    Returns:
        A tuple containing the loaded `PreTrainedModel` and
        `PreTrainedTokenizerBase`.
    """
    if transformers_cache is not None:
        os.environ["TRANSFORMERS_CACHE"] = str(transformers_cache)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokeniser = transformers.AutoTokenizer.from_pretrained(model_name)
    model = transformers.AutoModel.from_pretrained(
        model_name, output_hidden_states=use_last4
    )

    model.eval().to(device)
    print(f"Loaded {model_name} on {device}")

    return model, tokeniser


@torch.no_grad()
def _embed_batch(
    batch_seqs: list[str],
    model: transformers.PreTrainedModel,
    tokeniser: transformers.PreTrainedTokenizerBase,
    max_len_tokens: int = 1022,
    use_last4: bool = True,
) -> np.ndarray:
    """Generates embeddings for a batch of sequences using an ESM model.

    This function processes sequences through the provided model and tokeniser,
    handles special token masking, and aggregates hidden states via mean pooling
    to produce a single embedding vector per sequence.

    Args:
        batch_seqs: The list of amino acid sequences to embed.
        model: The pre-trained `transformers` model.
        tokeniser: The associated `transformers` tokeniser.
        max_len_tokens: The maximum number of tokens allowed before truncation.
        use_last4: If `True`, the mean of the last four hidden states is used as
            the representation; otherwise, the final hidden state is used.

    Returns:
        A `np.ndarray` containing the embedding vectors with shape
        `(batch_size, embedding_dimension)`.
    """
    device = model.device
    amp_dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    proc = batch_seqs
    enc = tokeniser(
        proc,
        add_special_tokens=True,
        padding=True,
        truncation=True,
        max_length=max_len_tokens,
        return_tensors="pt",
    ).to(device)

    with torch.autocast(
        device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")
    ):
        out = model(**enc)

    if use_last4 and hasattr(out, "hidden_states") and out.hidden_states is not None:
        tok_reps = torch.mean(torch.stack(out.hidden_states[-4:]), dim=0)
    else:
        tok_reps = out.last_hidden_state

    input_ids = enc["input_ids"]
    attn = enc["attention_mask"].bool()
    specials = set()
    for name in [
        "cls_token_id",
        "sep_token_id",
        "eos_token_id",
        "bos_token_id",
        "pad_token_id",
    ]:
        val = getattr(tokeniser, name, None)
        if val is not None:
            specials.add(int(val))

    special_mask = torch.zeros_like(attn)
    if specials:
        for s_id in specials:
            special_mask |= input_ids == s_id

    use_mask = attn & (~special_mask)
    empty = use_mask.sum(dim=1) == 0
    if empty.any():
        use_mask[empty] = attn[empty]

    m = use_mask.unsqueeze(-1).float()
    summed = (tok_reps * m).sum(dim=1)
    denom = m.sum(dim=1).clamp(min=1.0)
    seq_reps = summed / denom
    return seq_reps.cpu().numpy()


def generate_embeddings(
    sequences: list[str],
    model: transformers.PreTrainedModel,
    tokeniser: transformers.PreTrainedTokenizerBase,
    batch_size: int = 32,
    encoder_name: str = "esm2",
) -> np.ndarray:
    """Generates ESM embeddings for a list of sequences in batches.

    This function iterates through the input sequences, processing them in
    specified batch sizes to generate high-dimensional embeddings. It provides
    real-time progress updates to standard output.

    Args:
        sequences: The list of amino acid sequences to embed.
        model: The pre-trained `transformers` model.
        tokeniser: The associated `transformers` tokeniser.
        batch_size: The number of sequences to process in each batch.
        encoder_name: A descriptive name for the encoder used in progress
            reporting.

    Returns:
        A `np.ndarray` containing the concatenated embeddings for all input
        sequences.
    """
    embeddings = []
    i = 0
    total = len(sequences)
    next_update = 0

    print(f"Embedding ({encoder_name})")
    while i < total:
        batch = sequences[i : i + batch_size]
        embeddings.append(_embed_batch(batch, model, tokeniser))
        i += batch_size

        percent = (min(i, total) / total) * 100
        if percent >= next_update:
            print(
                f"    Progress: {int(percent):3d}% "
                f"({min(i, total):4d}/{total:4d})"
            )
            next_update += 10

    return np.vstack(embeddings)


def _generate_embeddings_header() -> str:
    """Generates a formatted CSV header block for the ESM2 embeddings file.

    The header includes a title, dataset description, technical configuration
    used during generation, and column definitions for the high-dimensional
    outputs.

    Returns:
        A formatted string containing the CSV comment header.
    """

    title = "ESM2 embeddings for the PpEST-like clade of SGNH-hydrolases."

    description = _format_paragraph(
        """\
        This dataset contains the ESM2 embeddings for the PpEST-like clade of
        SGNH-hydrolases. Each row in the CSV corresponds to a single protein
        sequence and each column represents a dimension of the embedding vector.
        """
    )

    header = r"""
    # {title}
    #
    {description}
    #
    # The following model, tokeniser and post-processing were used to generate
    # the embedding vectors:
    #
    #     Framework:      Hugging Face Transformers v4.x
    #     PyTorch:        >= 2.0 with CUDA acceleration
    #
    #     Tokeniser:      AutoTokenizer.from_pretrained('facebook/esm2_t33_650M_UR50D')
    #     Tokens removed: [CLS], [EOS], [PAD]
    #     Max length:     1022 tokens
    #
    #     Model:          facebook/esm2_t33_650M_UR50D
    #     Architecture:   33-layer Transformer encoder
    #     Hidden size:    1280
    #     Vocabulary:     33 amino acid and special tokens (UR50D training set)
    #     Source:         https://huggingface.co/facebook/esm2_t33_650M_UR50D
    #
    # The mean of the last 4 hidden layers are used as the embedding vectors. The
    # final result is normalised.
    #
    # Column description:
    #
    #     accession: NCBI accession number (e.g., 'WP_003460012.1').
    #     0:         First embedding dimension.
    #     1:         Second embedding dimension.
    #     ...
    #     1279:      Final embedding dimension.
    #
    #
    """
    header = textwrap.dedent(header[1:]).format(
        title=title,
        description=description,
    )

    return header


def embeddings_to_csv(
    target: str | pathlib.Path,
    ppest_df: pd.DataFrame,
    embeddings: np.ndarray,
) -> None:
    """Exports generated ESM2 embeddings to a CSV file.

    This function formats the high-dimensional embedding array into a wide
    `pd.DataFrame`, concatenates it with sequence accessions, and writes the
    result to a CSV file with a descriptive header block.

    Args:
        target: The file path where the processed CSV will be saved.
        ppest_df: A `pd.DataFrame` containing canonical PpEST sequence info
            (must include an 'accession' column).
        embeddings: A `np.ndarray` of embeddings with shape
            `(n_sequences, n_dimensions)`.

    Raises:
        IOError: If the parent directory of `target` does not exist.
        TypeError: If any input is an invalid type.
    """

    if not isinstance(ppest_df, pd.DataFrame):
        raise TypeError("The input `ppest_df` must be a pandas DataFrame.")

    if not isinstance(embeddings, np.ndarray):
         raise TypeError("The input `embeddings` must be a numpy array.")

    if not isinstance(target, (str, pathlib.Path)):
        raise TypeError("The input `target` must be a string or path object.")

    target_path = pathlib.Path(target)
    if not target_path.parent.exists():
        raise IOError(
            f"The parent directory of '{target}' does not exist: "
            f"'{target_path.parent}'."
        )

    # Format embeddings into wide DataFrame.
    n_dim = embeddings.shape[1]
    embedding_dims = pd.DataFrame(
        embeddings, columns=[str(i) for i in range(n_dim)]
    )

    # Prepare DataFrame for CSV export.
    df_embeddings = pd.concat(
        [
            ppest_df["accession"],
            embedding_dims
        ],
        axis=1,
    )

    header = _generate_embeddings_header()
    export_dataframe(target, header, df_embeddings)
