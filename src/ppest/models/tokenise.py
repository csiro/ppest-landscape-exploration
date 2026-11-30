import numpy as np
import typing as T


AA = "-ACDEFGHIKLMNPQRSTVWY"
AA_TO_INT = {aa: i for i, aa in enumerate(AA)}


def encode_sequence(
    seq: str,
    max_len: T.Optional[int] = None,
) -> np.ndarray:
    """Encode a (single) protein sequence into amino-acid tokens.

    Maps characters in the sequence to integer tokens. If `max_len` is
    provided and is greater than the length of `seq`, the output array is
    zero-padded at the end to reach `max_len`. Note that sequences longer
    than `max_len` are not truncated.

    Args:
        seq: A string sequence comprised of the amino acid alphabet.
        max_len: Optional length to zero-pad the sequence to.

    Returns:
        A 1D numpy array of integer tokens (uint8) with shape
        (max(len(seq), max_len or 0),).
    """
    slen = len(seq)
    if max_len is not None:
        slen = max(max_len, slen)

    arr = np.zeros(slen, dtype=np.uint8)
    for i, aa in enumerate(seq):
        arr[i] = AA_TO_INT.get(aa, 0)

    return arr
