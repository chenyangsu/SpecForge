"""Host-side sizing policies for sequence padding and block anchor sampling."""


def padded_sequence_length(length: int) -> int:
    """Use the longest sequence in the batch by default."""
    return length


def anchor_capacity(valid, *, min_anchor: int = 0) -> int:
    """Use the largest number of adjacent valid token pairs in a row."""
    pairs = valid[:, :-1] & valid[:, 1:]
    if min_anchor > 0:
        pairs = pairs[:, min_anchor:]
    return int(pairs.sum(-1).max()) if pairs.shape[1] else 0
