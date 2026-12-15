"""Conservative reconstruction batch sizing; never changes tokens or graph coverage."""

ATTENTION_MATRIX_BUDGET_BYTES = 1024 ** 3


def connection_chunk_size(requested, length, attention_heads, element_bytes):
    """Cap one [batch, heads, tokens, tokens] attention tensor at approximately 1 GiB.

    The whole backward uses additional buffers; this is a conservative batch cap,
    not a claim that the entire worker fits in a fixed amount of device memory.
    """
    if any(type(value) is not int or value < 1
           for value in (requested, length, attention_heads, element_bytes)):
        raise ValueError("Chunk, token, head, and dtype sizes must be positive integers")
    rows = max(1, ATTENTION_MATRIX_BUDGET_BYTES // (attention_heads * length * length * element_bytes))
    cap = 1 << (rows.bit_length() - 1)
    return min(requested, length, cap)
