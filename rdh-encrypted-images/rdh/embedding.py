"""Stage 3 - Data hiding (data hider) : embed / extract in the ENCRYPTED image.

The top-t bits of every well-predicted pixel (see hybrid_coding) are replaced by
payload bits. The payload = 32-bit length header + message, XOR-ed with a bit
stream derived from the data-hiding key, so the hidden data looks random too.
"""
import numpy as np
from .utils import (bytes_to_bits, bits_to_bytes, int_to_bits, bits_to_int,
                    keystream_bits)

HEADER_BITS = 32


def capacity_bits(good: np.ndarray, t: int) -> int:
    """Maximum message size in bits (header already subtracted)."""
    return max(int(good.sum()) * t - HEADER_BITS, 0)


def _top_bits(img: np.ndarray, good: np.ndarray, t: int) -> np.ndarray:
    vals = (img[good] >> (8 - t)).astype(np.uint8)
    return np.stack([(vals >> (t - 1 - j)) & 1 for j in range(t)], axis=1).reshape(-1)


def embed(enc: np.ndarray, good: np.ndarray, t: int, message: bytes, data_key: str):
    total = int(good.sum()) * t
    payload = np.concatenate([int_to_bits(len(message), HEADER_BITS), bytes_to_bits(message)])
    if len(payload) > total:
        raise ValueError(f"Message too large: need {len(payload)} bits, room for {total}.")
    stream = keystream_bits(data_key, total)
    bits = _top_bits(enc, good, t)
    bits[:len(payload)] = payload ^ stream[:len(payload)]
    b = bits.reshape(-1, t)
    vals = np.zeros(len(b), dtype=np.uint8)
    for j in range(t):
        vals |= (b[:, j] << (t - 1 - j)).astype(np.uint8)
    out = enc.copy()
    low = (1 << (8 - t)) - 1
    out[good] = (enc[good] & low) | (vals << (8 - t)).astype(np.uint8)
    return out, len(payload)


def extract(marked: np.ndarray, good: np.ndarray, t: int, data_key: str) -> bytes:
    bits = _top_bits(marked, good, t)
    plain = bits ^ keystream_bits(data_key, len(bits))
    n = bits_to_int(plain[:HEADER_BITS])
    if n * 8 > len(bits) - HEADER_BITS:
        raise ValueError("Wrong data-hiding key (or no hidden data).")
    return bits_to_bytes(plain[HEADER_BITS:HEADER_BITS + n * 8])
