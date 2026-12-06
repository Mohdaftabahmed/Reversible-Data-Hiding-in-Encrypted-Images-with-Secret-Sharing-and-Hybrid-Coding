"""Stage 1 - Image encryption (content owner).

Stream cipher: E = I XOR K, where K is a key-derived pseudo-random image.
XOR is its own inverse, so decrypt == encrypt.
"""
import numpy as np
from .utils import keystream_bytes


def encrypt(img: np.ndarray, key: str) -> np.ndarray:
    return img ^ keystream_bytes(key, img.shape, b"enc")


def decrypt(enc: np.ndarray, key: str) -> np.ndarray:
    return enc ^ keystream_bytes(key, enc.shape, b"enc")
