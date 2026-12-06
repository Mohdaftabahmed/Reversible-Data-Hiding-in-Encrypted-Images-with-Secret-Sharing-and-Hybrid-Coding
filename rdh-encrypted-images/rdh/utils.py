"""Helpers: key-derived streams, bit conversion, image I/O, sample image, metrics."""
import hashlib
import numpy as np
from PIL import Image


# ----------------------------------------------------------------- keys / streams
def _rng(key: str, label: bytes):
    digest = hashlib.sha256(label + key.encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def keystream_bytes(key: str, shape, label: bytes = b"enc") -> np.ndarray:
    """Pseudo-random byte image derived from a secret key (stream cipher keystream)."""
    return _rng(key, label).integers(0, 256, size=shape, dtype=np.uint8)


def keystream_bits(key: str, n: int, label: bytes = b"data") -> np.ndarray:
    """Pseudo-random bit stream derived from a secret key."""
    return _rng(key, label).integers(0, 2, size=n, dtype=np.uint8)


# ----------------------------------------------------------------- bit helpers
def bytes_to_bits(b: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(b, dtype=np.uint8))


def bits_to_bytes(bits: np.ndarray) -> bytes:
    return np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes()


def int_to_bits(v: int, n: int) -> np.ndarray:
    return np.array([(v >> (n - 1 - i)) & 1 for i in range(n)], dtype=np.uint8)


def bits_to_int(bits) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


# ----------------------------------------------------------------- images
def load_image(path: str, size: int = None) -> np.ndarray:
    img = Image.open(path).convert("L")
    if size:
        img = img.resize((size, size), Image.LANCZOS)
    return np.array(img, dtype=np.uint8)


def save_image(arr: np.ndarray, path) -> None:
    Image.fromarray(np.asarray(arr).astype(np.uint8)).save(path)


def sample_image(size: int = 256, seed: int = 7) -> np.ndarray:
    """Synthetic natural-looking grayscale image (used when no image is supplied)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float64) / size
    img = 75 + 70 * x + 35 * np.sin(2 * np.pi * y * 1.3) * np.cos(2 * np.pi * x * 0.9)
    d = np.hypot(x - 0.68, y - 0.30)
    img += 85 * np.exp(-(d / 0.16) ** 4)                       # bright "sun"
    box = (x > 0.10) & (x < 0.36) & (y > 0.55) & (y < 0.88)    # dark block
    img[box] = 30 + 40 * y[box]
    stripes = (x > 0.58) & (y > 0.62) & (((x + y) * 22).astype(int) % 2 == 0)
    img[stripes] += 45                                         # textured corner
    img += rng.normal(0, 2.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def histogram_image(img: np.ndarray, h: int = 120) -> np.ndarray:
    counts = np.bincount(img.ravel(), minlength=256).astype(float)
    counts /= max(counts.max(), 1)
    canvas = np.full((h, 512), 255, np.uint8)
    for v in range(256):
        hh = int(counts[v] * (h - 1))
        if hh > 0:
            canvas[h - hh:, v * 2:v * 2 + 2] = 60
    return canvas


# ----------------------------------------------------------------- metrics
def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def entropy(img: np.ndarray) -> float:
    counts = np.bincount(img.ravel(), minlength=256)
    p = counts[counts > 0] / img.size
    return float(-(p * np.log2(p)).sum())


def adjacent_correlation(img: np.ndarray) -> float:
    a = img[:, :-1].ravel().astype(np.float64)
    b = img[:, 1:].ravel().astype(np.float64)
    return float(np.corrcoef(a, b)[0, 1])
