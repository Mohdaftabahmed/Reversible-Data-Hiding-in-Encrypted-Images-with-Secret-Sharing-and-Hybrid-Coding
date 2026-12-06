"""Stage 2 - Hybrid coding.

Two coding techniques are combined:

 (A) Prediction-based MSB coding  -> creates the embedding room.
     Each interior pixel is predicted from its left and upper neighbours:
         P = (left + up) >> 1
     If the top-t bits of P equal the top-t bits of the real pixel, the pixel is
     "well predicted": its top-t bits carry no information the receiver cannot
     re-derive, so they can later be overwritten by secret data and still be
     restored losslessly.  The first row and column are references (never used).

 (B) Run-length + Elias-gamma entropy coding -> compresses the location map
     (which pixels are well predicted) so the side information stays small.
     Falls back to raw bits if that is shorter.
"""
import numpy as np


# ------------------------------------------------------------------ (A) prediction
def predict_mask(img: np.ndarray, t: int = 1) -> np.ndarray:
    """Boolean (H,W) mask: True where the top-t bits are predictable (embeddable)."""
    I = img.astype(np.int32)
    P = (I[1:, :-1] + I[:-1, 1:]) >> 1
    ok = (P >> (8 - t)) == (I[1:, 1:] >> (8 - t))
    good = np.zeros(img.shape, dtype=bool)
    good[1:, 1:] = ok
    return good


def recover_image(decrypted: np.ndarray, good: np.ndarray, t: int = 1) -> np.ndarray:
    """Rebuild the original image from the decrypted (marked) image.

    Well-predicted pixels have corrupted top-t bits; they are re-derived from the
    already-recovered left/up neighbours in raster order.
    """
    H, W = decrypted.shape
    out = decrypted.astype(np.int32).tolist()
    g = good.tolist()
    low = (1 << (8 - t)) - 1
    sh = 8 - t
    for i in range(1, H):
        row, prev = out[i], out[i - 1]
        grow = g[i]
        for j in range(1, W):
            if grow[j]:
                p = (row[j - 1] + prev[j]) >> 1
                row[j] = ((p >> sh) << sh) | (row[j] & low)
    return np.array(out, dtype=np.uint8)


# ------------------------------------------------------------------ (B) entropy coding
def _gamma(n: int) -> str:
    b = bin(n)[2:]
    return "0" * (len(b) - 1) + b


def rle_gamma_encode(bits: np.ndarray) -> str:
    bits = np.asarray(bits, dtype=np.uint8)
    change = np.flatnonzero(np.diff(bits)) + 1
    runs = np.diff(np.concatenate(([0], change, [len(bits)])))
    return str(int(bits[0])) + "".join(_gamma(int(r)) for r in runs)


def rle_gamma_decode(s: str, n: int) -> np.ndarray:
    cur, pos, total, parts = int(s[0]), 1, 0, []
    while total < n:
        z = 0
        while s[pos] == "0":
            z += 1
            pos += 1
        val = int(s[pos:pos + z + 1], 2)
        pos += z + 1
        parts.append(np.full(val, cur, dtype=np.uint8))
        total += val
        cur ^= 1
    return np.concatenate(parts)[:n]


def _pack(bitstr: str) -> str:
    pad = (-len(bitstr)) % 8
    s = bitstr + "0" * pad
    return int(s, 2).to_bytes(len(s) // 8, "big").hex()


def _unpack(hexstr: str, nbits: int) -> str:
    return bin(int(hexstr, 16))[2:].zfill(len(hexstr) * 4)[:nbits]


def encode_location_map(good: np.ndarray) -> dict:
    interior = good[1:, 1:].reshape(-1).astype(np.uint8)
    rle = rle_gamma_encode(interior)
    if len(rle) < len(interior):
        coding, bitstr = "rle-gamma", rle
    else:
        coding, bitstr = "raw", "".join(map(str, interior.tolist()))
    return {"coding": coding, "nbits": len(bitstr), "raw_bits": int(len(interior)),
            "payload_hex": _pack(bitstr)}


def decode_location_map(info: dict, shape) -> np.ndarray:
    H, W = shape
    n = (H - 1) * (W - 1)
    bitstr = _unpack(info["payload_hex"], info["nbits"])
    if info["coding"] == "raw":
        bits = np.frombuffer(bitstr.encode(), dtype=np.uint8) - 48
    else:
        bits = rle_gamma_decode(bitstr, n)
    good = np.zeros(shape, dtype=bool)
    good[1:, 1:] = bits.reshape(H - 1, W - 1).astype(bool)
    return good
