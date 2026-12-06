"""Orchestration of the three parties: content owner, data hider, receiver."""
import json
import numpy as np
from . import encryption, hybrid_coding, embedding
from .secret_sharing import AsmuthBloom


# ----------------------------------------------------------------- content owner
def owner_encrypt(img, enc_key, t=1):
    good = hybrid_coding.predict_mask(img, t)               # hybrid coding (A)
    aux = hybrid_coding.encode_location_map(good)           # hybrid coding (B)
    enc = encryption.encrypt(img, enc_key)
    return enc, good, aux


# ----------------------------------------------------------------- data hider
def hider_embed(enc, aux, t, message: bytes, data_key):
    good = hybrid_coding.decode_location_map(aux, enc.shape)
    return embedding.embed(enc, good, t, message, data_key)


def make_shares(marked, aux, t, k, n, seed=None):
    scheme = AsmuthBloom(k, n)
    shares = scheme.split(marked, seed)
    header = {"shape": list(marked.shape), "t": t, "k": k, "n": n,
              "m0": scheme.m0, "moduli": scheme.moduli, "location_map": aux}
    return scheme, shares, header


def save_shares(shares, header, folder):
    paths = []
    for i, s in enumerate(shares):
        p = f"{folder}/share_{i + 1}.npz"
        np.savez_compressed(p, data=s, index=i, header=json.dumps(header))
        paths.append(p)
    return paths


def load_shares(paths):
    shares, header = {}, None
    for p in paths:
        z = np.load(p, allow_pickle=False)
        shares[int(z["index"])] = z["data"]
        header = json.loads(str(z["header"]))
    return shares, header


# ----------------------------------------------------------------- receiver
def _marked_from_shares(shares, header, allow_fewer=False):
    scheme = AsmuthBloom(header["k"], header["n"])
    return scheme.reconstruct(shares, allow_fewer)


def receiver_extract(shares, header, data_key):
    """Data-hiding key holder: reads the secret message (image stays encrypted)."""
    marked = _marked_from_shares(shares, header)
    good = hybrid_coding.decode_location_map(header["location_map"], tuple(header["shape"]))
    return embedding.extract(marked, good, header["t"], data_key)


def receiver_recover(shares, header, enc_key, allow_fewer=False):
    """Encryption-key holder: lossless recovery of the original image."""
    marked = _marked_from_shares(shares, header, allow_fewer)
    good = hybrid_coding.decode_location_map(header["location_map"], tuple(header["shape"]))
    decrypted = encryption.decrypt(marked, enc_key)
    return hybrid_coding.recover_image(decrypted, good, header["t"]), decrypted, marked
