import itertools
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rdh import utils, encryption, hybrid_coding, embedding, pipeline
from rdh.secret_sharing import AsmuthBloom


class TestRDH(unittest.TestCase):
    def setUp(self):
        self.img = utils.sample_image(96)

    def test_encrypt_roundtrip(self):
        e = encryption.encrypt(self.img, "k")
        self.assertTrue(np.array_equal(encryption.decrypt(e, "k"), self.img))
        self.assertFalse(np.array_equal(e, self.img))

    def test_rle_roundtrip(self):
        for t in (1, 2, 3):
            good = hybrid_coding.predict_mask(self.img, t)
            info = hybrid_coding.encode_location_map(good)
            back = hybrid_coding.decode_location_map(info, good.shape)
            self.assertTrue(np.array_equal(good, back))

    def test_secret_sharing_all_subsets(self):
        for k, n in [(2, 3), (3, 5), (4, 6), (5, 8)]:
            s = AsmuthBloom(k, n)
            shares = s.split(self.img, seed=1)
            for combo in itertools.combinations(range(n), k):
                rec = s.reconstruct({i: shares[i] for i in combo})
                self.assertTrue(np.array_equal(rec, self.img), (k, n, combo))

    def test_too_few_shares(self):
        s = AsmuthBloom(3, 5)
        shares = s.split(self.img)
        with self.assertRaises(ValueError):
            s.reconstruct({0: shares[0], 1: shares[1]})
        wrong = s.reconstruct({0: shares[0], 1: shares[1]}, allow_fewer=True)
        self.assertFalse(np.array_equal(wrong, self.img))

    def test_embed_extract(self):
        for t in (1, 2, 3):
            enc, good, aux = pipeline.owner_encrypt(self.img, "ek", t)
            marked, _ = pipeline.hider_embed(enc, aux, t, b"hello world", "dk")
            self.assertEqual(embedding.extract(marked, good, t, "dk"), b"hello world")

    def test_full_pipeline_lossless(self):
        for t in (1, 2):
            msg = b"secret payload 123"
            enc, good, aux = pipeline.owner_encrypt(self.img, "ek", t)
            marked, _ = pipeline.hider_embed(enc, aux, t, msg, "dk")
            _, shares, header = pipeline.make_shares(marked, aux, t, 3, 5)
            for combo in itertools.combinations(range(5), 3):
                sub = {i: shares[i] for i in combo}
                rec, _, _ = pipeline.receiver_recover(sub, header, "ek")
                self.assertTrue(np.array_equal(rec, self.img))
                self.assertEqual(pipeline.receiver_extract(sub, header, "dk"), msg)

    def test_wrong_keys(self):
        enc, good, aux = pipeline.owner_encrypt(self.img, "ek", 1)
        marked, _ = pipeline.hider_embed(enc, aux, 1, b"msg", "dk")
        _, shares, header = pipeline.make_shares(marked, aux, 1, 2, 3)
        sub = {0: shares[0], 1: shares[1]}
        rec, _, _ = pipeline.receiver_recover(sub, header, "bad")
        self.assertFalse(np.array_equal(rec, self.img))
        self.assertNotEqual(self._try_extract(sub, header, "bad"), b"msg")

    @staticmethod
    def _try_extract(sub, header, key):
        try:
            return pipeline.receiver_extract(sub, header, key)
        except ValueError:
            return None

    def test_capacity_error(self):
        enc, good, aux = pipeline.owner_encrypt(self.img, "ek", 1)
        with self.assertRaises(ValueError):
            pipeline.hider_embed(enc, aux, 1, b"x" * 100000, "dk")


if __name__ == "__main__":
    unittest.main()
