# Reversible Data Hiding in Encrypted Images with Secret Sharing and Hybrid Coding

**Domain:** Information Security · Cryptography · Digital Image Processing
**Keywords:** RDH, image encryption, CRT secret sharing, hybrid coding, lossless recovery

A working, tested implementation. Secret data is hidden **inside an already-encrypted image**,
the image is split into **n CRT shares**, and any **k shares** give back (a) the hidden message and
(b) the **original image bit-for-bit**.

---------------------------------------------------------------------

## 1. Quick start

```bash
pip install -r requirements.txt          # numpy + Pillow only
python main.py                           # runs all steps, writes outputs/
# open outputs/report.html in your browser   <-- show this to the interviewer
```

Live-demo mode (pauses before every step so you can explain it):

```bash
python main.py --interactive
python main.py --image images/sample.png --k 2 --n 4 --message "Hello interviewer"
python main.py --t 2                      # embed in 2 MSB planes (about 2x capacity)
python -m unittest discover -s tests -v   # 8 automated tests
```

Act as a separate receiver using only some share files:

```bash
python receiver.py outputs/shares/share_1.npz outputs/shares/share_3.npz outputs/shares/share_5.npz \
       --enc-key owner-secret-key --data-key hider-secret-key
```

## 2. Folder structure

```
rdh-encrypted-images/
├── main.py              end-to-end demo (all steps + HTML report)
├── receiver.py          stand-alone receiver (give it any k share files)
├── requirements.txt
├── rdh/
│   ├── utils.py           keystreams, bit helpers, sample image, PSNR / entropy / correlation
│   ├── encryption.py      Stage 1  stream-cipher image encryption (XOR)
│   ├── hybrid_coding.py   Stage 2  prediction-based room creation + RLE/Elias-gamma map coding
│   ├── embedding.py       Stage 3  embed / extract data in the encrypted image
│   ├── secret_sharing.py  Stage 4  (k,n) CRT (Asmuth-Bloom) share / reconstruct
│   ├── pipeline.py        owner / data-hider / receiver orchestration, share file I/O
│   └── report.py          self-contained HTML report generator
├── tests/test_rdh.py    unit + integration tests
├── images/sample.png    sample input (put your own, e.g. Lena/Barbara, here)
└── outputs/             generated: report.html, steps/*.png, shares/*.npz, results.json
```

## 3. How it works (the 3 parties)

```
CONTENT OWNER                     DATA HIDER                       RECEIVER
 original I                                                          k of n shares
   │ hybrid coding (A): predict pixels, find "well-predicted" ones      │ CRT
   │ hybrid coding (B): compress location map (RLE + Elias-gamma)       ▼
   │ encrypt  E = I XOR K  ───────────►  embed message in top bit(s)  marked image E'
   │ + location map                      of well-predicted pixels      │ data key  -> message
                                          │ E'                          │ enc key   -> decrypt, then
                                          ▼                             │ re-predict top bits from
                                    CRT secret sharing                  │ recovered neighbours
                                    E' -> share_1 ... share_n           ▼
                                                                  ORIGINAL IMAGE (lossless)
```

**Hybrid coding** = two coding techniques working together:
1. *Prediction-based MSB coding* creates the room. P = (left + up) >> 1. If the top bit of P equals the
   top bit of the pixel, the receiver can re-derive that bit, so the bit may be overwritten with payload
   and restored later.
2. *Run-length + Elias-gamma coding* compresses the location map (about 14% of raw size on the sample).

**CRT secret sharing (Asmuth-Bloom)**: m0 = 257, pairwise-coprime primes m1 < ... < mn, with
`m0 · (product of k-1 largest) < (product of k smallest)`. Pixel s becomes `s' = s + A·m0` (A random),
`share_i = s' mod m_i`. Any k shares → CRT → s' → `s = s' mod m0`. Fewer than k shares give noise.

**Why lossless?** Only bits the receiver can re-predict are modified; first row/column are references;
CRT is exact; XOR is exact. The test-suite asserts `recovered == original` for every k-subset.

## 4. Results on the sample image (256x256, k=3, n=5)

| Metric | Value |
|---|---|
| Embeddable pixels | 97.1 % (capacity about 0.97 bpp, 7 950 bytes) |
| Location map | 65 025 bits → 8 970 bits (RLE-gamma) |
| Encrypted image entropy / correlation | 7.997 bits / 0.007 |
| Recovery from any 3 of 5 shares | lossless, PSNR = ∞, message exact |
| Forced recovery from 2 shares / wrong key | about 9.6 dB (pure noise) |

## 5. Interview talking points

* **Separability:** data-hiding key → message only; encryption key → image only; both → everything.
* **Why embed in the encrypted domain?** A cloud/data-hider can add metadata, authentication tags or
  watermarks without ever seeing the image.
* **Why secret sharing?** No single storage node holds the image, and loss of up to n-k nodes is tolerated.
* **Why Asmuth-Bloom and not plain Mignotte?** Mignotte leaks information with k-1 shares; the random
  multiple A·m0 in Asmuth-Bloom hides the secret.
* **Capacity vs quality trade-off:** `--t 2` doubles capacity but fewer pixels are well predicted;
  textured images (Baboon) give less capacity than smooth ones (Lena).

## 6. Honest limitations (good to mention yourself)

* This is my own clear implementation of the concept (prediction + entropy coding + CRT sharing);
  it is not a line-by-line reproduction of any single paper's exact algorithm.
* The compressed location map travels in each share's header (it reveals *which* pixels are predictable,
  not their values). A hardened version would embed it in the image or encrypt it.
* The stream cipher is a NumPy PRNG seeded from SHA-256(key), which is fine for a demo but not
  production-grade; use AES-CTR for real deployments.
* Grayscale 8-bit images; colour images can be processed per channel.
