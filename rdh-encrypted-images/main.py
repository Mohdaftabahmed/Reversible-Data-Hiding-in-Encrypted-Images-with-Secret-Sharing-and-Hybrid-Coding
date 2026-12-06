"""End-to-end demo: Reversible Data Hiding in Encrypted Images
with Secret Sharing (CRT / Asmuth-Bloom) and Hybrid Coding.

Run:  python main.py                (uses a built-in sample image)
      python main.py --image images/lena.png --interactive
Then open  outputs/report.html  in a browser.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from rdh import utils, hybrid_coding, embedding, pipeline
from rdh.report import Report


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--image", help="grayscale/colour image path (default: built-in sample)")
    p.add_argument("--size", type=int, default=256, help="resize image to SIZE x SIZE (default 256)")
    p.add_argument("--message", default="Confidential: this text is hidden inside an encrypted image!")
    p.add_argument("--enc-key", default="owner-secret-key")
    p.add_argument("--data-key", default="hider-secret-key")
    p.add_argument("--k", type=int, default=3, help="shares needed to recover (threshold)")
    p.add_argument("--n", type=int, default=5, help="total shares produced")
    p.add_argument("--t", type=int, default=1, choices=[1, 2, 3], help="MSB planes used for embedding")
    p.add_argument("--interactive", action="store_true", help="pause after every step (for live demo)")
    p.add_argument("--out", default="outputs")
    return p.parse_args()


def main():
    a = parse()
    out = Path(a.out)
    (out / "steps").mkdir(parents=True, exist_ok=True)
    (out / "shares").mkdir(parents=True, exist_ok=True)
    save = lambda name, arr: utils.save_image(arr, out / "steps" / name)

    def stage(title):
        print(f"\n{'=' * 70}\n  {title}\n{'=' * 70}")
        if a.interactive:
            input("  [press Enter to run this step] ")

    rep = Report("Reversible Data Hiding in Encrypted Images",
                 f"Secret sharing (CRT, ({a.k},{a.n}) threshold) + hybrid coding  |  "
                 f"{a.size}x{a.size} grayscale  |  t = {a.t} MSB plane(s)")

    # ---------------------------------------------------------------- 0. original
    stage("STEP 0  Load original image")
    img = utils.load_image(a.image, a.size) if a.image else utils.sample_image(a.size)
    save("0_original.png", img)
    print(f"  image {img.shape}, entropy={utils.entropy(img):.3f} bits, "
          f"adjacent-pixel correlation={utils.adjacent_correlation(img):.3f}")
    rep.section("Original image (content owner)",
                "The plain 8-bit grayscale image. Neighbouring pixels are strongly correlated "
                "and the histogram is structured: this is what encryption must hide.",
                [("Original", img), ("Histogram", utils.histogram_image(img), "hist")],
                [("Entropy", f"{utils.entropy(img):.3f} bits"),
                 ("Adjacent-pixel correlation", f"{utils.adjacent_correlation(img):.3f}")])

    # ---------------------------------------------------------------- 1. owner
    stage("STEP 1  Content owner: hybrid coding analysis + image encryption")
    enc, good, aux = pipeline.owner_encrypt(img, a.enc_key, a.t)
    cap = embedding.capacity_bits(good, a.t)
    save("1_encrypted.png", enc)
    save("1_location_map.png", good.astype(np.uint8) * 255)
    ratio = aux["nbits"] / aux["raw_bits"]
    print(f"  well-predicted (embeddable) pixels: {good.sum()} / {img.size} "
          f"({100 * good.sum() / img.size:.1f}%)")
    print(f"  location map: {aux['raw_bits']} raw bits -> {aux['nbits']} bits "
          f"({aux['coding']}, {100 * ratio:.1f}% of raw)")
    print(f"  embedding capacity: {cap} bits = {cap // 8} bytes ({cap / img.size:.3f} bpp)")
    print(f"  encrypted: entropy={utils.entropy(enc):.3f}, correlation={utils.adjacent_correlation(enc):.3f}")
    rep.section("Hybrid coding: where can data be hidden?",
                "<b>(A)</b> Every pixel is predicted from its left and upper neighbours, P = (left+up)&gt;&gt;1. "
                "If the top bit(s) of P equal those of the real pixel, the pixel is <i>well predicted</i> (white) "
                "and can carry payload; black pixels and the first row/column are never touched. "
                "<b>(B)</b> The resulting location map is compressed with run-length + Elias-gamma coding.",
                [("Location map (white = embeddable)", good.astype(np.uint8) * 255)],
                [("Embeddable pixels", f"{int(good.sum())} / {img.size} ({100 * good.sum() / img.size:.1f}%)"),
                 ("Location map size", f"{aux['raw_bits']} raw bits &rarr; {aux['nbits']} bits ({aux['coding']})"),
                 ("Capacity", f"{cap} bits = {cap // 8} bytes ({cap / img.size:.3f} bpp)")])
    rep.section("Image encryption (stream cipher)",
                "E = I XOR K with a key-derived pseudo-random image K. The result looks like noise: "
                "flat histogram, entropy near 8 bits, correlation near 0.",
                [("Encrypted", enc), ("Histogram", utils.histogram_image(enc), "hist")],
                [("Entropy", f"{utils.entropy(enc):.3f} bits (max 8)"),
                 ("Adjacent-pixel correlation", f"{utils.adjacent_correlation(enc):.4f}"),
                 ("PSNR vs original", f"{utils.psnr(img, enc):.2f} dB")])

    # ---------------------------------------------------------------- 2. data hider
    stage("STEP 2  Data hider: embed secret message into the ENCRYPTED image")
    msg = a.message.encode("utf-8")
    marked, nbits = pipeline.hider_embed(enc, aux, a.t, msg, a.data_key)
    save("2_marked_encrypted.png", marked)
    changed = int(np.count_nonzero(marked != enc))
    print(f"  message: {len(msg)} bytes ({nbits} bits incl. 32-bit length header)")
    print(f"  pixels modified in encrypted image: {changed}")
    rep.section("Data hiding in the encrypted image",
                "The data hider never sees the original image or the encryption key. It overwrites the top "
                "bit(s) of well-predicted encrypted pixels with the message (XOR-ed with a data-hiding-key "
                "stream). The marked encrypted image is still indistinguishable from noise.",
                [("Encrypted", enc), ("Marked encrypted", marked), ("Histogram (marked)", utils.histogram_image(marked), "hist")],
                [("Message", f"<code>{a.message}</code>"), ("Payload", f"{nbits} bits of {cap + 32} available"),
                 ("Pixels changed", changed),
                 ("Entropy of marked image", f"{utils.entropy(marked):.3f} bits")])

    # ---------------------------------------------------------------- 3. sharing
    stage(f"STEP 3  Secret sharing: split marked image into n={a.n} shares (k={a.k} needed)")
    scheme, shares, header = pipeline.make_shares(marked, aux, a.t, a.k, a.n)
    paths = pipeline.save_shares(shares, header, out / "shares")
    vis = [(f"Share {i + 1}  (mod {m})", (s.astype(np.float64) / m * 255).astype(np.uint8))
           for i, (s, m) in enumerate(zip(shares, scheme.moduli))]
    for i, (_, v) in enumerate(vis):
        save(f"3_share_{i + 1}.png", v)
        print(f"  share {i + 1}: modulus {scheme.moduli[i]}, saved to {paths[i]}")
    rep.section(f"CRT secret sharing, ({a.k},{a.n}) threshold",
                f"Every pixel s is a secret. With m0 = 257 and pairwise-coprime moduli {scheme.moduli}, "
                "we compute s' = s + A&middot;m0 (A random) and share<sub>i</sub> = s' mod m<sub>i</sub> "
                "(Asmuth-Bloom). Any "
                f"{a.k} shares give s' by the Chinese Remainder Theorem, then s = s' mod m0. "
                "Each share on its own looks like uniform noise.",
                vis,
                [("Moduli", str(scheme.moduli)), ("Secret modulus m0", scheme.m0),
                 ("Condition", f"m0 &times; (product of {a.k - 1} largest) &lt; (product of {a.k} smallest) &#10003;")])

    # ---------------------------------------------------------------- 4. receiver
    stage("STEP 4  Receiver: collect shares, extract data, recover image")
    chosen = list(range(a.k))
    sub = {i: shares[i] for i in chosen}
    recovered, decrypted, marked_rec = pipeline.receiver_recover(sub, header, a.enc_key)
    message = pipeline.receiver_extract(sub, header, a.data_key)
    save("4_decrypted_before_recovery.png", decrypted)
    save("4_recovered.png", recovered)
    lossless = bool(np.array_equal(recovered, img))
    same_marked = bool(np.array_equal(marked_rec, marked))
    print(f"  shares used: {[i + 1 for i in chosen]}")
    print(f"  marked image reconstructed exactly by CRT : {same_marked}")
    print(f"  extracted message : {message.decode('utf-8')!r}  (correct: {message == msg})")
    print(f"  direct decryption PSNR : {utils.psnr(img, decrypted):.2f} dB  (top bits are corrupted)")
    print(f"  recovered vs original : PSNR = {utils.psnr(img, recovered)}  -> lossless: {lossless}")
    assert lossless and message == msg, "Round trip failed!"
    rep.section(f"Receiver with {a.k} shares: extraction + lossless recovery",
                "<b>1.</b> CRT on the shares rebuilds the marked encrypted image. "
                "<b>2.</b> The data-hiding key reads the message. "
                "<b>3.</b> The encryption key decrypts, which leaves the top bit(s) of embeddable pixels wrong "
                "(middle image). <b>4.</b> The receiver re-predicts them from already-recovered neighbours "
                "(raster order) and the original image comes back <b>bit-for-bit</b>.",
                [("Directly decrypted (marked)", decrypted), ("Recovered", recovered), ("Original", img)],
                [("Shares used", str([i + 1 for i in chosen])),
                 ("Extracted message", f"<code>{message.decode('utf-8')}</code>"),
                 ("PSNR direct decryption", f"{utils.psnr(img, decrypted):.2f} dB"),
                 ("PSNR recovered", "&infin; (identical)"),
                 ("Lossless", '<span class="ok">YES - recovered image == original</span>')])

    # ---------------------------------------------------------------- 5. any subset
    stage(f"STEP 5  Robustness: every subset of {a.k} shares must work")
    rows, all_ok = [], True
    for combo in itertools.combinations(range(a.n), a.k):
        r, _, _ = pipeline.receiver_recover({i: shares[i] for i in combo}, header, a.enc_key)
        m = pipeline.receiver_extract({i: shares[i] for i in combo}, header, a.data_key)
        ok = bool(np.array_equal(r, img)) and m == msg
        all_ok &= ok
        rows.append((f"shares {[i + 1 for i in combo]}",
                     '<span class="ok">lossless + message OK</span>' if ok else '<span class="bad">FAILED</span>'))
    print(f"  {len(rows)} subsets tested, all OK: {all_ok}")
    rep.section(f"Any {a.k} of {a.n} shares work", "All C(n,k) subsets are tested automatically.", table=rows)

    # ---------------------------------------------------------------- 6. attacks
    stage("STEP 6  Failure cases: too few shares, wrong keys")
    few = {i: shares[i] for i in range(a.k - 1)}
    try:
        pipeline.receiver_recover(few, header, a.enc_key)
        few_msg = "unexpectedly succeeded"
    except ValueError as e:
        few_msg = str(e)
    bad_rec, _, _ = pipeline.receiver_recover(few, header, a.enc_key, allow_fewer=True)
    save("6_attack_fewer_shares.png", bad_rec)
    wrong_enc, _, _ = pipeline.receiver_recover(sub, header, "WRONG-KEY")
    save("6_attack_wrong_enc_key.png", wrong_enc)
    try:
        pipeline.receiver_extract(sub, header, "WRONG-KEY")
        wrong_data = "no error (garbage returned)"
    except ValueError as e:
        wrong_data = str(e)
    print(f"  {a.k - 1} shares  : {few_msg}")
    print(f"  forced CRT with {a.k - 1} shares -> PSNR {utils.psnr(img, bad_rec):.2f} dB")
    print(f"  wrong encryption key -> PSNR {utils.psnr(img, wrong_enc):.2f} dB")
    print(f"  wrong data key -> {wrong_data}")
    rep.section("What an attacker / incomplete receiver gets",
                f"With only {a.k - 1} shares the CRT system is under-determined; even forcing the computation "
                "returns noise. A wrong encryption key gives noise; a wrong data-hiding key cannot read the message.",
                [(f"Forced recovery from {a.k - 1} shares", bad_rec), ("Wrong encryption key", wrong_enc)],
                [(f"{a.k - 1} shares", few_msg),
                 ("Wrong data-hiding key", wrong_data),
                 ("PSNR (fewer shares)", f"{utils.psnr(img, bad_rec):.2f} dB"),
                 ("PSNR (wrong key)", f"{utils.psnr(img, wrong_enc):.2f} dB")])

    # ---------------------------------------------------------------- finish
    rep.save(out / "report.html")
    json.dump({"shape": list(img.shape), "k": a.k, "n": a.n, "t": a.t,
               "embeddable_pixels": int(good.sum()), "capacity_bits": cap,
               "message_bytes": len(msg), "lossless": lossless,
               "all_subsets_ok": all_ok}, open(out / "results.json", "w"), indent=2)
    print(f"\nDONE. Open this file in your browser:  {out / 'report.html'}")


if __name__ == "__main__":
    sys.exit(main())
