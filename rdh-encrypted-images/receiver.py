"""Stand-alone receiver: recover image / message from any k share files.

Example:
  python receiver.py outputs/shares/share_1.npz outputs/shares/share_3.npz outputs/shares/share_5.npz \
         --enc-key owner-secret-key --data-key hider-secret-key
Leave out --data-key to recover only the image; leave out --enc-key to read only the message.
"""
import argparse
from pathlib import Path
from rdh import pipeline, utils


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("shares", nargs="+")
    p.add_argument("--enc-key")
    p.add_argument("--data-key")
    p.add_argument("--out", default="outputs/receiver_recovered.png")
    a = p.parse_args()

    shares, header = pipeline.load_shares(a.shares)
    print(f"Loaded {len(shares)} share(s); scheme needs k={header['k']} of n={header['n']}.")
    if a.enc_key:
        img, _, _ = pipeline.receiver_recover(shares, header, a.enc_key)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        utils.save_image(img, a.out)
        print(f"Image recovered -> {a.out}")
    if a.data_key:
        print("Hidden message:", pipeline.receiver_extract(shares, header, a.data_key).decode("utf-8", "replace"))


if __name__ == "__main__":
    main()
