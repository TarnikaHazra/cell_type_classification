"""Prepare the TissueMNIST data file that every experiment reads: data/tissuemnist/tissuemnist.npz.

Usage, from the project folder:
  python data/prepare_data.py                    # download from Zenodo (125 MB), then check it
  python data/prepare_data.py --file PATH.npz    # use a copy downloaded by hand, then check it
  python data/prepare_data.py --check            # only check the file already in place

The check confirms that the file is the official MedMNIST release (MD5 checksum), that it holds
the six expected arrays with the official split sizes and labels 0-7, and prints the class counts
and the training-set pixel mean and standard deviation that common/data.py uses to normalise.
No other preprocessing is stored on disk: normalisation and augmentation happen on the fly
during training (common/data.py)."""
import argparse
import hashlib
import os
import shutil
import sys
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "common"))
from data import CLASS_NAMES, MEAN, NPZ, STD  # noqa: E402

# 28 x 28 TissueMNIST file of the MedMNIST release on Zenodo (URL and checksum as in medmnist 3.0.2)
URL = "https://zenodo.org/records/10519652/files/tissuemnist.npz?download=1"
MD5 = "ebe78ee8b05294063de985d821c1c34b"
SIZES = {"train": 165466, "val": 23640, "test": 47280}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(dest):
    tmp = dest + ".part"
    print(f"Downloading {URL}\n  to {dest} (125 MB)")

    def progress(blocks, block_size, total):
        if total > 0 and blocks % 200 == 0:
            print(f"  {min(blocks * block_size / total, 1):4.0%}", end="\r", flush=True)

    urllib.request.urlretrieve(URL, tmp, progress)
    os.replace(tmp, dest)
    print("  done.")


def check(path):
    if not os.path.exists(path):
        sys.exit(f"Missing {path}. Run this script without --check to download it.")
    digest = md5(path)
    if digest != MD5:
        sys.exit(f"MD5 {digest} does not match the official file ({MD5}); download it again.")
    print(f"{path}\n  MD5 {digest}: official MedMNIST file")

    d = np.load(path)
    for split, n in SIZES.items():
        x, y = d[f"{split}_images"], d[f"{split}_labels"].ravel()
        assert x.shape == (n, 28, 28) and x.dtype == np.uint8, f"{split}_images: {x.shape} {x.dtype}"
        assert len(y) == n and y.min() >= 0 and y.max() < len(CLASS_NAMES), f"{split}_labels"
    print("  arrays: " + ", ".join(f"{s} {n:,} images" for s, n in SIZES.items()) + " (28 x 28, uint8)")

    counts = {s: np.bincount(d[f"{s}_labels"].ravel(), minlength=len(CLASS_NAMES)) for s in SIZES}
    print(f"\n  {'class':<34}{'train':>8}{'val':>8}{'test':>8}   share")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {i} {name:<32}" + "".join(f"{counts[s][i]:>8}" for s in SIZES)
              + f"   {counts['train'][i] / SIZES['train']:5.1%}")

    # training-set pixel statistics on the 0-1 scale, from the histogram of the 256 grey values
    hist = np.bincount(d["train_images"].ravel(), minlength=256).astype(np.float64)
    v = np.arange(256) / 255.0
    mean = (hist * v).sum() / hist.sum()
    std = np.sqrt((hist * v * v).sum() / hist.sum() - mean ** 2)
    same = round(mean, 4) == MEAN and round(std, 4) == STD
    print(f"\n  training pixels: mean {mean:.4f}, std {std:.4f}; common/data.py uses {MEAN:.4f}, {STD:.4f}"
          + (" (match)" if same else "  <- MISMATCH"))
    print("\nData ready." if same else "\nCheck the normalisation constants in common/data.py.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--file", help="a tissuemnist.npz downloaded by hand; it is copied into place")
    g.add_argument("--check", action="store_true", help="only check the file already in place")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(NPZ), exist_ok=True)
    if args.file:
        if os.path.abspath(args.file) != os.path.abspath(NPZ):
            shutil.copyfile(args.file, NPZ)
            print(f"Copied {args.file}")
    elif not args.check:
        if os.path.exists(NPZ) and md5(NPZ) == MD5:
            print("The official file is already in place; skipping the download.")
        else:
            download(NPZ)
    check(NPZ)


if __name__ == "__main__":
    main()
