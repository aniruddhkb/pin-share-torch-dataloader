"""Cache the Places365 validation set as preprocessed fp16 tensors.

Run ./download.sh first. It puts the images and labels under ./data/places365/ .

The preprocessing is the torchvision-style inference pipeline described in the report (section 2.2.1),
applied once and written to disk, so that the dataloader later does no JPEG decoding or dtype casting:

    1. Decode JPEG to a 3-channel uint8 tensor.
    2. Resize to (3, 256, 256)         [Places365 "256" images already are, so this is a no-op here]
    3. Center-crop to (3, 224, 224)
    4. Convert to float16, scaling 0-255 to 0-1.
    5. Normalize with the standard ImageNet mean / std (what the torchvision pretrained models expect).
    6. Write the tensor to the cache (see async_load/decoded_to_file/cached_vis_dset.py for the format).

Output: 36,500 samples of shape (3, 224, 224), float16, with labels 0-364 -- about 11 GB.
ctrl.py and expt.py read this cache (see _CACHE_DIR in those files); keep the two paths in step.

Usage:
    python make_cached_vis_dset.py                     # full set
    python make_cached_vis_dset.py --limit 200 --cache-dir /some/scratch/dir   # quick smoke test
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from torchvision.datasets import VisionDataset  # type: ignore
from torchvision.io import ImageReadMode, decode_image  # type: ignore
from torchvision.transforms import v2 as T  # type: ignore  # noqa: N812
from tqdm import tqdm

from async_load.decoded_to_file.cached_vis_dset import CachedVisionDataset

REPO_DIR = Path(__file__).resolve().parent
PLACES_DIR = REPO_DIR / "data" / "places365"
IMG_DIR = PLACES_DIR / "val_256"
LABELS_FILE = PLACES_DIR / "places365_val.txt"

SPLIT = "validation"
DEFAULT_CACHE_DIR = REPO_DIR / "data" / "places365-224x224_fp16" / SPLIT

N_IMAGES = 36500
N_CLASSES = 365

DTYPE = torch.float16

# torchvision's ImageNet normalization, as used by its pretrained classification models.
MEANS = [0.485, 0.456, 0.406]
STD_DEVS = [0.229, 0.224, 0.225]

TRANSFORM = T.Compose(
    [
        T.Resize((256, 256), antialias=True),
        T.CenterCrop(224),
        T.ToDtype(dtype=DTYPE, scale=True),  # type: ignore
        T.Normalize(mean=MEANS, std=STD_DEVS),
    ],
)


class Places365ValDataset(VisionDataset):
    """The Places365 validation images (256x256 JPEGs) and their class indices."""

    def __init__(self, img_dir: Path, labels_file: Path, transform: T.Transform | None = None) -> None:
        """Read the "<image name> <class index>" lines from labels_file. Image order is the file's order."""
        super().__init__(str(img_dir))
        self._img_dir = img_dir
        self._transform = transform
        self._names: list[str] = []
        self._labels: list[int] = []
        with open(labels_file) as f:
            for line in f:
                name, label = line.split()
                self._names.append(name)
                self._labels.append(int(label))

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self._names)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """Return the (transformed image tensor, class index) of sample idx."""
        img = decode_image(str(self._img_dir / self._names[idx]), mode=ImageReadMode.RGB)  # uint8, (3, H, W)
        if self._transform is not None:
            img = self._transform(img)
        return img, self._labels[idx]


def main() -> None:
    """Build the cache, then check it against the freshly computed samples."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Where to write the cache.")
    parser.add_argument("--limit", type=int, default=None, help="Only cache the first N images (smoke test).")
    args = parser.parse_args()

    if not IMG_DIR.is_dir() or not LABELS_FILE.is_file():
        msg = f"Places365 validation data not found under {PLACES_DIR}. Run ./download.sh first."
        raise SystemExit(msg)
    if args.cache_dir.exists():
        msg = f"{args.cache_dir} already exists. Delete it first if you want to rebuild it."
        raise SystemExit(msg)

    dset = Places365ValDataset(IMG_DIR, LABELS_FILE, transform=TRANSFORM)
    if args.limit is None and len(dset) != N_IMAGES:
        msg = f"Expected {N_IMAGES} labelled images, {LABELS_FILE} has {len(dset)}."
        raise SystemExit(msg)
    if args.limit is not None:
        dset._names = dset._names[: args.limit]  # noqa: SLF001
        dset._labels = dset._labels[: args.limit]  # noqa: SLF001

    os.makedirs(args.cache_dir.parent, exist_ok=True)
    CachedVisionDataset.make_cached_dset(dset, cache_dir=str(args.cache_dir))

    cached_dset = CachedVisionDataset(cache_dir=str(args.cache_dir))
    if len(cached_dset) != len(dset):
        msg = f"Cache has {len(cached_dset)} samples, expected {len(dset)}."
        raise RuntimeError(msg)

    for i in tqdm(range(len(dset)), desc="Verifying cache"):
        cached_tens, cached_label = cached_dset[i]
        tens, label = dset[i]
        assert cached_tens.dtype == DTYPE
        assert cached_tens.shape == (3, 224, 224)
        assert torch.equal(tens, cached_tens)
        assert label == cached_label
    print(f"Cached dataset is valid: {len(cached_dset)} samples in {args.cache_dir}")


if __name__ == "__main__":
    main()
