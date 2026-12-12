"""Get ResNet-18 features for the tissue patches."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import BadZipFile

from common import DATA, IMAGE_CACHE, RESULTS, ROOT, SPATIAL, TORCH_THREADS, save_json
from download_data import sha256

import numpy as np
import pandas as pd
import PIL
from PIL import Image
import torch
import torchvision
from torchvision.models import resnet18

CROP = 64
SIZE = 224
MEAN = (0.485, 0.456, 0.406)
SD = (0.229, 0.224, 0.225)
BATCH = 32
N_EMBEDDING = 512
PILOT_ATOL = 2e-5
PILOT_RTOL = 1e-5
DEFAULT_PILOT = ROOT / "outputs" / "image_embeddings.csv"


def preprocessing_metadata(image_path, weights_path, centers):
    return {
        "schema_version": 1,
        "model": "torchvision ResNet-18, fc replaced with Identity",
        "weights_sha256": sha256(weights_path),
        "image_sha256": sha256(image_path),
        "ordered_hires_centers_sha256": hashlib.sha256(centers.astype("<f8").tobytes()).hexdigest(),
        "crop_pixels": CROP,
        "center_rounding": "nearest integer, ties to even",
        "crop_padding": "black RGB outside the hires image",
        "resize_pixels": SIZE,
        "interpolation": "Pillow bilinear",
        "rgb_divisor": 255,
        "rgb_mean": list(MEAN),
        "rgb_sd": list(SD),
        "batch_size": BATCH,
        "torch_threads": TORCH_THREADS,
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "torchvision": torchvision.__version__,
        "pillow": PIL.__version__,
    }


def load_cache(barcodes, metadata):
    try:
        with np.load(IMAGE_CACHE, allow_pickle=False) as cache:
            if json.loads(cache["metadata"].item()) != metadata:
                return None
            if not np.array_equal(cache["barcodes"], barcodes):
                return None
            features = cache["embeddings"]
            if (features.shape == (len(barcodes), N_EMBEDDING)
                    and features.dtype == np.float32 and np.isfinite(features).all()):
                return features
    except (ValueError, KeyError, OSError, EOFError, BadZipFile):
        return None
    return None


def embed(image, boxes, weights_path):
    torch.set_num_threads(TORCH_THREADS)
    torch.set_num_interop_threads(1)
    model = resnet18()
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model.requires_grad_(False)
    model.eval()

    mean, sd = torch.tensor(MEAN), torch.tensor(SD)
    batch_features = []
    start = perf_counter()
    with torch.inference_mode():
        for i in range(0, len(boxes), BATCH):
            batch = []
            for box in boxes[i:i + BATCH]:
                crop = image.crop(tuple(box)).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
                pixels = torch.from_numpy(np.array(crop)).to(torch.float32) / 255
                batch.append(((pixels - mean) / sd).permute(2, 0, 1))
            batch_features.append(model(torch.stack(batch)).numpy())
            done = min(i + BATCH, len(boxes))
            if done % (16 * BATCH) == 0 or done == len(boxes):
                print(f"Encoded {done:,}/{len(boxes):,} spots in {perf_counter() - start:.1f} s",
                      flush=True)
    return np.vstack(batch_features), perf_counter() - start


def save_cache(barcodes, features, metadata):
    IMAGE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=IMAGE_CACHE.parent) as folder:
        temporary = Path(folder) / IMAGE_CACHE.name
        np.savez_compressed(
            temporary, barcodes=barcodes, embeddings=features, metadata=json.dumps(metadata)
        )
        temporary.replace(IMAGE_CACHE)


def compare_pilot(barcodes, features, reference):
    if reference is None and not DEFAULT_PILOT.is_file():
        return {"status": "unavailable", "barcodes_checked": 0,
                "absolute_tolerance": PILOT_ATOL, "relative_tolerance": PILOT_RTOL}

    reference = DEFAULT_PILOT if reference is None else reference
    pilot = pd.read_csv(reference, index_col="barcode")
    expected_columns = [f"feature_{i}" for i in range(N_EMBEDDING)]
    if len(pilot) != 24 or not pilot.index.is_unique or list(pilot.columns) != expected_columns:
        raise ValueError(f"Invalid 24-spot pilot table: {reference}")
    lookup = pd.Index(barcodes).get_indexer(pilot.index)
    if (lookup < 0).any():
        raise ValueError("Pilot contains barcode keys absent from the full section")
    expected = pilot.to_numpy(dtype=float)
    actual = features[lookup]
    difference = np.abs(actual - expected)
    if not np.isfinite(expected).all():
        raise ValueError("Pilot contains nonfinite embeddings")
    passed = np.allclose(actual, expected, rtol=PILOT_RTOL, atol=PILOT_ATOL)
    return {
        "status": "passed" if passed else "failed",
        "reference_sha256": sha256(reference),
        "barcodes_checked": len(pilot),
        "features_per_barcode": N_EMBEDDING,
        "max_absolute_difference": float(difference.max()),
        "mean_absolute_difference": float(difference.mean()),
        "absolute_tolerance": PILOT_ATOL,
        "relative_tolerance": PILOT_RTOL,
    }


def main(pilot_reference=None):
    spots = pd.read_csv(RESULTS / "spot_qc.csv", index_col="barcode")
    centers = spots[["image_x", "image_y"]].to_numpy()
    barcodes = spots.index.to_numpy(dtype=str)
    image_path = SPATIAL / "tissue_hires_image.png"
    weights_path = DATA / "resnet18.pth"
    metadata = preprocessing_metadata(image_path, weights_path, centers)
    rounded = np.rint(centers).astype(int)
    boxes = np.column_stack([rounded - CROP // 2, rounded + CROP // 2])
    with Image.open(image_path) as source:
        width, height = source.size
        padded = ((boxes[:, :2] < 0).any(axis=1)
                  | (boxes[:, 2:] > [width, height]).any(axis=1))
        features = load_cache(barcodes, metadata)
        inference_seconds = 0.0
        cache_used = features is not None
        if features is None:
            features, inference_seconds = embed(source.convert("RGB"), boxes, weights_path)
            if features.shape != (len(barcodes), N_EMBEDDING) or not np.isfinite(features).all():
                raise ValueError("Invalid shape or nonfinite image embeddings")
            save_cache(barcodes, features, metadata)
        else:
            print("Using saved image features", flush=True)

    pilot = compare_pilot(barcodes, features, pilot_reference)
    save_json(RESULTS / "image_features.json", {
        "preprocessing": metadata,
        "spots": len(barcodes),
        "features_per_spot": N_EMBEDDING,
        "padded_spots": int(padded.sum()),
        "cache_used": cache_used,
        "crop_and_inference_seconds": inference_seconds,
        "pilot": pilot,
    })
    print(f"Pilot check: {pilot}", flush=True)
    if pilot["status"] == "failed":
        raise ValueError("Pilot embeddings exceeded the declared numerical tolerance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-reference", type=Path)
    main(parser.parse_args().pilot_reference)
