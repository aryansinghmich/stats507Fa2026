import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SPATIAL = DATA / "spatial"
RESULTS = ROOT / "results_507"
IMAGE_CACHE = RESULTS / "cache" / "image_embeddings.npz"
SEED = 507
PCA_COMPONENTS = 20
TORCH_THREADS = 4

# setting before numpy/pytorch 
THREAD_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
os.environ.update(THREAD_ENV)
os.environ.setdefault("MPLCONFIGDIR", str(RESULTS / "cache" / "matplotlib"))


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def require_barcode_order(reference, barcodes, description):
    if not reference.is_unique or not reference.equals(barcodes):
        raise ValueError(f"Barcode keys or order differ for {description}")
