import hashlib
from pathlib import Path
import shutil
import ssl
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from common import DATA, RESULTS, SPATIAL, save_json

import certifi

PREFIX = (
    "https://cf.10xgenomics.com/samples/spatial-exp/1.3.0/"
    "Visium_Human_Breast_Cancer/Visium_Human_Breast_Cancer_"
)
FILES = {
    "filtered_feature_bc_matrix.h5": (
        PREFIX + "filtered_feature_bc_matrix.h5",
        "88d30a1dc5bcc52037eff40941958338ac5b4f72b952fca37e644921daf75e32",
    ),
    "spatial.tar.gz": (
        PREFIX + "spatial.tar.gz",
        "d455303550dc4a14b0ed7798228368756b67054a509a5f92bab4c5021ed7fb89",
    ),
    "resnet18.pth": (
        "https://huggingface.co/timm/resnet18.a1_in1k/resolve/main/pytorch_model.bin",
        "1d92fca7bc19313523ad23dff7f89800791baa592f40366537a829bd436e5e14",
    ),
}
SPATIAL_NAMES = (
    "tissue_positions_list.csv", "scalefactors_json.json", "tissue_hires_image.png"
)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(path, url, expected):
    if path.is_file():
        found = sha256(path)
        if found == expected:
            print(f"Verified {path.name}", flush=True)
            return "reused"
        print(f"SHA-256 mismatch in {path.name}: expected {expected}, got {found}", flush=True)

    print(f"Downloading {path.name}", flush=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        context = ssl.create_default_context(cafile=certifi.where())
        request = Request(url, headers={"User-Agent": "DATASCI507/1.0 (reproducible data analysis)"})
        with urlopen(request, timeout=90, context=context) as reply, temporary.open("wb") as file:
            shutil.copyfileobj(reply, file)
        found = sha256(temporary)
        if found != expected:
            raise ValueError(f"SHA-256 mismatch in download of {path.name}: "
                             f"expected {expected}, got {found}")
        temporary.replace(path)
    print(f"Downloaded and verified {path.name}", flush=True)
    return "downloaded"


def extract_spatial():
    SPATIAL.mkdir(parents=True, exist_ok=True)
    records = {}
    with tarfile.open(DATA / "spatial.tar.gz", mode="r:gz") as archive, \
            TemporaryDirectory(dir=SPATIAL) as folder:
        members = archive.getmembers()
        for name in SPATIAL_NAMES:
            matches = [member for member in members if member.name == f"spatial/{name}"]
            if len(matches) != 1 or not matches[0].isfile():
                raise ValueError(f"Expected one regular archive member spatial/{name}")
            with archive.extractfile(matches[0]) as member:
                content = member.read()
            target = SPATIAL / name
            if target.is_file() and target.read_bytes() == content:
                action = "reused"
            else:
                temporary = Path(folder) / name
                temporary.write_bytes(content)
                temporary.replace(target)
                action = "extracted"
            records[name] = {"sha256": hashlib.sha256(content).hexdigest(), "action": action}
    return records


def main():
    DATA.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    records = {}
    for name, (url, expected) in FILES.items():
        action = fetch(DATA / name, url, expected)
        records[name] = {"url": url, "sha256": expected, "action": action}
    save_json(RESULTS / "data_manifest.json", {"inputs": records, "spatial": extract_spatial()})


if __name__ == "__main__":
    main()
