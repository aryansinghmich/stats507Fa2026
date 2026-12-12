import json

from common import DATA, PCA_COMPONENTS, RESULTS, ROOT, SPATIAL, save_json

import h5py
import numpy as np
import pandas as pd
from PIL import Image
from scipy import sparse
from sklearn.decomposition import PCA

EXPECTED_QC = {
    "spots": 4898,
    "features": 36601,
    "detected_features": 24387,
    "median_umi": 9720.5,
    "median_features": 3654,
    "image_size": [2000, 1335],
}
TARGET_UMI = 10_000
N_VARIABLE = 2_000


def read_counts():
    with h5py.File(DATA / "filtered_feature_bc_matrix.h5") as file:
        matrix = file["matrix"]
        counts = sparse.csc_matrix(
            (matrix["data"][:], matrix["indices"][:], matrix["indptr"][:]),
            shape=tuple(matrix["shape"][:]),
        ).T.tocsr()
        barcodes = pd.Index(matrix["barcodes"].asstr()[:], name="barcode")
        features = pd.DataFrame({
            name: matrix[f"features/{name}"].asstr()[:]
            for name in ("id", "name", "feature_type", "genome")
        })
    if (counts.shape != (len(barcodes), len(features)) or not barcodes.is_unique
            or not features["id"].is_unique or not features["name"].str.strip().ne("").all()
            or not features["feature_type"].eq("Gene Expression").all()):
        raise ValueError("Unexpected 10x shape, keys, or feature metadata")
    counts.check_format(full_check=True)
    if (counts.data < 0).any():
        raise ValueError("Expected nonnegative UMI counts")
    counts.sum_duplicates()
    counts.eliminate_zeros()
    return counts, barcodes, features


def read_spots(barcodes):
    positions = pd.read_csv(
        SPATIAL / "tissue_positions_list.csv",
        header=None,
        names=["barcode", "in_tissue", "array_row", "array_col", "fullres_y", "fullres_x"],
    ).set_index("barcode")
    if not positions.index.is_unique:
        raise ValueError("Duplicate barcodes in tissue positions")
    spots = positions.loc[barcodes].copy()
    if not spots["in_tissue"].eq(1).all():
        raise ValueError("The filtered matrix includes out-of-tissue positions")
    if spots.duplicated(["array_row", "array_col"]).any():
        raise ValueError("Duplicate Visium array positions")
    factors = json.loads((SPATIAL / "scalefactors_json.json").read_text())
    scale = float(factors["tissue_hires_scalef"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive finite hires scale factor")
    spots["image_x"] = spots["fullres_x"] * scale
    spots["image_y"] = spots["fullres_y"] * scale
    with Image.open(SPATIAL / "tissue_hires_image.png") as image:
        size = image.size
    x, y = spots["image_x"], spots["image_y"]
    if not ((0 <= x) & (x < size[0]) & (0 <= y) & (y < size[1])).all():
        raise ValueError("Nonfinite or out-of-bounds hires pixel centers")
    return spots, size, scale, float(factors["spot_diameter_fullres"]) * scale


def read_panel():
    panel = pd.read_csv(ROOT / "markers.csv", dtype=str, keep_default_na=False)
    if set(panel["panel_version"]) != {"1"} or panel["signature"].nunique() != 10:
        raise ValueError("Expected 10 signatures from panel version 1")
    if panel.duplicated(["signature", "canonical_symbol"]).any():
        raise ValueError("Duplicate canonical marker within a signature")
    # The matrix uses ADGRL4 for ELTD1.
    aliases = {}
    for row in panel.itertuples(index=False):
        names = {row.panel_symbol, row.canonical_symbol}
        if row.confirmed_aliases:
            if not row.alias_source:
                raise ValueError(f"Missing alias source for {row.canonical_symbol}")
            names.update(row.confirmed_aliases.split("|"))
        for name in names:
            if aliases.setdefault(name, row.canonical_symbol) != row.canonical_symbol:
                raise ValueError(f"Ambiguous panel symbol {name}")
    return panel, aliases


def merge_symbols(counts, raw_symbols, aliases):
    canonical = [aliases.get(symbol, symbol) for symbol in raw_symbols]
    symbols, inverse = np.unique(canonical, return_inverse=True)
    projection = sparse.csr_matrix(
        (np.ones(len(inverse), dtype=np.int64), (np.arange(len(inverse)), inverse)),
        shape=(len(inverse), len(symbols)),
    )
    return (counts @ projection).tocsr(), symbols


def log_normalize(counts, totals):
    if (totals <= 0).any():
        raise ValueError("A spot has zero UMIs in the requested normalization universe")
    logged = counts.astype(np.float64).multiply((TARGET_UMI / totals)[:, None]).tocsr()
    np.log1p(logged.data, out=logged.data)
    return logged


def expression_features(counts, symbols, barcodes, excluded):
    eligible = ~np.isin(symbols, sorted(excluded))
    eligible_counts = counts[:, eligible]
    eligible_symbols = symbols[eligible]
    logged = log_normalize(eligible_counts, np.asarray(eligible_counts.sum(axis=1)).ravel())
    mean = np.asarray(logged.mean(axis=0)).ravel()
    variance = np.maximum(np.asarray(logged.power(2).mean(axis=0)).ravel() - mean**2, 0.0)
    # break ties by gene name
    variable = np.argsort(-variance, kind="stable")[:N_VARIABLE]
    selected = eligible_symbols[variable]
    if len(selected) != N_VARIABLE or variance[variable[-1]] <= 0 or excluded.intersection(selected):
        raise ValueError("Invalid expression feature selection or marker overlap")
    pca = PCA(n_components=PCA_COMPONENTS, svd_solver="full")
    pcs = pca.fit_transform(logged[:, variable].toarray())
    pd.DataFrame(pcs, index=barcodes, columns=[f"PC{i + 1}" for i in range(PCA_COMPONENTS)]).to_csv(
        RESULTS / "expression_pcs.csv"
    )
    pd.DataFrame({"rank": np.arange(1, N_VARIABLE + 1), "symbol": selected,
                  "log_normalized_variance": variance[variable]}).to_csv(
        RESULTS / "selected_genes.csv", index=False
    )
    return float(pca.explained_variance_ratio_.sum())


def marker_scores(counts, symbols, barcodes, full_totals, features, panel, aliases):
    id_by_symbol = {symbol: i for i, symbol in enumerate(symbols)}
    present = sorted(set(panel["canonical_symbol"]) & id_by_symbol.keys())
    if not present:
        raise ValueError("No panel markers have matching symbols")
    marker_counts = counts[:, [id_by_symbol[symbol] for symbol in present]]
    logged = log_normalize(marker_counts, full_totals).toarray()
    columns = dict(zip(present, logged.T))
    resolved_features = features.assign(
        canonical_symbol=features["name"].map(lambda symbol: aliases.get(symbol, symbol))
    )
    raw_names = resolved_features.groupby("canonical_symbol")["name"].agg(
        lambda names: "|".join(sorted(set(names)))
    ).to_dict()
    z_scores = {}
    statuses = {}
    for symbol in panel["canonical_symbol"].unique():
        values = columns.get(symbol)
        if values is None:
            statuses[symbol] = "missing_symbol"
        elif np.count_nonzero(values) == 0:
            statuses[symbol] = "undetected"
        elif np.ptp(values) == 0:
            statuses[symbol] = "constant"
        else:
            statuses[symbol] = "used"
            z_scores[symbol] = (values - values.mean()) / values.std(ddof=0)

    audit = panel.assign(
        matrix_symbols=panel["canonical_symbol"].map(raw_names).fillna(""),
        status=panel["canonical_symbol"].map(statuses),
    )
    audit.to_csv(RESULTS / "marker_audit.csv", index=False)
    scores, coverage = {}, []
    for signature, group in audit.groupby("signature", sort=False):
        used = group[group["status"] == "used"]
        missing = group[group["status"].isin(["missing_symbol", "undetected"])]
        constant = group[group["status"] == "constant"]
        coverage.append({
            "signature": signature,
            "panel_size": len(group),
            "used": len(used),
            "missing_or_undetected": "|".join(missing["panel_symbol"]),
            "constant": "|".join(constant["panel_symbol"]),
        })
        scores[signature] = (np.column_stack([z_scores[s] for s in used["canonical_symbol"]]).mean(axis=1)
                             if len(used) else np.full(len(barcodes), np.nan))
    pd.DataFrame(coverage).to_csv(RESULTS / "marker_coverage.csv", index=False)
    pd.DataFrame(scores, index=barcodes).to_csv(RESULTS / "marker_scores.csv")


def main():
    RESULTS.mkdir(exist_ok=True)
    raw_counts, barcodes, features = read_counts()
    spots, image_size, scale, diameter = read_spots(barcodes)
    totals = np.asarray(raw_counts.sum(axis=1)).ravel()
    spots["umi"] = totals
    spots["detected_features"] = raw_counts.getnnz(axis=1)
    qc = {
        "spots": len(spots),
        "features": len(features),
        "detected_features": int(np.count_nonzero(raw_counts.getnnz(axis=0))),
        "median_umi": float(spots["umi"].median()),
        "median_features": float(spots["detected_features"].median()),
        "image_size": list(image_size),
    }
    discrepancies = {
        key: {"expected": expected, "observed": qc[key]}
        for key, expected in EXPECTED_QC.items() if expected != qc[key]
    }
    summary = {**qc, "qc_discrepancies": discrepancies, "tissue_hires_scalef": scale,
               "spot_diameter_hires_pixels": diameter}
    save_json(RESULTS / "summary.json", summary)
    if discrepancies:
        raise ValueError(f"Unexpected input QC: {discrepancies}")
    spots.to_csv(RESULTS / "spot_qc.csv")

    panel, aliases = read_panel()
    raw_symbols = features["name"].to_numpy()
    counts, symbols = merge_symbols(raw_counts, raw_symbols, aliases)
    excluded = set(aliases) | set(aliases.values())
    explained = expression_features(counts, symbols, barcodes, excluded)
    marker_scores(counts, symbols, barcodes, totals, features, panel, aliases)
    summary.update(
        panel_version=1,
        panel_symbols_and_confirmed_aliases=sorted(excluded),
        expression_marker_overlap_count=0,
        merged_symbol_count=len(symbols),
        feature_rows_collapsed=len(features) - len(symbols),
        excluded_matrix_gene_symbols=int(np.isin(symbols, sorted(excluded)).sum()),
        expression_pca_total_explained_variance_ratio=explained,
    )
    save_json(RESULTS / "summary.json", summary)
    print(f"QC matched: {len(spots):,} spots × {len(features):,} raw features", flush=True)


if __name__ == "__main__":
    main()
