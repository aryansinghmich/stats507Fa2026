from common import IMAGE_CACHE, PCA_COMPONENTS, RESULTS, SEED, require_barcode_order, save_json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

PRIMARY_K = 8
K_VALUES = (PRIMARY_K, 6, 10)
N_INIT = 20
N_SHUFFLES = 30
MEAN = "Mean across signatures"
CONDITIONS = ("expression", "image", "combined", "coordinates")


def scale_block(values):
    centered = values - values.mean(axis=0)
    scale = np.sqrt(centered.var(axis=0, ddof=1).sum())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Clustering block has invalid total variance")
    return centered / scale


def marker_coherence(scores, labels):
    total_ss = ((scores - scores.mean(axis=0)) ** 2).sum(axis=0)
    status = np.full(scores.shape[1], "ok", dtype=object)
    unavailable = ~np.isfinite(scores).all(axis=0)
    constant = ~unavailable & (np.ptp(scores, axis=0) == 0)
    status[constant] = "constant"
    status[unavailable] = "unavailable"

    values = np.full(scores.shape[1], np.nan)
    eligible = status == "ok"
    within_ss = np.zeros(eligible.sum())
    for label in np.unique(labels):
        group = scores[labels == label][:, eligible]
        within_ss += ((group - group.mean(axis=0)) ** 2).sum(axis=0)
    values[eligible] = 1 - within_ss / total_ss[eligible]
    return values, status


def verify_tiny_example():
    # These groups give 1 - 4 / 20 = 0.8.
    scores = np.array([[0, 1], [2, 1], [4, 1], [6, 1]], dtype=float)
    values, status = marker_coherence(scores, np.array([4, 4, 1, 1]))
    if not np.isclose(values[0], 0.8, atol=1e-14, rtol=0):
        raise ValueError("Manual coherence example failed")
    if status[1] != "constant" or not np.isnan(values[1]):
        raise ValueError("Manual constant-signature example failed")
    return {"expected": 0.8, "observed": float(values[0]), "constant_signature": status[1]}


def record_fit(k, condition, replicate, values, marker_scores, records):
    labels = KMeans(
        n_clusters=k, random_state=SEED, n_init=N_INIT, algorithm="lloyd",
        init="k-means++", max_iter=300, tol=1e-4,
    ).fit_predict(values)
    if len(np.unique(labels)) != k:
        raise ValueError(f"{condition}, k={k} did not yield {k} clusters")
    coherence, status = marker_coherence(marker_scores.to_numpy(), labels)
    usable = coherence[status == "ok"]
    if not len(usable):
        raise ValueError("All marker signatures are constant or unavailable")

    results = list(zip(marker_scores.columns, coherence, status))
    results.append((MEAN, usable.mean(), "ok"))
    records.extend(
        {"k": k, "condition": condition, "replicate": replicate, "signature": signature,
         "coherence": score, "signature_status": flag,
         "signatures_in_mean": len(usable)}
        for signature, score, flag in results
    )
    return labels


def write_summary(scores):
    observed = scores[scores["condition"] != "shuffled"].pivot(
        index=["k", "signature"], columns="condition", values="coherence"
    ).reset_index()
    observed.columns.name = None
    observed["combined_minus_expression"] = observed["combined"] - observed["expression"]
    observed["combined_minus_coordinates"] = observed["combined"] - observed["coordinates"]

    shuffled = scores[scores["condition"] == "shuffled"].merge(
        observed[["k", "signature", "combined", "expression"]], on=["k", "signature"],
        validate="many_to_one",
    )
    shuffled["shuffled_minus_expression"] = shuffled["coherence"] - shuffled["expression"]
    has_scores = shuffled["coherence"].notna() & shuffled["combined"].notna()
    shuffled["at_or_above"] = (shuffled["coherence"] >= shuffled["combined"]).astype(float).where(has_scores)
    distribution = shuffled.groupby(["k", "signature"], as_index=False).agg(
        shuffle_runs=("coherence", "count"),
        shuffle_min=("coherence", "min"),
        shuffle_median=("coherence", "median"),
        shuffle_max=("coherence", "max"),
        shuffle_minus_expression_min=("shuffled_minus_expression", "min"),
        shuffle_minus_expression_median=("shuffled_minus_expression", "median"),
        shuffle_minus_expression_max=("shuffled_minus_expression", "max"),
        shuffles_at_or_above_combined=("at_or_above", lambda x: x.sum(min_count=1)),
    )
    summary = observed.merge(distribution, on=["k", "signature"], validate="one_to_one")
    summary["combined_minus_shuffle_median"] = summary["combined"] - summary["shuffle_median"]
    summary.to_csv(RESULTS / "paired_differences.csv", index=False)

    mean = summary[summary["signature"] == MEAN].drop(columns="signature")
    mean.to_csv(RESULTS / "score_summary.csv", index=False)
    return mean


def main():
    manual_metric = verify_tiny_example()
    spots = pd.read_csv(RESULTS / "spot_qc.csv", index_col="barcode")
    expression = pd.read_csv(RESULTS / "expression_pcs.csv", index_col="barcode")
    markers = pd.read_csv(RESULTS / "marker_scores.csv", index_col="barcode")
    with np.load(IMAGE_CACHE, allow_pickle=False) as cache:
        require_barcode_order(spots.index, pd.Index(cache["barcodes"]), "image embeddings")
        embeddings = cache["embeddings"].astype(np.float64)

    require_barcode_order(spots.index, expression.index, "expression PCs")
    require_barcode_order(spots.index, markers.index, "marker scores")
    expression = expression.to_numpy()
    coordinates = scale_block(spots[["fullres_x", "fullres_y"]].to_numpy(dtype=float))
    generator = np.random.default_rng(SEED)
    permutations = [generator.permutation(len(spots)) for _ in range(N_SHUFFLES)]

    records, assignments = [], {}
    with threadpool_limits(limits=1):
        pca = PCA(n_components=PCA_COMPONENTS, svd_solver="full")
        image = pca.fit_transform(embeddings)
        expr_block = scale_block(expression)
        image_block = scale_block(image)
        blocks = {
            "expression": expression,
            "image": image,
            "combined": np.column_stack([expr_block, image_block]),
            "coordinates": coordinates,
        }
        for k in K_VALUES:
            for condition, values in blocks.items():
                assignments[f"k{k}_{condition}"] = record_fit(
                    k, condition, 0, values, markers, records
                )
            for i, permutation in enumerate(permutations, start=1):
                shuffled = np.column_stack([expr_block, image_block[permutation]])
                assignments[f"k{k}_shuffled_{i:02}"] = record_fit(
                    k, "shuffled", i, shuffled, markers, records
                )
            print(f"Scored four conditions and {N_SHUFFLES} shuffled runs at k={k}", flush=True)

    pd.DataFrame(assignments, index=spots.index).to_csv(RESULTS / "cluster_assignments.csv")
    scores = pd.DataFrame(records)
    scores.to_csv(RESULTS / "cluster_scores.csv", index=False)
    mean = write_summary(scores)
    save_json(RESULTS / "clustering_settings.json", {
        "primary_k": PRIMARY_K,
        "k_values": list(K_VALUES),
        "seed": SEED,
        "n_init": N_INIT,
        "shuffled_replicates": N_SHUFFLES,
        "permutation_rng": type(generator.bit_generator).__name__,
        "permutations_reused_across_k": True,
        "PCA": {"components_per_block": PCA_COMPONENTS, "solver": "full"},
        "image_pca_total_explained_variance_ratio": float(pca.explained_variance_ratio_.sum()),
        "kmeans": {"algorithm": "lloyd", "init": "k-means++", "max_iter": 300, "tol": 1e-4},
        "manual_metric_check": manual_metric,
    })
    print(mean[["k", *CONDITIONS, "shuffle_median"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
