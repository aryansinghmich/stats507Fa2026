from common import RESULTS, SPATIAL, require_barcode_order, save_json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score

from compare_clusters import CONDITIONS, MEAN, PRIMARY_K

TITLES = {
    "expression": "Expression",
    "image": "Image",
    "combined": "Expression + image",
    "coordinates": "Coordinates",
}
METHOD_COLORS = {
    "expression": "#23649A",
    "image": "#8C5C9E",
    "combined": "#007765",
    "coordinates": "#B05529",
}
GROUP_COLORS = ["#BD401C", "#086B90"]
CLUSTER_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7",
                  "#56B4E9", "#D55E00", "#4A4894", "#636B35"]
TEXT = "#262E39"


def save_figure(fig, stem):
    fig.savefig(RESULTS / f"{stem}.pdf", dpi=300, facecolor="white")
    fig.savefig(RESULTS / f"{stem}.png", dpi=300, facecolor="white")
    plt.close(fig)


def setup_tissue_axis(ax, tissue, alpha):
    height, width = tissue.shape[:2]
    ax.imshow(tissue, alpha=alpha, extent=(0, width, height, 0))
    ax.set(xlim=(0, width), ylim=(height, 0), xticks=np.arange(0, width + 1, 500),
           yticks=np.arange(0, height + 1, 500), aspect="equal")
    ax.tick_params(length=2.5, labelsize=8, colors="#505A63")
    for spine in ax.spines.values():
        spine.set_color("#BCC4CC")


def plot_maps(spots, assignments, tissue, scores):
    fig, axes = plt.subplots(2, 2, figsize=(9.3, 6.9), sharex=True, sharey=True)
    fig.subplots_adjust(top=0.88, bottom=0.11, left=0.08, right=0.97, hspace=0.24, wspace=0.12)
    for ax, condition in zip(axes.flat, CONDITIONS):
        setup_tissue_axis(ax, tissue, alpha=0.39)
        labels = assignments[f"k{PRIMARY_K}_{condition}"].to_numpy()
        ax.scatter(spots["image_x"], spots["image_y"], c=np.asarray(CLUSTER_COLORS)[labels],
                   s=5.5, linewidths=0, alpha=0.92, rasterized=True)
        score = scores.loc[PRIMARY_K, condition]
        ax.set_title(f"{TITLES[condition]}  ·  coherence {score:.3f}",
                     loc="left", fontsize=11, fontweight="semibold", color=TEXT)
    fig.suptitle(f"Spatial distribution of clusters at k = {PRIMARY_K}", x=0.08, y=0.965,
                 ha="left", fontsize=16, fontweight="bold", color=TEXT)
    fig.supxlabel("Hires image x (pixels)", y=0.046, fontsize=9, color=TEXT)
    fig.supylabel("Hires image y (pixels)", x=0.016, fontsize=9, color=TEXT)
    fig.text(0.08, 0.013, "Cluster colors identify groups within each panel.",
             fontsize=8, color="#505A63")
    save_figure(fig, "cluster_maps_k8")


def plot_scores(scores, shuffled):
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.27, top=0.83)
    positions = np.arange(len(scores))
    for position, k in zip(positions, scores.index):
        values = shuffled.loc[shuffled["k"] == k, "coherence"].to_numpy()
        x = position + 0.32 + np.linspace(-0.065, 0.065, len(values))
        ax.scatter(x, values, color="#61717C", s=14, alpha=0.52, linewidths=0, zorder=4,
                   label="Shuffled image (30 runs)" if position == 0 else None)
        ax.vlines(position + 0.32, scores.loc[k, "shuffle_min"], scores.loc[k, "shuffle_max"],
                  color="#87939C", lw=1, zorder=3)
        ax.hlines(scores.loc[k, "shuffle_median"], position + 0.255, position + 0.385,
                  color="#38444D", lw=1.5, zorder=5)

    symbols = ("o", "s", "D", "^")
    for condition, offset, marker in zip(CONDITIONS, (-0.29, -0.14, 0.01, 0.16), symbols):
        ax.scatter(positions + offset, scores[condition], s=57, marker=marker, zorder=5,
                   facecolor=METHOD_COLORS[condition], edgecolor="white", linewidth=0.55,
                   label=TITLES[condition])
    ax.set_xticks(positions, [f"{k}  (primary)" if k == PRIMARY_K else str(k) for k in scores.index])
    ax.set_xlabel("Number of clusters (k)", labelpad=8)
    ax.set_ylabel("Mean held-out marker coherence", labelpad=8)
    ax.set_xlim(-0.52, positions[-1] + 0.52)
    ax.axvspan(0.5, 1.5, color="#EEF3F6", alpha=0.8)
    ax.grid(axis="y", color="#DDE4E8", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)
    for name in ("left", "bottom"):
        ax.spines[name].set_color("#A7B1B8")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], loc="upper center",
              bbox_to_anchor=(0.5, -0.30), frameon=False, ncol=3, fontsize=8.5,
              handletextpad=0.35, columnspacing=1.45)
    fig.text(0.13, 0.93, "Held-out marker coherence by clustering condition",
             fontsize=15, fontweight="bold", color=TEXT)
    save_figure(fig, "score_comparison")


def align_clusters(expression, combined):
    overlap = pd.crosstab(expression, combined)
    row, col = linear_sum_assignment(overlap.to_numpy(), maximize=True)
    match = dict(zip(overlap.columns[col], overlap.index[row]))
    return combined.map(match), pd.DataFrame(
        {"combined_cluster": overlap.columns[col], "matched_expression_cluster": overlap.index[row],
         "overlap_spots": overlap.to_numpy()[row, col]}
    )


def describe_location(group, spots):
    x_edges = np.linspace(spots["image_x"].min(), spots["image_x"].max(), 4)[1:-1]
    y_edges = np.linspace(spots["image_y"].min(), spots["image_y"].max(), 4)[1:-1]
    horizontal = np.array(["left", "center", "right"])[np.digitize(group["image_x"], x_edges)]
    vertical = np.array(["upper", "middle", "lower"])[np.digitize(group["image_y"], y_edges)]
    regions = pd.Series([f"{y} {x}" for x, y in zip(horizontal, vertical)]).value_counts()

    # Use the immediate neighbors on the Visium grid.
    positions = list(zip(group["array_row"], group["array_col"]))
    indices = {position: i for i, position in enumerate(positions)}
    edges = ((0, 2), (1, -1), (1, 1))
    source, target = [], []
    for i, (row, col) in enumerate(positions):
        for dr, dc in edges:
            j = indices.get((row + dr, col + dc))
            if j is not None:
                source.append(i)
                target.append(j)
    graph = sparse.csr_matrix((np.ones(len(source)), (source, target)), shape=(len(group),) * 2)
    n_components, labels = connected_components(graph, directed=False)
    largest = int(np.bincount(labels).max())
    return {
        "dominant_regions": " | ".join(f"{name} ({count})" for name, count in regions.iloc[:3].items()),
        "regions_occupied_of_9": len(regions),
        "centroid_x_px": group["image_x"].mean(),
        "centroid_y_px": group["image_y"].mean(),
        "min_x_px": group["image_x"].min(),
        "max_x_px": group["image_x"].max(),
        "min_y_px": group["image_y"].min(),
        "max_y_px": group["image_y"].max(),
        "lattice_components": n_components,
        "largest_component_n": largest,
        "largest_component_fraction": largest / len(group),
        "spatially_dispersed": largest / len(group) < 0.5,
    }


def disagreement_tables(spots, assignments, markers):
    expression = assignments[f"k{PRIMARY_K}_expression"]
    combined = assignments[f"k{PRIMARY_K}_combined"]
    matched, label_map = align_clusters(expression, combined)
    pairs = pd.DataFrame({"expression_cluster": expression, "combined_cluster": combined,
                          "matched_combined_cluster": matched})
    pairs["agree"] = expression == matched
    pairs["disagreement_group"] = 0
    largest = (
        pairs.loc[~pairs["agree"], ["expression_cluster", "matched_combined_cluster"]]
        .value_counts(sort=False).rename("n").reset_index()
        .sort_values(["n", "expression_cluster", "matched_combined_cluster"],
                     ascending=[False, True, True]).head(2)
    )

    summary, evidence = [], []
    for group_id, entry in enumerate(largest.itertuples(index=False), start=1):
        membership = (expression == entry.expression_cluster) & (matched == entry.matched_combined_cluster)
        pairs.loc[membership, "disagreement_group"] = group_id
        agree_same_cluster = pairs["agree"] & (expression == entry.expression_cluster)

        group_means = markers.loc[membership].mean().sort_values(ascending=False, kind="stable")
        agree_means = markers.loc[agree_same_cluster].mean()
        agree_n = int(agree_same_cluster.sum())
        summary.append({
            "group": group_id,
            "expression_cluster": entry.expression_cluster,
            "matched_combined_cluster": entry.matched_combined_cluster,
            "group_n": entry.n,
            "agreeing_same_expression_cluster_n": agree_n,
            "top_signatures_group_mean": " | ".join(
                f"{name} ({value:+.3f})" for name, value in group_means.dropna().iloc[:3].items()
            ),
            **describe_location(spots.loc[membership], spots),
        })
        for rank, (name, value) in enumerate(group_means.items(), start=1):
            baseline = agree_means[name]
            evidence.append({
                "group": group_id, "marker_rank_by_group_mean": rank, "signature": name,
                "group_n": entry.n, "group_mean_marker_score": value,
                "agreeing_same_expression_cluster_n": agree_n,
                "agreeing_mean_marker_score": baseline, "group_minus_agreeing": value - baseline,
            })

    label_map.to_csv(RESULTS / "agreement_label_map_k8.csv", index=False)
    pairs.to_csv(RESULTS / "agreement_assignments_k8.csv")
    group_summary = pd.DataFrame(summary)
    group_summary.to_csv(RESULTS / "disagreement_groups_k8.csv", index=False)
    pd.DataFrame(evidence).to_csv(RESULTS / "disagreement_marker_scores_k8.csv", index=False)
    metrics = {
        "k": PRIMARY_K,
        "spots": len(spots),
        "overlap_matched_spots": int(pairs["agree"].sum()),
        "overlap_matched_agreement": float(pairs["agree"].mean()),
        "adjusted_rand_index": float(adjusted_rand_score(expression, combined)),
    }
    save_json(RESULTS / "agreement_metrics_k8.json", metrics)
    return pairs, group_summary, metrics


def plot_agreement(spots, tissue, pairs, groups, metrics):
    fig, ax = plt.subplots(figsize=(8.4, 5.7))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.82, bottom=0.16)
    setup_tissue_axis(ax, tissue, alpha=0.52)
    categories = [("Matched labels", pairs["agree"], "#42566A", 3.4),
                  ("Other disagreements", ~pairs["agree"] & pairs["disagreement_group"].eq(0),
                   "#ACB9C3", 5.2)]
    for row, color in zip(groups.itertuples(index=False), GROUP_COLORS):
        categories.append((f"Group {row.group}  ·  {row.group_n} spots",
                           pairs["disagreement_group"].eq(row.group), color, 10))
    handles = []
    for name, mask, color, size in categories:
        ax.scatter(spots.loc[mask, "image_x"], spots.loc[mask, "image_y"], s=size,
                   c=color, edgecolors="none", rasterized=True)
        handles.append(Line2D([0], [0], ls="", marker="o", color=color, label=name, markersize=5.5))
    ax.set_xlabel("Hires image x (pixels)", fontsize=9)
    ax.set_ylabel("Hires image y (pixels)", fontsize=9)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.015),
               ncol=2, frameon=False, fontsize=9)
    fig.text(0.10, 0.945, f"Expression and combined cluster agreement at k = {PRIMARY_K}",
             fontsize=15, fontweight="bold", color=TEXT)
    count, n = metrics["overlap_matched_spots"], metrics["spots"]
    agreement, ari = metrics["overlap_matched_agreement"], metrics["adjusted_rand_index"]
    fig.text(0.10, 0.896, f"{count:,} of {n:,} spots match after label alignment ({agreement:.1%})"
             f"   ·   Adjusted Rand index {ari:.3f}", fontsize=9.5, color=TEXT)
    save_figure(fig, "agreement_map_k8")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    spots = pd.read_csv(RESULTS / "spot_qc.csv", index_col="barcode")
    assignments = pd.read_csv(RESULTS / "cluster_assignments.csv", index_col="barcode")
    markers = pd.read_csv(RESULTS / "marker_scores.csv", index_col="barcode")
    scores = pd.read_csv(RESULTS / "score_summary.csv").set_index("k").sort_index()
    results = pd.read_csv(RESULTS / "cluster_scores.csv")
    shuffled = results[results["condition"].eq("shuffled") & results["signature"].eq(MEAN)]
    require_barcode_order(spots.index, assignments.index, "cluster assignments")
    require_barcode_order(spots.index, markers.index, "marker scores for disagreements")
    with Image.open(SPATIAL / "tissue_hires_image.png") as source:
        tissue = np.array(source.convert("RGB"))
    plot_maps(spots, assignments, tissue, scores)
    plot_scores(scores, shuffled)
    pairs, groups, metrics = disagreement_tables(spots, assignments, markers)
    plot_agreement(spots, tissue, pairs, groups, metrics)


if __name__ == "__main__":
    main()
