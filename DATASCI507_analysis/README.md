# DATASCI 507 Visium clustering

This project looks at whether adding tissue images to gene expression improves clustering of spots from one Visium breast cancer section. It compares expression, image, both together, and coordinates. It also compares the combined method with shuffled image features.

## Setup

With Python 3.11 installed, open a terminal in the extracted project folder and paste this block to set up the virtual environment and execute run_all.py.

```sh
(
  set -e
  unset PYTHONHOME PYTHONPATH
  python3.11 -m venv .venv507
  .venv507/bin/python -m pip install -r requirements.txt
  .venv507/bin/python run_all.py
)
```

The script downloads the data and model weights automatically and saves the tables and figures in `results_507/`.

## Analysis

Expression uses the 2,000 most variable genes after removing the marker genes. Expression and image each use 20 PCs, with equal total variance for the combined input. K-means uses seed 507. The main comparison uses k = 8, with k = 6 and k = 10 as checks. The score measures how much of the variation in the held-out marker scores the clusters explain.

- `score_summary.csv` has the main scores for each method.
- `cluster_maps_k8` and `agreement_map_k8` show where the clusters and disagreements are on the tissue.
- `disagreement_marker_scores_k8.csv` compares marker scores for the two largest disagreement groups.

## Sources

- [10x Genomics Visium breast cancer dataset and tissue image](https://www.10xgenomics.com/datasets/human-breast-cancer-visium-fresh-frozen-whole-transcriptome-1-standard)
- [ResNet-18 image model weights](https://huggingface.co/timm/resnet18.a1_in1k)
- Marker panel sources. [Source repository](https://github.com/MatchaOnMuffins/VisiumHumanBreastCancerAnalysis) · [Peng et al. (2020)](https://doi.org/10.3390/cancers12123639)
