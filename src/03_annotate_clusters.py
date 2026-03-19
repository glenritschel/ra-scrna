"""
03_annotate_clusters.py — Marker-based cell type annotation
"""

import os, sys
import numpy as np
import pandas as pd
import scanpy as sc

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DRIVE_BASE = "/content/drive/MyDrive/Ritschel_Research/ra_scrna_output"
PROCESSED  = os.path.join(DRIVE_BASE, "processed")

CELL_TYPE_MARKERS = {
    "fibroblast_lining":    ["PRG4","HBEGF","PTGES","CLIC5","LSAMP"],
    "fibroblast_sublining": ["THY1","CDH11","PDPN","FAP","FN1","COL1A1","COL1A2","COL3A1"],
    "t_cell":               ["CD3D","CD3E","CD8A","CD4","TRAC","IL7R"],
    "t_reg":                ["FOXP3","CTLA4","IL7R","CD4","IKZF2"],
    "t_follicular_helper":  ["CXCL13","PDCD1","CD4","IL7R","TOX2"],
    "b_cell":               ["CD79A","MS4A1","CD19","MZB1","JCHAIN","IGHG1","IGHA1"],
    "myeloid":              ["CD68","LYZ","S100A9","CD14","FCGR3A","IL1B","TNF"],
    "endothelial":          ["VWF","PECAM1","CDH5","CLDN5","ACKR1"],
    "nk_cell":              ["GNLY","NKG7","KLRD1","NCAM1","GZMB"],
    "mast_cell":            ["TPSAB1","TPSB2","CPA3","KIT"],
}
CONFIDENCE_THRESHOLD = 1.2

in_path  = os.path.join(PROCESSED, "02_scvi.h5ad")
out_path = os.path.join(PROCESSED, "03_annotated.h5ad")

if not os.path.exists(in_path):
    print("ERROR: 02_scvi.h5ad not found. Run 02_scvi_embed.py first.")
    sys.exit(1)

print("Loading 02_scvi.h5ad...")
adata = sc.read_h5ad(in_path)
print(f"  {adata.n_obs:,} cells, {adata.obs['leiden'].nunique()} clusters")
if "norm_log" not in adata.layers:
    sc.pp.normalize_total(adata, target_sum=1e4); sc.pp.log1p(adata)

clusters = sorted(adata.obs["leiden"].unique(), key=lambda x: int(x))
scores = {ct: [] for ct in CELL_TYPE_MARKERS}
for cl in clusters:
    mask = adata.obs["leiden"] == cl
    for ct, markers in CELL_TYPE_MARKERS.items():
        present = [m for m in markers if m in adata.var_names]
        if not present: scores[ct].append(0.0); continue
        e = adata[mask, present].X
        if hasattr(e, "toarray"): e = e.toarray()
        scores[ct].append(float(e.mean()))

score_df = pd.DataFrame(scores, index=clusters)
score_df.index.name = "cluster"

ann_rows = []
for cluster in score_df.index:
    row = score_df.loc[cluster]
    best = row.idxmax(); best_score = row.max()
    runner_up = row.sort_values(ascending=False).iloc[1] if len(row) > 1 else 0.0
    if best_score == 0.0:
        label, conf = "unknown", "low"
    elif runner_up == 0.0 or best_score >= CONFIDENCE_THRESHOLD * runner_up:
        label, conf = best, "high"
    else:
        label, conf = best + "_mixed", "low"
    ann_rows.append({"cluster": cluster, "annotation": label, "confidence": conf,
                     "best_score": round(best_score, 4),
                     "runner_up_score": round(runner_up, 4)})

ann_df = pd.DataFrame(ann_rows)
counts  = adata.obs["leiden"].value_counts().rename("n_cells")
summary = ann_df.set_index("cluster").join(counts).sort_values("n_cells", ascending=False)
print("\nCluster annotations:")
print("-" * 70)
for cl, row in summary.iterrows():
    print(f"  Cluster {cl:>3} | {row['annotation']:<30} | {row['confidence']:<4} | {int(row['n_cells']):>6} cells")

adata.obs["cell_type"] = adata.obs["leiden"].map(
    dict(zip(ann_df["cluster"].astype(str), ann_df["annotation"])))
adata.obs["annotation_confidence"] = adata.obs["leiden"].map(
    dict(zip(ann_df["cluster"].astype(str), ann_df["confidence"])))

adata.write_h5ad(out_path)
ann_df.to_csv(os.path.join(PROCESSED, "cluster_annotations.csv"), index=False)
score_df.to_csv(os.path.join(PROCESSED, "cluster_marker_scores.csv"))
print(f"\nSaved: {out_path}")
print("Script 03 complete.")
