"""
04_signature_scoring.py — RA disease signature scoring
"""

import os, sys
import numpy as np
import pandas as pd
import scanpy as sc

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DRIVE_BASE = "/content/drive/MyDrive/Ritschel_Research/ra_scrna_output"
PROCESSED  = os.path.join(DRIVE_BASE, "processed")

RA_SIGNATURES = {
    "synovial_inflammation": [
        "IL6","IL1B","TNF","CXCL8","CXCL1","CXCL2","S100A8","S100A9",
        "NLRP3","CASP1","PTGS2","IL18","IL12A","IL12B"],
    "th1_th17_ifn": [
        "IFNG","IL17A","CXCL13","STAT1","STAT3","IRF1","CXCL10",
        "IL6","TNF","IL1B","TBX21","RORC","IL21","IL23A"],
    "synovial_fibrosis": [
        "COL1A1","COL1A2","COL3A1","FN1","ACTA2","TGFB1","TGFB2",
        "MMP1","MMP3","MMP9","TIMP1","POSTN","PDGFRA","FAP"],
    "angiogenesis": [
        "VEGFA","ANGPT1","PECAM1","VWF","CDH5","CLDN5",
        "ACKR1","NOTCH1","DLL4","HIF1A"],
    "osteoclast_bone_erosion": [
        "TNFSF11","TNFRSF11A","CTSK","ACP5","MMP9","IL1B",
        "TNF","NFATC1","OSCAR"],
}

in_path  = os.path.join(PROCESSED, "03_annotated.h5ad")
out_path = os.path.join(PROCESSED, "04_scored.h5ad")

if not os.path.exists(in_path):
    print("ERROR: 03_annotated.h5ad not found. Run 03_annotate_clusters.py first.")
    sys.exit(1)

print("Loading 03_annotated.h5ad...")
adata = sc.read_h5ad(in_path)
print(f"  {adata.n_obs:,} cells x {adata.n_vars} genes")
if "norm_log" not in adata.layers:
    sc.pp.normalize_total(adata, target_sum=1e4); sc.pp.log1p(adata)

clusters = sorted(adata.obs["leiden"].unique(), key=lambda x: int(x))
cluster_scores = {sig: [] for sig in RA_SIGNATURES}
print("Scoring RA signatures:")
for sig_name, genes in RA_SIGNATURES.items():
    present = [g for g in genes if g in adata.var_names]
    missing = [g for g in genes if g not in adata.var_names]
    msg = f"  {sig_name}: {len(present)}/{len(genes)} genes"
    if missing: msg += f" (missing: {missing[:3]}{'...' if len(missing)>3 else ''})"
    print(msg)
    if not present:
        adata.obs["score_"+sig_name] = 0.0
        cluster_scores[sig_name].extend([0.0]*len(clusters)); continue
    e = adata[:, present].X
    if hasattr(e, "toarray"): e = e.toarray()
    cell_scores = np.array(e.mean(axis=1)).flatten()
    adata.obs["score_"+sig_name] = cell_scores
    for cl in clusters:
        mask = adata.obs["leiden"] == cl
        cluster_scores[sig_name].append(float(cell_scores[mask].mean()))

sig_df = pd.DataFrame(cluster_scores, index=clusters)
sig_df.index.name = "cluster"
sig_df["ra_primary_score"] = (sig_df.get("synovial_inflammation", 0) +
                               sig_df.get("th1_th17_ifn", 0))
sig_df["ra_composite_score"] = sig_df[[c for c in RA_SIGNATURES
                                        if c in sig_df.columns]].sum(axis=1)

top_clusters = sig_df.nlargest(3, "ra_primary_score")
print("\nTop 3 pro-RA clusters:")
for cl, row in top_clusters.iterrows():
    ct = adata.obs.loc[adata.obs["leiden"]==str(cl), "cell_type"].values
    ct = ct[0] if len(ct) > 0 else "unknown"
    print(f"  Cluster {cl} ({ct}): inflammation={row.get('synovial_inflammation',0):.4f}, "
          f"th1/17={row.get('th1_th17_ifn',0):.4f}")

cond_rows = []
for cond in ["RA", "OA"]:
    mask = adata.obs["condition"] == cond
    if not mask.any(): continue
    row = {"condition": cond, "n_cells": int(mask.sum())}
    for sig in RA_SIGNATURES:
        col = "score_"+sig
        row[sig] = round(float(adata.obs.loc[mask, col].mean()), 4)                    if col in adata.obs.columns else 0.0
    cond_rows.append(row)
cond_df = pd.DataFrame(cond_rows)
print("\nScores by condition:")
print(cond_df.round(4).to_string(index=False))

adata.uns["pro_ra_clusters"] = top_clusters.index.tolist()
adata.write_h5ad(out_path)
sig_df.to_csv(os.path.join(PROCESSED, "signature_scores.csv"))
cond_df.to_csv(os.path.join(PROCESSED, "signature_scores_by_condition.csv"), index=False)
print(f"\nSaved: {out_path}")
print("Script 04 complete.")
