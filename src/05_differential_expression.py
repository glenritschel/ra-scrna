"""
05_differential_expression.py — Wilcoxon DE: RA vs OA + cluster-vs-rest + fibroblast subset
"""

import os, sys
import pandas as pd
import scanpy as sc

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DRIVE_BASE = "/content/drive/MyDrive/Ritschel_Research/ra_scrna_output"
PROCESSED  = os.path.join(DRIVE_BASE, "processed")

N_TOP_GENES_DE = 150

in_path  = os.path.join(PROCESSED, "04_scored.h5ad")
out_path = os.path.join(PROCESSED, "05_de.h5ad")

if not os.path.exists(in_path):
    print("ERROR: 04_scored.h5ad not found. Run 04_signature_scoring.py first.")
    sys.exit(1)

print("Loading 04_scored.h5ad...")
adata = sc.read_h5ad(in_path)
print(f"  {adata.n_obs:,} cells, {adata.obs['leiden'].nunique()} clusters")
print(f"  RA: {(adata.obs['condition']=='RA').sum():,} | "
      f"OA: {(adata.obs['condition']=='OA').sum():,}")
if "norm_log" not in adata.layers:
    sc.pp.normalize_total(adata, target_sum=1e4); sc.pp.log1p(adata)

# Primary: RA vs OA
print("\nRA vs OA DE (all cells)...")
sc.tl.rank_genes_groups(adata, groupby="condition", groups=["RA"],
                        reference="OA", method="wilcoxon",
                        use_raw=False, key_added="rank_genes_ra_vs_oa", pts=True)
result = adata.uns["rank_genes_ra_vs_oa"]
ra_vs_oa = pd.DataFrame({
    "gene":     result["names"]["RA"],
    "score":    result["scores"]["RA"],
    "pval_adj": result["pvals_adj"]["RA"],
    "log2fc":   result["logfoldchanges"]["RA"],
}).sort_values("score", ascending=False)
ra_vs_oa.to_csv(os.path.join(PROCESSED, "de_RA_vs_OA.csv"), index=False)
print(f"  Top up:   {ra_vs_oa.head(5)['gene'].tolist()}")
print(f"  Top down: {ra_vs_oa.tail(5)['gene'].tolist()}")

# Cluster-vs-rest
print("\nCluster-vs-rest DE...")
sc.tl.rank_genes_groups(adata, groupby="leiden", method="wilcoxon",
                        use_raw=False, key_added="rank_genes_groups", pts=True)
result2 = adata.uns["rank_genes_groups"]
rows_de = []
for cl in result2["names"].dtype.names:
    df_cl = pd.DataFrame({
        "cluster": cl, "gene": result2["names"][cl],
        "score": result2["scores"][cl], "pval_adj": result2["pvals_adj"][cl]})
    rows_de.extend([df_cl.nlargest(N_TOP_GENES_DE, "score").assign(direction="up"),
                    df_cl.nsmallest(N_TOP_GENES_DE, "score").assign(direction="down")])
top_genes_df = pd.concat(rows_de, ignore_index=True)
top_genes_df.to_csv(os.path.join(PROCESSED, "de_top_genes.csv"), index=False)
print(f"  {len(top_genes_df):,} gene-cluster pairs")

# Synovial fibroblast subset
if "cell_type" in adata.obs.columns:
    fib_mask = adata.obs["cell_type"].str.contains("fibroblast", na=False)
    adata_fib = adata[fib_mask].copy()
    print(f"\nFibroblast subset: {adata_fib.n_obs:,} cells")
    if adata_fib.n_obs > 100 and (adata_fib.obs["condition"]=="RA").sum() > 50:
        sc.tl.rank_genes_groups(adata_fib, groupby="condition", groups=["RA"],
                                reference="OA", method="wilcoxon",
                                use_raw=False, key_added="rank_fib_ra")
        fib_r = adata_fib.uns["rank_fib_ra"]
        pd.DataFrame({"gene": fib_r["names"]["RA"], "score": fib_r["scores"]["RA"],
                      "pval_adj": fib_r["pvals_adj"]["RA"]}
                    ).sort_values("score", ascending=False
                    ).to_csv(os.path.join(PROCESSED, "de_fibroblast_RA_vs_OA.csv"), index=False)
        print("  Fibroblast DE saved.")
    else:
        print("  Insufficient fibroblast cells — skipping focused DE.")

# Pro-RA cluster DE
pro_clusters = [str(c) for c in list(adata.uns.get("pro_ra_clusters", []))]
if pro_clusters:
    adata.obs["pro_ra_group"] = adata.obs["leiden"].apply(
        lambda x: "pro_ra" if str(x) in pro_clusters else "other")
    sc.tl.rank_genes_groups(adata, groupby="pro_ra_group", groups=["pro_ra"],
                            reference="other", method="wilcoxon",
                            use_raw=False, key_added="rank_genes_prora")
    pr = adata.uns["rank_genes_prora"]
    pd.DataFrame({"gene": pr["names"]["pro_ra"], "score": pr["scores"]["pro_ra"],
                  "pval_adj": pr["pvals_adj"]["pro_ra"]}
                ).sort_values("score", ascending=False
                ).to_csv(os.path.join(PROCESSED, "de_prora_vs_rest.csv"), index=False)
    print("  Pro-RA cluster DE saved.")

adata.write_h5ad(out_path)
print(f"\nSaved: {out_path}")
print("Script 05 complete.")
