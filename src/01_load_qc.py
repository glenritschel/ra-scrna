"""
01_load_qc.py — RA scRNA-seq (GSE173837, Zhang et al. Nature 2023)
Flat MTX layout, CellRanger v3 (features.tsv, 3 columns).
Condition: RA vs OA (osteoarthritis control).
"""

import os, gc, re
import numpy as np
import pandas as pd
import scipy.io
import anndata as ad
import scanpy as sc

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DRIVE_BASE = "/content/drive/MyDrive/Ritschel_Research/ra_scrna_output"
RAW_DIR    = os.path.join(DRIVE_BASE, "raw")
PROCESSED  = os.path.join(DRIVE_BASE, "processed")
os.makedirs(PROCESSED, exist_ok=True)

# Verify full sample list against GEO page; add/remove as needed
CONDITION_MAP = {
    # RA samples
    "GSM5259389": ("RA", "P1"),  "GSM5259390": ("RA", "P2"),
    "GSM5259391": ("RA", "P3"),  "GSM5259392": ("RA", "P4"),
    "GSM5259393": ("RA", "P5"),  "GSM5259394": ("RA", "P6"),
    "GSM5259395": ("RA", "P7"),  "GSM5259396": ("RA", "P8"),
    "GSM5259397": ("RA", "P9"),  "GSM5259398": ("RA", "P10"),
    "GSM5259399": ("RA", "P11"), "GSM5259400": ("RA", "P12"),
    "GSM5259401": ("RA", "P13"), "GSM5259402": ("RA", "P14"),
    "GSM5259403": ("RA", "P15"), "GSM5259404": ("RA", "P16"),
    "GSM5259405": ("RA", "P17"), "GSM5259406": ("RA", "P18"),
    # OA samples
    "GSM5259407": ("OA", "P19"), "GSM5259408": ("OA", "P20"),
    "GSM5259409": ("OA", "P21"), "GSM5259410": ("OA", "P22"),
    "GSM5259411": ("OA", "P23"), "GSM5259412": ("OA", "P24"),
    "GSM5259413": ("OA", "P25"), "GSM5259414": ("OA", "P26"),
    "GSM5259415": ("OA", "P27"), "GSM5259416": ("OA", "P28"),
    "GSM5259417": ("OA", "P29"), "GSM5259418": ("OA", "P30"),
}

MIN_GENES_PREFILTER = 200
MIN_GENES  = 200
MAX_GENES  = 6000
MAX_MT_PCT = 20


def discover_samples(raw_dir):
    """Scan flat directory, group files by GSM ID.
    CellRanger v3: looks for 'features' (not 'genes').
    """
    samples = {}
    for fname in os.listdir(raw_dir):
        m = re.match(r"^(GSM\d+)_\w+_(barcodes|features|matrix)\.(tsv|mtx)\.gz$", fname)
        if not m:
            continue
        gsm, ftype = m.group(1), m.group(2)
        if gsm not in samples:
            samples[gsm] = {}
        samples[gsm][ftype] = os.path.join(raw_dir, fname)
    return samples


def load_sample_v3(gsm, paths, condition, patient):
    """CellRanger v3 loader.
    features.tsv: col 0 = Ensembl ID, col 1 = symbol, col 2 = feature type.
    Filters empty droplets in-place before constructing AnnData.
    """
    mat      = scipy.io.mmread(paths["matrix"]).T.tocsr()  # cells x genes
    barcodes = pd.read_csv(paths["barcodes"], header=None, sep="\t")[0].tolist()
    features = pd.read_csv(paths["features"], header=None, sep="\t")
    keep     = np.diff(mat.indptr) >= MIN_GENES_PREFILTER
    mat      = mat[keep, :]
    barcodes = [bc for bc, k in zip(barcodes, keep) if k]
    adata = ad.AnnData(X=mat)
    adata.obs_names            = [f"{gsm}_{bc}" for bc in barcodes]
    adata.var_names            = features[1].tolist()
    adata.var["gene_ids"]      = features[0].tolist()
    adata.var["feature_types"] = features[2].tolist()
    adata.obs["condition"]     = condition
    adata.obs["patient"]       = patient
    adata.obs["sample"]        = gsm
    adata.var_names_make_unique()
    return adata


print("Discovering samples...")
all_samples = discover_samples(RAW_DIR)
print(f"  Found {len(all_samples)} GSM IDs")
unknown = [g for g in all_samples if g not in CONDITION_MAP]
if unknown:
    print(f"  WARNING — no condition map for: {unknown} (skipping)")

adatas_all = []
for cond in ["RA", "OA"]:
    print(f"\nLoading {cond} samples...")
    adatas = []
    for gsm in sorted(all_samples):
        if gsm not in CONDITION_MAP:
            continue
        c, patient = CONDITION_MAP[gsm]
        if c != cond:
            continue
        paths = all_samples[gsm]
        if not all(k in paths for k in ["barcodes", "features", "matrix"]):
            print(f"  {gsm} — SKIP (missing files)")
            continue
        try:
            a = load_sample_v3(gsm, paths, cond, patient)
            print(f"  {gsm} (patient {patient}) — {a.n_obs:,} cells")
            adatas.append(a)
        except Exception as e:
            print(f"  {gsm} — ERROR: {e}")
    if not adatas:
        print(f"  WARNING: no {cond} samples loaded")
        continue
    print(f"  Concatenating {len(adatas)} {cond} samples...")
    batch = sc.concat(adatas, join="outer", fill_value=0)
    del adatas; gc.collect()
    print(f"  {cond}: {batch.n_obs:,} cells")
    adatas_all.append(batch)

print("\nMerging conditions...")
adata = sc.concat(adatas_all, join="outer", fill_value=0)
del adatas_all; gc.collect()
print(f"Combined: {adata.n_obs:,} cells x {adata.n_vars:,} genes")

print("\nRunning QC...")
adata.var["mt"] = adata.var_names.str.startswith("MT-")
sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, inplace=True)
print(f"  Median genes/cell: {adata.obs['n_genes_by_counts'].median():.0f}")
print(f"  Median MT%:        {adata.obs['pct_counts_mt'].median():.1f}%")

n_before = adata.n_obs
adata = adata[adata.obs["n_genes_by_counts"] >= MIN_GENES].copy()
adata = adata[adata.obs["n_genes_by_counts"] <= MAX_GENES].copy()
adata = adata[adata.obs["pct_counts_mt"]     <= MAX_MT_PCT].copy()
print(f"  After QC: {adata.n_obs:,} cells ({n_before - adata.n_obs:,} removed)")

print("\nNormalising and selecting HVGs...")
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata.copy()
sc.pp.highly_variable_genes(adata, n_top_genes=3000, batch_key="sample", subset=True)
print(f"  HVGs selected: {adata.n_vars}")

out_path = os.path.join(PROCESSED, "01_loaded.h5ad")
adata.write_h5ad(out_path)
print(f"\nSaved: {out_path}")
print(adata.obs["condition"].value_counts().to_string())
print("Script 01 complete.")
