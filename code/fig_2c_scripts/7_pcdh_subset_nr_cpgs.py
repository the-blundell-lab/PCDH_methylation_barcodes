# --- SUBSET PCDH LOCUS: NR OF CpGs --- 
# In this script, I subset the matrix for a chosen nr of CpGs 
# This is then used to evaluate the performance of PCDH on a CpG subset 

# Barbara Walkowiak bw450
# September 2026

# --- Libraries --- 

import pandas as pd
from pathlib import Path 
import numpy as np
import argparse 
from Bio import Phylo
from pcdh_utils import *
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import to_tree
import re 

# --- Directories --- 

DATA_DIR=Path("/lustre/scratch125/cellgen/behjati/bw18/pcdh/out")
RES_DIR=Path("/lustre/scratch125/cellgen/behjati/bw18/pcdh/screen_nrs")
FILES_DIR=Path("/lustre/scratch125/cellgen/behjati/bw18/platinum_blood/pcdh/files")
OUT_DIR=Path("/lustre/scratch125/cellgen/behjati/bw18/pcdh/screen_nrs/scores")
TREE_DIR = Path("/lustre/scratch125/cellgen/behjati/bw18/platinum_blood/trees/")

# --- Import phased CpG matrix --- 

# all phased CpGs, inferred methylation state, only good quality colonies (145)

df_hx = pd.read_csv(DATA_DIR / "pcdh_cpg_by_sample_phased_matrix.tsv", sep = "\t")
obs_names = df_hx["sample"].tolist()

clusters_wgs = pd.read_csv(DATA_DIR / "wgs_clusters.tsv", sep = "\t") # used for scoring

# --- Import IDs of good quality samples --- 

with open(FILES_DIR / 'samples_wgs_emseq_pre_ndiff.txt', 'r') as f:
    samples = f.read().splitlines()
    
print("Numbers of samples with both WGS + EMseq:", len(samples)) # 145

# --- Import tree: WGS (optimized) --- 

tree_wgs = Phylo.read(TREE_DIR / "tree_pre_branch_lengths_optimized.nwk", "newick")
phylo_order = [term.name for term in tree_wgs.get_terminals()] # order of samples as on tree
phylo_order = [x for x in phylo_order if x in samples]

print("Numbers of samples with both WGS + EMseq placed on the phylogeny:", len(phylo_order)) # 145

# --- Functions ---- 

def score_subset(df_sub, n_cpgs, i):

    D_sub, Z_sub = compute_distance_mat(df_sub)

    if D_sub is not None:

        clusters_df = assign_clusters(Z_sub, df_sub)

        # build PCDH tree
        tree = to_tree(Z_sub)

        newick = get_newick(
            tree,
            tree.dist,
            leaf_names=obs_names
        )

        # I found it easiest to save the tree (also for reproducibility) and then read it in
        with open(RES_DIR / f"pcdh_tree_sub_{n_cpgs}_{i}.nwk", "w") as f:
            f.write(newick)

        tree_pcdh = Phylo.read(RES_DIR / f"pcdh_tree_sub_{n_cpgs}_{i}.nwk", "newick")

        rows = []

        for k in range(10, 100, 10):

            mean_q1, median_q1 = calculate_tree_q1(tree_pcdh, clusters_wgs, k)
            mean_q2, median_q2 = calculate_tree_q2(tree_pcdh, clusters_wgs, k)

            row = mean_q1, median_q1, mean_q2, median_q2, k, n_cpgs
            rows.append(row)

        rows = pd.DataFrame(rows)
        rows.columns = ["mean_q1", "median_q1", "mean_q2", "median_q2", "k", "n_cpgs"]

        # save scores to file 
        rows.to_csv(OUT_DIR / f"scores_df_{n_cpgs}_{i}.tsv", sep = "\t", index = False)


def run_contiguous_windows(
    df,
    n_cpgs,
    sample_col="sample",
):

    # sort columns to make sure they are contiguous 
    cols = [
        c for c in df.columns
        if c != sample_col
    ]

    cols_sorted = sorted(
        cols,
        key=lambda x: tuple(
            map(
                int,
                re.match(
                    r"(\d+)_(\d+)",
                    x
                ).groups()
            )
        )
    )

    df = df[
        [sample_col] + cols_sorted
    ]

    n_pos = 2 * n_cpgs

    starts = range(
        0,
        len(cols_sorted) - n_pos + 1,
        n_pos
    )

    # for each start, subset the df and score against PCDH
    for i, start in enumerate(starts):

        print(i, start)

        selected_cols = cols_sorted[
            start:(start + n_pos)
        ]

        subset = pd.concat(
            [
                df[sample_col],
                df[selected_cols]
            ],
            axis=1
        )

        score_subset(subset, n_cpgs, i)

# --- Run script ---- 

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Calculate performance of subsetted matrix")
    parser.add_argument("n_cpgs", help="Number of CpGs to look at")

    args = parser.parse_args()

    # read arguments in 
    n_cpgs=int(args.n_cpgs)

    print("Number of CpGs to subset:", n_cpgs)

    run_contiguous_windows(
        df_hx,
        n_cpgs,
        sample_col="sample",
    )

