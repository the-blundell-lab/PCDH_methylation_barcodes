# --- NULL DISTRIBUTION FOR PCDH --- 
# Barbara Walkowiak bw450
# September 2026

# --- Libraries --- 

import pandas as pd
from pathlib import Path 
import numpy as np
from Bio import Phylo
from pcdh_utils import *
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import to_tree

# --- Directories --- 

DATA_DIR=Path("/lustre/scratch125/cellgen/behjati/bw18/pcdh/out")
RES_DIR=Path("/lustre/scratch125/cellgen/behjati/bw18/pcdh/shuffled")
FILES_DIR=Path("/lustre/scratch125/cellgen/behjati/bw18/platinum_blood/pcdh/files")
OUT_DIR=Path("/lustre/scratch125/cellgen/behjati/bw18/pcdh/shuffled/scores")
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

# --- Function to run simulation --- 

def run_shuffling(df, i, seed_sequence):

    df_shuffle = df.copy()

    rng = np.random.default_rng(seed_sequence)

    for col in df_shuffle.columns[1:]:
        df_shuffle[col] = df_shuffle[col].sample(
            frac=1,
            random_state=rng
        ).values

    # compute distance matrix and linkage 
    D_shuffle, Z_shuffle = compute_distance_mat(df_shuffle)

    # get clusters 
    clusters_shuffle = assign_clusters(Z_shuffle, df_shuffle)

    # build PCDH tree
    tree_pcdh = to_tree(Z_shuffle)

    newick = get_newick(
        tree_pcdh,
        tree_pcdh.dist,
        leaf_names=obs_names
    )

    with open(RES_DIR / f"pcdh_tree_shuffle_{i}.nwk", "w") as f:
        f.write(newick)

    tree_pcdh = Phylo.read(RES_DIR / f"pcdh_tree_shuffle_{i}.nwk", "newick")

    rows = []

    for k in range(10, 100, 10):

        mean_q1, median_q1 = calculate_tree_q1(tree_pcdh, clusters_wgs, k)
        mean_q2, median_q2 = calculate_tree_q2(tree_pcdh, clusters_wgs, k)

        row = mean_q1, median_q1, mean_q2, median_q2, k
        rows.append(row)

    rows = pd.DataFrame(rows)
    rows.columns = ["mean_q1", "median_q1", "mean_q2", "median_q2", "k"]

    # save scores to file 
    rows.to_csv(OUT_DIR / f"scores_shuffled_{i}.tsv", sep = "\t", index = False)

# --- Run script ---- 

N_SIM = 10_000
MASTER_SEED = 12345

# Generate 10,000 independent reproducible random streams
seed_sequences = np.random.SeedSequence(MASTER_SEED).spawn(N_SIM)

results = Parallel(n_jobs=-1)(
    delayed(run_shuffling)(df_hx, i, seed_sequences[i])
    for i in range(N_SIM)
)