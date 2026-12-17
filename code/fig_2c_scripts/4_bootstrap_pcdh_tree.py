# --- Bootstrap the PCDH tree --- 
# Barbara Walkowiak bw18 
# Oct 2026 

# --- Libraries ---

from Bio import Phylo
import pandas as pd
from pathlib import Path 
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
import scipy.cluster.hierarchy as sch
from scipy.cluster.hierarchy import linkage, dendrogram, to_tree, fcluster
from pcdh_utils import *

# --- Directories --- 

FILES_DIR=Path("/lustre/scratch125/cellgen/behjati/bw18/platinum_blood/files")
DATA_DIR=Path("/lustre/scratch125/cellgen/behjati/bw18/pcdh/out")
RES_DIR=Path("/lustre/scratch125/cellgen/behjati/bw18/pcdh/bootstrap")

# --- Constants ---

SEED = 12345
N_BOOT = 1000 # bootstrap 1,000 times

# --- Functions --- 

def bootstrap_matrix(X, rng):
    # take all observations
 
    n_obs = X.shape[1]

    indices = rng.integers(
        low=0,
        high=n_obs,
        size=n_obs,
    )

    X_boot = X.iloc[:, indices]

    return X_boot, indices

# --- Import phased matrix --- 

df_hx = pd.read_csv(DATA_DIR / "pcdh_cpg_by_sample_phased_matrix.tsv", sep = "\t") 
X = df_hx.set_index("sample")

# --- run 1k times --- 

rng = np.random.default_rng(SEED)

for i in range(N_BOOT):

    X_boot, indices = bootstrap_matrix(X, rng)

    # pairwise skip mising vaules 
    D = pairwise_nan_hamming(X_boot.values)

    # Build a tree using UPGMA clustering 
    condensed = squareform(D)
    obs_names = df_hx["sample"].tolist()

    Z = sch.linkage(condensed, method="average")  
    tree_pcdh = to_tree(Z)

    # save into newick format
    newick = get_newick(
        tree_pcdh,
        tree_pcdh.dist,
        leaf_names=obs_names
    )

    with open(RES_DIR / f"pcdh_tree_pre_colonies_bootstrap_{i}.nwk", "w") as f:
        f.write(newick)
