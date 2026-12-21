# PCDH functions
# Barbara Walkowiak bw450 
# September 2026

# Required imports 
import numpy as np 
from scipy.cluster.hierarchy import fcluster, linkage
import pandas as pd
import matplotlib.pyplot as plt
import math 

# --- Helper: working with trees --- 

def get_newick(node, parent_dist, leaf_names, newick=""):
    """
    create a tree file in the nwk format
    """
    
    if node.is_leaf():
        
        return f"{leaf_names[node.id]}:{parent_dist - node.dist:.6f}{newick}"
    
    else:
        
        if len(newick) > 0:
        
            newick = f"):{parent_dist - node.dist:.6f}{newick}"
        
        else:
            newick = ");"
            
        newick = get_newick(node.get_left(), node.dist, leaf_names, newick)
        newick = get_newick(node.get_right(), node.dist, leaf_names, f",{newick}")
        newick = f"({newick}"
        
        return newick

# --- PCDH clustering --- 

def nan_hamming(x, y):
    """
    hamming ditstance for a pair of samples but skip NaN
    """

    mask = ~np.isnan(x) & ~np.isnan(y)

    n = mask.sum()

    if n == 0:
        return np.nan

    return np.mean(x[mask] != y[mask])

def pairwise_nan_hamming(X):

    """
    for the whole matrix
    """
    
    n = X.shape[0]

    D = np.zeros((n, n))

    for i in range(n):

        for j in range(i + 1, n):

            d = nan_hamming(X[i], X[j])

            D[i, j] = d
            D[j, i] = d

    return D

def compute_distance_mat(df):
    
    X = df.set_index("sample")

    # pairwise skip missing vaules 
    D = pairwise_nan_hamming(X.values)

    # make sure you only consider samples with all non-NA values
    if np.isnan(D).any():

        print("No shared observations between some samples")
        return None, None

    else:

        # linkage matrix with average 
        Z = linkage(D, method='average')
        #print(D)
        return D, Z

def assign_clusters(Z, df):
    
    clusters_df = pd.DataFrame()
    
    for k in range(10,100,10):  
        
        clusters = fcluster(Z, t=k, criterion='maxclust') # specify required nr of clusters 
        clusters = pd.DataFrame(clusters)
        clusters["k"] = k
        clusters = clusters.set_index(df["sample"])
        clusters_df = pd.concat([clusters_df, clusters])

    clusters_df = clusters_df.reset_index()
    clusters_df.columns = ["sample", "cluster", "k"]

    return clusters_df

# --- Tree quality metrics --- 

# Q1 
def calculate_q1(tree, df, n):

    # Find all samples in the cluster
    positive_taxa = set(
        df.loc[
            df["cluster"] == n,
            "sample"
        ].astype(str)
    )
    
    if len(positive_taxa) == 0:
        return 0.0
    
    if len(positive_taxa) == 1:
        return np.nan

    # find MRCA of all positive taxa 
    mrca = tree.common_ancestor(positive_taxa)

    # get all the descendants of the MRCA
    desc = [
        str(taxon.name)
        for taxon in mrca.get_terminals()
    ]

    # calculate QC metric: positive taxa in MRCA / all members of MRCA
    coverage = len(positive_taxa) / len(desc)
    
    return coverage

def calculate_q2(tree, clusters_df, n):

    # samples which are in the PCDH cluster
    positive_taxa = set(
        clusters_df.loc[
            clusters_df["cluster"] == n,
            "sample"
        ].astype(str)
    )

    # return 0 if no samples are in the cluster
    if len(positive_taxa) == 0:
        return 0.0
    
    # skip if is a singleton
    if len(positive_taxa) == 1:
        return np.nan

    best_size = 0

    # check every clade 
    for clade in tree.find_clades(order="postorder"):

        # all descendant 
        taxa = {
            str(taxon.name)
            for taxon in clade.get_terminals()
        }

        # we skip terminal nodes 
        if len(taxa) <= 1:
            continue

        # make sure the clade is 100% positive 
        if taxa.issubset(positive_taxa):

            if len(taxa) > best_size:
                best_size = len(taxa)

    if best_size == 0 and len(positive_taxa) > 0:
        best_size = 1

    return best_size / len(positive_taxa)

def calculate_tree_q1(tree, df, k):

    scores = []

    # calculate score for each cluster 
    for n in range(1,k+1):

        score=calculate_q1(tree, df[df["k"]==k], n)

        scores.append(score)

    # calculate mean and median scores
    prop_perfect = len([x for x in scores if x==1]) / len([x for x in scores if not math.isnan(x)]) # perfect clusters (excluding singletons)
    mean_score = np.nanmean(scores) # skip NaNs 
    median_score = np.nanmedian(scores) # skip NaNs
    
    return prop_perfect, mean_score, median_score

def calculate_tree_q2(tree, df, k):

    scores = []

    # calculate score for each cluster 
    for n in range(1,k+1):

        score=calculate_q2(tree, df[df["k"]==k], n)

        scores.append(score)

    # calculate mean and median scores
    mean_score = np.nanmean(scores) # skip NaNs 
    median_score = np.nanmedian(scores) # skip NaNs
    
    return mean_score, median_score

# --- Plotting --- 
def plot_tree_down(
    tree,
    trait_df,
    trait_colours,
    ax=None,
    linewidth=1.8,
    mixed_colour="lightgrey"
):
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    # Match cluster to color 
    trait_lookup = dict(
        zip(trait_df["sample"], trait_df["cluster"])
    )

    # Check that all taxa have a trait
    tree_taxa = [t.name for t in tree.get_terminals()]

    missing = set(tree_taxa) - set(trait_lookup)

    if missing:
        raise ValueError(
            f"Missing trait state for: {sorted(missing)}"
        )

    # Find the depth of each branch 
    depths = tree.depths()
    max_depth = max(depths.values())

    # y-coordinate positions 
    terminals = tree.get_terminals()

    y_positions = {
        terminal: i
        for i, terminal in enumerate(terminals)
    }

    def get_y(clade):

        if clade in y_positions:
            return y_positions[clade]

        child_y = [
            get_y(child)
            for child in clade.clades
        ]

        y_positions[clade] = sum(child_y) / len(child_y)

        return y_positions[clade]

    get_y(tree.root)
    
    # Get color for each clade
    def get_clade_colour(clade):

        # Get all descendant tips
        descendants = clade.get_terminals()

        states = {
            trait_lookup[t.name]
            for t in descendants
        }

        # All descendants have the same state
        if len(states) == 1:
            state = next(iter(states))

            return trait_colours.get(
                state,
                mixed_colour
            )

        # Multiple states below this branch
        return mixed_colour

    # --- Draw branches --- 
    for parent in tree.find_clades(order="preorder"):

        parent_x = depths[parent]
        parent_y = y_positions[parent]

        for child in parent.clades:

            child_x = depths[child]
            child_y = y_positions[child]

            branch_colour = get_clade_colour(child)

            # Horizontal component
            ax.plot(
                [parent_y, child_y],
                [parent_x, parent_x],
                color=branch_colour,
                lw=linewidth,
                solid_capstyle="round"
            )

            # Vertical component
            ax.plot(
                [child_y, child_y],
                [parent_x, child_x],
                color=branch_colour,
                lw=linewidth,
                solid_capstyle="round"
            )

    # Formattting 
    ax.invert_yaxis()

    ax.set_ylabel("")
    ax.set_xlabel("")

    ax.set_xticks([])
    ax.set_yticks([])

    ax.spines["top"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    return ax


def plot_tree_by_cluster(
    tree,
    trait_df,
    trait_colours,
    k,
    ax=None,
    linewidth=1.8,
    mixed_colour="lightgrey"
):
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    trait_df["cluster_value"] = np.where(
        trait_df["cluster"] == k,
        1, 
        0,    
    )
        
    # Match cluster to color 
    trait_lookup = dict(
        zip(trait_df["sample"], trait_df["cluster_value"])
    )

    # Check that all taxa have a trait
    tree_taxa = [t.name for t in tree.get_terminals()]

    missing = set(tree_taxa) - set(trait_lookup)

    if missing:
        raise ValueError(
            f"Missing trait state for: {sorted(missing)}"
        )

    # Find the depth of each branch 
    depths = tree.depths()
    max_depth = max(depths.values())

    # y-coordinate positions 
    terminals = tree.get_terminals()

    y_positions = {
        terminal: i
        for i, terminal in enumerate(terminals)
    }

    def get_y(clade):

        if clade in y_positions:
            return y_positions[clade]

        child_y = [
            get_y(child)
            for child in clade.clades
        ]

        y_positions[clade] = sum(child_y) / len(child_y)

        return y_positions[clade]

    get_y(tree.root)
    
    # Get color for each clade
    def get_clade_colour(clade):

        # Get all descendant tips
        descendants = clade.get_terminals()

        states = {
            trait_lookup[t.name]
            for t in descendants
        }

        # All descendants have the same state
        if len(states) == 1:
            state = next(iter(states))

            return trait_colours.get(
                state,
                mixed_colour
            )

        # Multiple states below this branch
        return mixed_colour

    # --- Draw branches --- 
    for parent in tree.find_clades(order="preorder"):

        parent_x = depths[parent]
        parent_y = y_positions[parent]

        for child in parent.clades:

            child_x = depths[child]
            child_y = y_positions[child]

            branch_colour = get_clade_colour(child)

            # Horizontal component
            ax.plot(
                [parent_y, child_y],
                [parent_x, parent_x],
                color=branch_colour,
                lw=linewidth,
                solid_capstyle="round"
            )

            # Vertical component
            ax.plot(
                [child_y, child_y],
                [parent_x, child_x],
                color=branch_colour,
                lw=linewidth,
                solid_capstyle="round"
            )

    # Formattting 
    ax.invert_yaxis()

    ax.set_ylabel("")
    ax.set_xlabel("")

    ax.set_xticks([])
    ax.set_yticks([])

    ax.spines["top"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    return ax