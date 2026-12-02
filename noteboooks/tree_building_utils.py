import re
import colorsys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.path import Path
from scipy.cluster.hierarchy import dendrogram, fcluster, to_tree
import io
import matplotlib.pyplot as plt
from Bio import Phylo
import pandas as pd
import numpy as np
import os
import glob 
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster
from collections import defaultdict
import random 
from ete3 import Tree  # Added this import so the Tree() call inside your purity function works
import tqdm
pd.options.mode.chained_assignment = None  # default='warn'
import matplotlib.cm as cm
import dendropy

import matplotlib.colors as mcolors

freq_cmap = mcolors.LinearSegmentedColormap.from_list("freq_cmap", [(1, 0, 0), (0, 1, 0)])


# ---------------------------------------------------------------------------
# 1. Minimal Newick parser -> nested dict tree
# ---------------------------------------------------------------------------

def correct_beta(beta):
    if beta<20:
        return 0 
    elif 40<beta<60:
        return 50
    elif beta>80:
        return 100
    else:
        return np.nan

def parse_newick(newick_str):
    """Parse a newick string into a nested-dict tree."""
    s = newick_str.strip()
    if s.endswith(";"):
        s = s[:-1]
    pos = [0]

    def parse_node():
        node = {"name": None, "length": 0.0, "children": []}
        if s[pos[0]] == "(":
            pos[0] += 1  # consume "("
            node["children"].append(parse_node())
            while s[pos[0]] == ",":
                pos[0] += 1
                node["children"].append(parse_node())
            assert s[pos[0]] == ")"
            pos[0] += 1  # consume ")"
        m = re.match(r"[^,();]*", s[pos[0]:])
        token = m.group(0)
        pos[0] += len(token)
        if ":" in token:
            name_part, len_part = token.split(":", 1)
            node["length"] = float(len_part)
        else:
            name_part = token
        node["name"] = name_part if name_part else None
        return node

    root = parse_node()
    return root


def _newick_to_dict_tree(newick_str):
    """Parse a newick string into a nested-dict tree with biopython fallback."""
    try:
        from Bio import Phylo
        from io import StringIO
    except ImportError:
        print(
            "Note: biopython isn't installed, falling back to a minimal "
            "built-in newick parser."
        )
        return parse_newick(newick_str)

    def convert(clade):
        return {
            "name": clade.name,
            "length": clade.branch_length if clade.branch_length is not None else 0.0,
            "children": [convert(c) for c in clade.clades],
        }

    tree = Phylo.read(StringIO(newick_str), "newick")
    return convert(tree.root)


# ---------------------------------------------------------------------------
# 2. Newick tree -> scipy-style linkage matrix
# ---------------------------------------------------------------------------

def newick_to_linkage(newick_str):
    """Convert a newick tree into a scipy linkage matrix."""
    root = _newick_to_dict_tree(newick_str)
    leaf_names = []

    def collect_leaves(node):
        if not node["children"]:
            leaf_names.append(node["name"])
        for c in node["children"]:
            collect_leaves(c)

    collect_leaves(root)
    name_to_id = {name: i for i, name in enumerate(leaf_names)}

    def build(node, use_branch_lengths):
        if not node["children"]:
            return name_to_id[node["name"]], 0.0, 1

        child_results = [build(c, use_branch_lengths) for c in node["children"]]
        child_results = [
            (cid, h + (c["length"] if use_branch_lengths else 1.0), cnt)
            for (cid, h, cnt), c in zip(child_results, node["children"])
        ]

        cur_id, cur_h, cur_count = child_results[0]
        for cid, h, cnt in child_results[1:]:
            new_h = max(cur_h, h)
            linkage_rows.append([cur_id, cid, new_h, cur_count + cnt])
            cur_id = next_id[0]
            next_id[0] += 1
            cur_h = new_h
            cur_count = cur_count + cnt
        return cur_id, cur_h, cur_count

    linkage_rows = []
    next_id = [len(leaf_names)]
    build(root, use_branch_lengths=True)
    linkage_matrix = np.array(linkage_rows, dtype=float)

    if linkage_matrix.shape[0] > 0 and linkage_matrix[:, 2].max() <= 1e-12:
        linkage_rows = []
        next_id = [len(leaf_names)]
        build(root, use_branch_lengths=False)
        linkage_matrix = np.array(linkage_rows, dtype=float)

    linkage_matrix[:, 2] = np.maximum.accumulate(linkage_matrix[:, 2])
    return linkage_matrix, leaf_names


# ---------------------------------------------------------------------------
# 3. Tree layouts (with robust barycenter sorting heuristic)
# ---------------------------------------------------------------------------

def _layout_from_newick(newick_str, reference_order=None):
    from Bio import Phylo
    from io import StringIO

    tree = Phylo.read(StringIO(newick_str), "newick")

    # Untangle internal clades by sorting them based on their mean leaf position in the reference tree
    if reference_order:
        ref_pos = {name: idx for idx, name in enumerate(reference_order)}

        def sort_clades(clade):
            if clade.clades:
                for c in clade.clades:
                    sort_clades(c)

                def get_mean_pos(c):
                    terminals = [t.name for t in c.get_terminals() if t.name in ref_pos]
                    if not terminals:
                        return 0
                    return sum(ref_pos[name] for name in terminals) / len(terminals)

                clade.clades.sort(key=get_mean_pos)

        sort_clades(tree.root)

    leaves = tree.get_terminals()
    order = [leaf.name for leaf in leaves]
    leaf_x = {name: i for i, name in enumerate(order)}

    def compute_depths(clade, parent_depth, use_branch_lengths):
        length = (clade.branch_length or 0.0) if use_branch_lengths else 1.0
        d = parent_depth + length
        depths[clade] = d
        for c in clade.clades:
            compute_depths(c, d, use_branch_lengths)

    depths = {}
    compute_depths(tree.root, 0.0, use_branch_lengths=True)
    max_depth = max(depths.values()) if depths else 1.0

    if max_depth <= 1e-12:
        depths = {}
        compute_depths(tree.root, 0.0, use_branch_lengths=False)
        max_depth = max(depths.values()) if depths else 1.0

    xpos = {}

    def compute_x(clade):
        if not clade.clades:
            xpos[clade] = leaf_x[clade.name]
            return xpos[clade]
        children_x = [compute_x(c) for c in clade.clades]
        xpos[clade] = sum(children_x) / len(children_x)
        return xpos[clade]

    compute_x(tree.root)
    height = {clade: max_depth - d for clade, d in depths.items()}

    # Cache the leaf names spanned by each clade, so segments can carry
    # branch_leaves for colour-coding.
    leaves_under = {}

    def get_leaves_under(clade):
        if clade in leaves_under:
            return leaves_under[clade]
        if not clade.clades:
            names = [clade.name]
        else:
            names = []
            for c in clade.clades:
                names.extend(get_leaves_under(c))
        leaves_under[clade] = names
        return names

    segments = []

    def walk(clade):
        if clade.clades:
            child_xs = [xpos[c] for c in clade.clades]
            node_h = height[clade]
            branch_leaves_all = get_leaves_under(clade)
            segments.append(([min(child_xs), max(child_xs)], [node_h, node_h], branch_leaves_all))
            for c in clade.clades:
                segments.append(([xpos[c], xpos[c]], [node_h, height[c]], get_leaves_under(c)))
                walk(c)

    walk(tree.root)
    leaf_height = {leaf.name: height[leaf] for leaf in leaves}

    return {
        "order": order,
        "segments": segments,
        "leaf_height": leaf_height,
        "max_height": max_depth if max_depth > 0 else 1.0,
    }


def _layout_from_linkage(linkage_matrix, labels, reference_order=None):
    # Untangle linkage tree by flipping left/right pairs to match reference positions
    if reference_order:
        ref_pos = {name: idx for idx, name in enumerate(reference_order)}
        n_leaves = len(labels)
        cluster_leaves = {i: [labels[i]] for i in range(n_leaves)}

        # Walk through the linkage merges sequentially
        for i in range(len(linkage_matrix)):
            c1 = int(linkage_matrix[i, 0])
            c2 = int(linkage_matrix[i, 1])

            leaves1 = cluster_leaves.get(c1, [])
            leaves2 = cluster_leaves.get(c2, [])

            m1 = sum(ref_pos.get(l, 0) for l in leaves1) / len(leaves1) if leaves1 else 0
            m2 = sum(ref_pos.get(l, 0) for l in leaves2) / len(leaves2) if leaves2 else 0

            # If the right branch has a lower mean index position than the left, swap them
            if m1 > m2:
                linkage_matrix[i, 0] = c2
                linkage_matrix[i, 1] = c1
                cluster_leaves[n_leaves + i] = leaves2 + leaves1
            else:
                cluster_leaves[n_leaves + i] = leaves1 + leaves2

    d = dendrogram(linkage_matrix, labels=labels, no_plot=True)
    order = d["ivl"]
    leaf_x = {name: i for i, name in enumerate(order)}

    # Build segments ourselves from the linkage tree structure (rather than
    # dendrogram's icoord/dcoord), so we can attach branch_leaves to each
    # segment for colour-coding, matching _layout_from_newick's format.
    root_node = to_tree(linkage_matrix, rd=False)

    xpos = {}
    branch_leaves_cache = {}

    def compute_x(node):
        if node.is_leaf():
            name = labels[node.id]
            xpos[node.id] = leaf_x[name]
            branch_leaves_cache[node.id] = [name]
            return xpos[node.id]
        lx = compute_x(node.left)
        rx = compute_x(node.right)
        xpos[node.id] = (lx + rx) / 2.0
        branch_leaves_cache[node.id] = (
            branch_leaves_cache[node.left.id] + branch_leaves_cache[node.right.id]
        )
        return xpos[node.id]

    compute_x(root_node)

    segments = []

    def walk(node):
        if not node.is_leaf():
            node_h = node.dist
            lx, rx = xpos[node.left.id], xpos[node.right.id]
            branch_leaves_all = branch_leaves_cache[node.id]
            segments.append(([lx, rx], [node_h, node_h], branch_leaves_all))
            for child in (node.left, node.right):
                child_h = child.dist if not child.is_leaf() else 0.0
                segments.append(
                    ([xpos[child.id], xpos[child.id]], [node_h, child_h],
                     branch_leaves_cache[child.id])
                )
                walk(child)

    walk(root_node)

    max_height = root_node.dist if root_node.dist > 0 else 1.0
    leaf_height = {name: 0.0 for name in order}

    return {
        "order": order,
        "segments": segments,
        "leaf_height": leaf_height,
        "max_height": max_height,
    }


def _resolve_layout(tree, labels, reference_order=None):
    if isinstance(tree, str):
        return _layout_from_newick(tree, reference_order=reference_order)

    linkage_matrix = np.asarray(tree, dtype=float).copy()  # Copy to avoid altering original matrix
    n_leaves = linkage_matrix.shape[0] + 1
    if labels is None:
        labels = [str(i) for i in range(n_leaves)]
    else:
        labels = list(labels)
    return _layout_from_linkage(linkage_matrix, labels, reference_order=reference_order)


# ---------------------------------------------------------------------------
# 3b. Leaf-length cutoff (truncate excessively long terminal branches)
# ---------------------------------------------------------------------------

def _apply_leaf_length_cutoff(layout, cutoff):
    """Cap the terminal (leaf) branch length in a layout.

    Any leaf whose edge (distance from its immediate parent node down to the
    leaf tip) is longer than `cutoff` gets pulled up so that edge is exactly
    `cutoff` long. Internal topology, internal node heights, and leaf x
    positions/order are all left untouched - only how far each leaf "hangs"
    is affected. This keeps the tanglegram's overall scale sane when one or
    two leaves have unusually long terminal branches (common in real
    branch-length trees, which are rarely perfectly ultrametric).

    Returns (new_layout, cut_info) where cut_info maps leaf name ->
    (parent_height, original_leaf_height, new_leaf_height) for every leaf
    that was actually shortened, so callers can draw a break-mark on it.
    """
    if not cutoff:
        return layout, {}

    leaf_height = dict(layout["leaf_height"])
    cut_info = {}
    new_segments = []

    for xs, ys, branch_leaves in layout["segments"]:
        # Terminal leaf edges are exactly the segments spanning a single
        # leaf (internal bars always span >=2 leaves).
        if len(branch_leaves) == 1:
            leaf_name = branch_leaves[0]
            parent_h, leaf_h = ys[0], ys[1]
            branch_len = parent_h - leaf_h
            if branch_len > cutoff:
                new_leaf_h = parent_h - cutoff
                ys = [parent_h, new_leaf_h]
                leaf_height[leaf_name] = new_leaf_h
                cut_info[leaf_name] = (parent_h, leaf_h, new_leaf_h)
        new_segments.append((xs, ys, branch_leaves))

    new_layout = dict(layout)
    new_layout["segments"] = new_segments
    new_layout["leaf_height"] = leaf_height
    return new_layout, cut_info


# ---------------------------------------------------------------------------
# 4. Random, desaturated cluster colours
# ---------------------------------------------------------------------------

def _generate_cluster_colors(cluster_ids, desaturation=0.3, seed=None):
    """Generate random, slightly desaturated colors for each cluster.

    1) Draw a random hue/saturation/value from color space.
    2) Desaturate by `desaturation` (0 = no change, 1 = fully grey).
    """
    rng = np.random.default_rng(seed)
    colors = {}
    for c_id in cluster_ids:
        h = rng.uniform(0, 1)
        s = rng.uniform(0.5, 1.0)   # draw a reasonably vivid starting saturation
        v = rng.uniform(0.65, 1.0)  # avoid very dark/muddy colours
        s_desat = s * (1 - desaturation)  # pull toward grey by the given amount
        colors[c_id] = colorsys.hsv_to_rgb(h, s_desat, v)
    return colors




    
def make_split(side_a, side_b):
    """Canonical split: a (shorter_side, longer_side) tuple of frozensets."""
    if len(side_a) != len(side_b):
        return (side_a, side_b) if len(side_a) < len(side_b) else (side_b, side_a)
    a_sorted, b_sorted = sorted(side_a), sorted(side_b)
    return (side_a, side_b) if a_sorted < b_sorted else (side_b, side_a)

def get_splits_from_tree(Z, labels):
    """Return every split: each internal node's two children's descendant sets."""
    root = to_tree(Z, rd=False)
    splits = []

    def recurse(node):
        if node.is_leaf():
            return frozenset([labels[node.id]])
        left_set = recurse(node.left)
        right_set = recurse(node.right)
        # the split at this node is just its two children's descendant sets
        splits.append(make_split(left_set, right_set))
        return left_set | right_set

    recurse(root)
    return splits

def count_splits_across_trees(trees_with_labels):
    counter = Counter()
    for Z, labels in trees_with_labels:
        if len(Z) == 0:
            continue
        for split in get_splits_from_tree(Z, labels):
            counter[split] += 1
    return counter

from scipy.cluster.hierarchy import to_tree
from collections import Counter

from collections import Counter, defaultdict
from scipy.cluster.hierarchy import to_tree
 
 
def get_groups_from_tree(Z, labels, include_leaves=True):
    """Return {group: branch_length} for every non-trivial group in the tree.
 
    The branch length of a group is the length of the branch leading to it from
    its parent: parent.dist - node.dist (scipy stores the merge height in .dist,
    and leaves have dist 0). The root is excluded. Leaves are included by default (include_leaves=True);
    pass False to get only the internal groups.
    """
    root = to_tree(Z, rd=False)
    lengths = {}
 
    def recurse(node, parent_dist=None):
        if node.is_leaf():
            this_set = frozenset([labels[node.id]])
            if include_leaves:
                lengths[this_set] = parent_dist - node.dist
            return this_set
        this_set = recurse(node.left, node.dist) | recurse(node.right, node.dist)
        if parent_dist is not None:          # skip the root
            lengths[this_set] = parent_dist - node.dist
        return this_set
 
    recurse(root)
    return lengths
 
 
def count_groups_across_trees(trees_with_labels, include_leaves=True):
    """Return (counter, mean_lengths).
 
    counter:      {group: number of trees containing it}
    mean_lengths: {group: mean branch length over the trees containing it}
    """
    counter = Counter()
    all_lengths = defaultdict(list)
    for Z, labels in trees_with_labels:
        if len(Z) == 0:
            continue
        for group, length in get_groups_from_tree(Z, labels, include_leaves).items():
            counter[group] += 1
            all_lengths[group].append(length)
    mean_lengths = {g: sum(v) / len(v) for g, v in all_lengths.items()}
    return counter, mean_lengths


def ratio_to_color(count, total, cmap=freq_cmap):
    ratio = 0 if total == 0 else count / total
    return cmap(ratio)

def make_split(side_a, side_b):
    """Canonical split: a (shorter_side, longer_side) tuple of frozensets."""
    if len(side_a) != len(side_b):
        return (side_a, side_b) if len(side_a) < len(side_b) else (side_b, side_a)
    a_sorted, b_sorted = sorted(side_a), sorted(side_b)
    return (side_a, side_b) if a_sorted < b_sorted else (side_b, side_a)

def plot_combined_tree(Z, labels, group_counts, split_counts, total_trees, ax=None):
    root, nodelist = to_tree(Z, rd=True)

    ddata = dendrogram(Z, no_plot=True)
    leaf_order = ddata['leaves']
    x_pos = {leaf_idx: i for i, leaf_idx in enumerate(leaf_order)}

    node_x, node_y = {}, {}
    node_descendants = {}

    def compute_positions(node):
        if node.is_leaf():
            node_x[node.id] = x_pos[node.id]
            node_y[node.id] = 0.0
            node_descendants[node.id] = frozenset([labels[node.id]])
            return node_descendants[node.id]
        left_set = compute_positions(node.left)
        right_set = compute_positions(node.right)
        node_x[node.id] = (node_x[node.left.id] + node_x[node.right.id]) / 2
        node_y[node.id] = node.dist
        node_descendants[node.id] = left_set | right_set
        return node_descendants[node.id]

    compute_positions(root)

    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))

    def draw(node):
        if node.is_leaf():
            return
        x_parent, y_parent = node_x[node.id], node_y[node.id]

        # branches: coloured by each child's own group frequency
        for child in (node.left, node.right):
            x_child, y_child = node_x[child.id], node_y[child.id]

            if child.is_leaf():
                color = "black"
            else:
                descendants = node_descendants[child.id]
                count = group_counts.get(descendants, 0)
                color = ratio_to_color(count, total_trees,cmap)

            ax.plot([x_child, x_child], [y_child, y_parent], color=color, linewidth=2)  # riser
            ax.plot([x_child, x_parent], [y_parent, y_parent], color=color, linewidth=2)  # its half of the bar

            draw(child)

        # dot: coloured by this node's own split frequency
        left_set = node_descendants[node.left.id]
        right_set = node_descendants[node.right.id]
        split = make_split(left_set, right_set)
        count = split_counts.get(split, 0)
        dot_color = ratio_to_color(count, total_trees)
        ax.plot(
            x_parent, y_parent,
            marker='o', markersize=8,
            color=dot_color,
            markeredgecolor='black', markeredgewidth=1,
            zorder=5,
        )

    draw(root)
    ax.set_xticks(range(len(leaf_order)))
    ax.set_xticklabels([labels[i] for i in leaf_order], rotation=90)
    ax.set_ylabel("Distance")
    return ax


def ratio_to_color(count, total, cmap=freq_cmap):
    ratio = 0 if total == 0 else count / total
    return cmap(ratio)

def make_split(side_a, side_b):
    """Canonical split: a (shorter_side, longer_side) tuple of frozensets."""
    if len(side_a) != len(side_b):
        return (side_a, side_b) if len(side_a) < len(side_b) else (side_b, side_a)
    a_sorted, b_sorted = sorted(side_a), sorted(side_b)
    return (side_a, side_b) if a_sorted < b_sorted else (side_b, side_a)

def plot_combined_tree_from_newick(newick_str, group_counts, split_counts, total_trees, ax=None):
    # 1. Parse Newick string into a Bio.Phylo Tree object
    tree = Phylo.read(StringIO(newick_str), "newick")
    
    # 2. Extract terminals (leaves) and assign x-coordinates
    terminals = tree.get_terminals()
    leaf_names = [t.name for t in terminals]
    x_pos = {t: i for i, t in enumerate(terminals)}

    # 3. Calculate y-positions (heights above leaves at y = 0)
    depths = {}
    def compute_depths(clade, current_depth=0.0):
        depths[clade] = current_depth
        for child in clade.clades:
            # Fallback to unit length 1.0 if branch length is not defined
            bl = child.branch_length if child.branch_length is not None else 1.0
            compute_depths(child, current_depth + bl)

    compute_depths(tree.root)
    max_depth = max(depths.values())
    node_y = {clade: max_depth - depth for clade, depth in depths.items()}

    # 4. Compute x-positions and leaf descendant sets recursively
    node_x = {}
    node_descendants = {}

    def compute_positions(clade):
        if clade.is_terminal():
            node_x[clade] = float(x_pos[clade])
            node_descendants[clade] = frozenset([clade.name])
            return node_descendants[clade]

        all_desc = set()
        child_xs = []
        for child in clade.clades:
            child_desc = compute_positions(child)
            all_desc.update(child_desc)
            child_xs.append(node_x[child])

        # Centering internal node X-position above its children
        node_x[clade] = sum(child_xs) / len(child_xs)
        node_descendants[clade] = frozenset(all_desc)
        return node_descendants[clade]

    compute_positions(tree.root)

    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))

    # 5. Drawing routine
    def draw(clade):
        if clade.is_terminal():
            return
        
        x_parent, y_parent = node_x[clade], node_y[clade]

        # Draw branch segments to each child
        for child in clade.clades:
            x_child, y_child = node_x[child], node_y[child]

            if child.is_terminal():
                color = "black"
            else:
                descendants = node_descendants[child]
                count = group_counts.get(descendants, 0)
                color = ratio_to_color(count, total_trees)

            # Riser (vertical branch) and half-bar (horizontal branch)
            ax.plot([x_child, x_child], [y_child, y_parent], color=color, linewidth=2)
            ax.plot([x_child, x_parent], [y_parent, y_parent], color=color, linewidth=2)

            draw(child)

        # Plot dot for binary split frequencies
        if len(clade.clades) == 2:
            left_set = node_descendants[clade.clades[0]]
            right_set = node_descendants[clade.clades[1]]
            split = make_split(left_set, right_set)
            count = split_counts.get(split, 0)
            dot_color = ratio_to_color(count, total_trees,cmap)
            ax.plot(
                x_parent, y_parent,
                marker='o', markersize=8,
                color=dot_color,
                markeredgecolor='black', markeredgewidth=1,
                zorder=5,
            )

    draw(tree.root)

    # Formatting axis labels
    ax.set_xticks(range(len(terminals)))
    ax.set_xticklabels(leaf_names, rotation=90)
    ax.set_ylabel("Distance")
    return ax


def _layout_from_newick_confidence(newick_str, reference_order=None):
    from Bio import Phylo
    from io import StringIO

    tree = Phylo.read(StringIO(newick_str), "newick")

    if reference_order:
        ref_pos = {name: idx for idx, name in enumerate(reference_order)}

        def sort_clades(clade):
            if clade.clades:
                for c in clade.clades:
                    sort_clades(c)

                def get_mean_pos(c):
                    terminals = [t.name for t in c.get_terminals() if t.name in ref_pos]
                    if not terminals:
                        return 0
                    return sum(ref_pos[name] for name in terminals) / len(terminals)

                clade.clades.sort(key=get_mean_pos)

        sort_clades(tree.root)

    leaves = tree.get_terminals()
    order = [leaf.name for leaf in leaves]
    leaf_x = {name: i for i, name in enumerate(order)}

    def compute_depths(clade, parent_depth, use_branch_lengths):
        length = (clade.branch_length or 0.0) if use_branch_lengths else 1.0
        d = parent_depth + length
        depths[clade] = d
        for c in clade.clades:
            compute_depths(c, d, use_branch_lengths)

    depths = {}
    compute_depths(tree.root, 0.0, use_branch_lengths=True)
    max_depth = max(depths.values()) if depths else 1.0
    if max_depth <= 1e-12:
        depths = {}
        compute_depths(tree.root, 0.0, use_branch_lengths=False)
        max_depth = max(depths.values()) if depths else 1.0

    xpos = {}

    def compute_x(clade):
        if not clade.clades:
            xpos[clade] = leaf_x[clade.name]
            return xpos[clade]
        children_x = [compute_x(c) for c in clade.clades]
        xpos[clade] = sum(children_x) / len(children_x)
        return xpos[clade]

    compute_x(tree.root)
    height = {clade: max_depth - d for clade, d in depths.items()}

    leaves_under = {}

    def get_leaves_under(clade):
        if clade in leaves_under:
            return leaves_under[clade]
        if not clade.clades:
            names = frozenset([clade.name])
        else:
            names = frozenset().union(*(get_leaves_under(c) for c in clade.clades))
        leaves_under[clade] = names
        return names

    segments = []   # (xs, ys, group_leafset) - riser + its own bar-half, per child
    node_dots = []  # (x, y, split)

    def walk(clade):
        if not clade.clades:
            return
        node_h = height[clade]
        x_parent = xpos[clade]

        for child in clade.clades:
            x_child = xpos[child]
            child_h = height[child]
            child_leaves = get_leaves_under(child)
            segments.append(([x_child, x_child], [node_h, child_h], child_leaves))       # riser
            segments.append(([x_child, x_parent], [node_h, node_h], child_leaves))       # its bar-half
            walk(child)

        if len(clade.clades) == 2:
            left_leaves = get_leaves_under(clade.clades[0])
            right_leaves = get_leaves_under(clade.clades[1])
            node_dots.append((x_parent, node_h, make_split(left_leaves, right_leaves)))

    walk(tree.root)
    leaf_height = {leaf.name: height[leaf] for leaf in leaves}

    return {
        "order": order,
        "segments": segments,
        "node_dots": node_dots,
        "leaf_height": leaf_height,
        "max_height": max_depth if max_depth > 0 else 1.0,
    }


def _layout_from_linkage_confidence(linkage_matrix, labels, reference_order=None):
    if reference_order:
        ref_pos = {name: idx for idx, name in enumerate(reference_order)}
        n_leaves = len(labels)
        cluster_leaves = {i: [labels[i]] for i in range(n_leaves)}
        for i in range(len(linkage_matrix)):
            c1 = int(linkage_matrix[i, 0])
            c2 = int(linkage_matrix[i, 1])
            leaves1 = cluster_leaves.get(c1, [])
            leaves2 = cluster_leaves.get(c2, [])
            m1 = sum(ref_pos.get(l, 0) for l in leaves1) / len(leaves1) if leaves1 else 0
            m2 = sum(ref_pos.get(l, 0) for l in leaves2) / len(leaves2) if leaves2 else 0
            if m1 > m2:
                linkage_matrix[i, 0] = c2
                linkage_matrix[i, 1] = c1
                cluster_leaves[n_leaves + i] = leaves2 + leaves1
            else:
                cluster_leaves[n_leaves + i] = leaves1 + leaves2

    d = dendrogram(linkage_matrix, labels=labels, no_plot=True)
    order = d["ivl"]
    leaf_x = {name: i for i, name in enumerate(order)}

    root_node = to_tree(linkage_matrix, rd=False)

    xpos = {}
    leaves_cache = {}

    def compute_x(node):
        if node.is_leaf():
            name = labels[node.id]
            xpos[node.id] = leaf_x[name]
            leaves_cache[node.id] = frozenset([name])
            return xpos[node.id]
        lx = compute_x(node.left)
        rx = compute_x(node.right)
        xpos[node.id] = (lx + rx) / 2.0
        leaves_cache[node.id] = leaves_cache[node.left.id] | leaves_cache[node.right.id]
        return xpos[node.id]

    compute_x(root_node)

    segments = []
    node_dots = []

    def walk(node):
        if node.is_leaf():
            return
        node_h = node.dist
        x_parent = xpos[node.id]

        for child in (node.left, node.right):
            x_child = xpos[child.id]
            child_h = child.dist if not child.is_leaf() else 0.0
            child_leaves = leaves_cache[child.id]
            segments.append(([x_child, x_child], [node_h, child_h], child_leaves))
            segments.append(([x_child, x_parent], [node_h, node_h], child_leaves))
            walk(child)

        left_leaves = leaves_cache[node.left.id]
        right_leaves = leaves_cache[node.right.id]
        node_dots.append((x_parent, node_h, make_split(left_leaves, right_leaves)))

    walk(root_node)

    max_height = root_node.dist if root_node.dist > 0 else 1.0
    leaf_height = {name: 0.0 for name in order}

    return {
        "order": order,
        "segments": segments,
        "node_dots": node_dots,
        "leaf_height": leaf_height,
        "max_height": max_height,
    }


def _resolve_layout_confidence(tree, labels, reference_order=None):
    if isinstance(tree, str):
        return _layout_from_newick_confidence(tree, reference_order=reference_order)
    linkage_matrix = np.asarray(tree, dtype=float).copy()
    n_leaves = linkage_matrix.shape[0] + 1
    if labels is None:
        labels = [str(i) for i in range(n_leaves)]
    else:
        labels = list(labels)
    return _layout_from_linkage_confidence(linkage_matrix, labels, reference_order=reference_order)


def _apply_leaf_length_cutoff_confidence(layout, cutoff):
    """Same idea as your original _apply_leaf_length_cutoff, adapted to this layout."""
    if not cutoff:
        return layout, {}

    leaf_height = dict(layout["leaf_height"])
    cut_info = {}
    new_segments = []

    for xs, ys, group_leaves in layout["segments"]:
        if len(group_leaves) == 1 and xs[0] == xs[1]:  # riser (not a bar-half) to a leaf
            leaf_name = next(iter(group_leaves))
            parent_h, leaf_h = ys[0], ys[1]
            branch_len = parent_h - leaf_h
            if branch_len > cutoff:
                new_leaf_h = parent_h - cutoff
                ys = [parent_h, new_leaf_h]
                leaf_height[leaf_name] = new_leaf_h
                cut_info[leaf_name] = (parent_h, leaf_h, new_leaf_h)
        new_segments.append((xs, ys, group_leaves))

    new_layout = dict(layout)
    new_layout["segments"] = new_segments
    new_layout["leaf_height"] = leaf_height
    return new_layout, cut_info


# ---------------------------------------------------------------------------
# Main plotting function: both trees coloured by confidence
# ---------------------------------------------------------------------------
def plot_tanglegram_confidence(
    tree1, tree2, group_counts, split_counts, total_trees,
    labels1=None, labels2=None,
    title1="Ground-Truth Tree", title2="PCDH Tree",
    figsize=(24, 10), gap=0.25, line_alpha=0.55, fontsize=6,
    optimize_order=True,
    bottom_tree_height_ratio=0.6,
    n_reorder_passes=4,
    top_tree_linewidth=2.0,
    bottom_tree_linewidth=1.0,
    connecting_linewidth=1.2,
    dot_size=8,
    tree2_leaf_cutoff=None,
    cutoff_marker=True,
    cutoff_marker_size=0.25,
    add_labels=True,
    add_colorbar=True,
    cmap = freq_cmap,
    top_tree_color="black",       # neutral colour for the top tree
):
    """Tanglegram where only the bottom tree's branches and node-dots are
    coloured by confidence: branches by group_counts (how often that
    descendant set occurs), dots by split_counts (how often that exact
    left/right split occurs), both scaled against total_trees. The top
    (ground-truth) tree is drawn in a single neutral colour with no node
    dots. Leaves are always black.
    """

    def branch_color(group_leaves,cmap):
        if len(group_leaves) == 1:
            return "black"
        count = group_counts.get(frozenset(group_leaves), 0)
        return ratio_to_color(count, total_trees,cmap)

    def dot_color(split,cmap):
        count = split_counts.get(split, 0)
        return ratio_to_color(count, total_trees,cmap)

    layout1 = _resolve_layout_confidence(tree1, labels1, reference_order=None)
    layout2 = _resolve_layout_confidence(tree2, labels2, reference_order=None)

    if optimize_order:
        prev_order1 = None
        for _ in range(n_reorder_passes):
            layout2 = _resolve_layout_confidence(tree2, labels2, reference_order=layout1["order"])
            layout1 = _resolve_layout_confidence(tree1, labels1, reference_order=layout2["order"])
            if layout1["order"] == prev_order1:
                break
            prev_order1 = layout1["order"]

    layout2, tree2_cut_info = _apply_leaf_length_cutoff_confidence(layout2, tree2_leaf_cutoff)

    order1, order2 = layout1["order"], layout2["order"]
    n1, n2 = len(order1), len(order2)

    sy1 = 1.0 / layout1["max_height"]
    sy2 = (1.0 / layout2["max_height"]) * bottom_tree_height_ratio

    baseline_top = 0.0
    baseline_bottom = -gap

    x1 = {name: 5 + 10 * i for i, name in enumerate(order1)}
    x2_raw = {name: 5 + 10 * i for i, name in enumerate(order2)}

    width1 = 10 * n1
    width2 = 10 * n2
    scale = width1 / width2 if width2 else 1.0
    x2 = {name: x * scale for name, x in x2_raw.items()}

    fig, ax = plt.subplots(figsize=figsize)

    # --- Top tree (neutral colour, no node dots) ---
    for xs, ys, group_leaves in layout1["segments"]:
        xs_final = [5 + 10 * x for x in xs]
        ys_final = [y * sy1 + baseline_top for y in ys]
        ax.plot(xs_final, ys_final, color=top_tree_color, linewidth=top_tree_linewidth)

    # --- Bottom tree ---
    for xs, ys, group_leaves in layout2["segments"]:
        xs_final = [(5 + 10 * x) * scale for x in xs]
        ys_final = [baseline_bottom - y * sy2 for y in ys]
        ax.plot(xs_final, ys_final, color=branch_color(group_leaves,cmap), linewidth=bottom_tree_linewidth)

    for x, y, split in layout2["node_dots"]:
        x_final = (5 + 10 * x) * scale
        y_final = baseline_bottom - y * sy2
        ax.plot(x_final, y_final, marker='o', markersize=dot_size,
                color=dot_color(split,cmap), markeredgecolor='black', markeredgewidth=1, zorder=5)

    # --- Break marks for cut tree2 leaves ---
    if cutoff_marker and tree2_cut_info:
        half = cutoff_marker_size / 2.0
        for name, (parent_h, orig_h, new_h) in tree2_cut_info.items():
            x = x2[name]
            y = baseline_bottom - new_h * sy2
            for dx in (-half * 0.5, half * 0.5):
                ax.plot(
                    [x + dx - half * 0.35, x + dx + half * 0.35],
                    [y - half, y + half],
                    color="black", linewidth=bottom_tree_linewidth,
                    solid_capstyle="round", zorder=5,
                )

    # --- Connecting lines ---
    common = [n for n in order1 if n in x2]
    for name in common:
        xt, xb = x1[name], x2[name]
        yt = layout1["leaf_height"][name] * sy1 + baseline_top
        yb = baseline_bottom - layout2["leaf_height"][name] * sy2
        ym = (yt + yb) / 2
        verts = [(xt, yt), (xt, ym), (xb, ym), (xb, yb)]
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]
        patch = mpatches.PathPatch(
            Path(verts, codes), facecolor="none", edgecolor="lightgrey",
            lw=connecting_linewidth, alpha=line_alpha,
        )
        ax.add_patch(patch)

    # --- Labels ---
    if add_labels:
        for name in order1:
            y = layout1["leaf_height"][name] * sy1 + baseline_top
            ax.text(x1[name], y - 0.04 * gap, name, ha="center", va="top", fontsize=fontsize)
        for name in order2:
            y = baseline_bottom - layout2["leaf_height"][name] * sy2
            ax.text(x2[name], y + 0.02 * gap, name, ha="center", va="bottom", fontsize=fontsize)

        ax.text(width1 / 2, 1.03, title1, ha="center", va="bottom",
                fontsize=fontsize + 3, fontweight="bold")
        ax.text(width1 / 2, -gap - bottom_tree_height_ratio - 0.03, title2, ha="center", va="top",
                fontsize=fontsize + 3, fontweight="bold")

    if add_colorbar:
        sm = cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(vmin=0, vmax=1))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, shrink=0.2,fraction=0.5)
        cbar.set_label("Frequency (proportion of trees)")

    ax.set_xlim(-5, max(width1, width2 * scale) + 5)
    ax.set_ylim(-gap - bottom_tree_height_ratio - 0.15, 1.15)
    ax.axis("off")
    fig.tight_layout()
    return fig, ax



def build_tree(clusters):
    """Turn a collection of clusters (clades) into a parent->children mapping.

    Singletons (leaves) and the full set (root) are added if missing.
    Raises ValueError if clusters partially overlap (not a valid tree).
    """
    clusters = {frozenset(c) for c in clusters}
    leaves = frozenset().union(*clusters)
    clusters.add(leaves)                                  # root
    clusters |= {frozenset([l]) for l in leaves}          # tips

    # Smallest first; secondary key makes the order deterministic
    ordered = sorted(clusters, key=lambda c: (len(c), sorted(map(str, c))))

    # Validate: any two clusters must be nested or disjoint
    for i, a in enumerate(ordered):
        for b in ordered[i + 1:]:
            if a & b and not (a <= b or b <= a):
                raise ValueError(f"Clusters overlap but are not nested: {set(a)} and {set(b)}")

    # Parent of a cluster = the smallest cluster strictly containing it
    children = {c: [] for c in ordered}
    for i, c in enumerate(ordered):
        for p in ordered[i + 1:]:
            if c < p:
                children[p].append(c)
                break
    return leaves, children


def layout(root, children):
    """Return {node: (x, y)}. Tips at x=0, root at the most negative x; y spaced evenly."""
    pos = {}
    next_y = [0]

    def visit(node):
        kids = sorted(children[node], key=lambda c: sorted(map(str, c)))
        if not kids:                               # leaf
            pos[node] = (0, next_y[0])
            next_y[0] += 1
            return 0
        heights = [visit(k) for k in kids]
        h = 1 + max(heights)
        y = sum(pos[k][1] for k in kids) / len(kids)
        pos[node] = (-h, y)
        return h

    visit(root)
    return pos
import matplotlib.pyplot as plt


def build_tree(clusters):
    """Turn clusters into a parent->children mapping (adds root and singleton tips)."""
    clusters = {frozenset(c) for c in clusters}
    leaves = frozenset().union(*clusters)
    clusters.add(leaves)
    clusters |= {frozenset([l]) for l in leaves}

    ordered = sorted(clusters, key=lambda c: (len(c), sorted(map(str, c))))
    for i, a in enumerate(ordered):
        for b in ordered[i + 1:]:
            if a & b and not (a <= b or b <= a):
                raise ValueError(f"Clusters overlap but are not nested: {set(a)} and {set(b)}")

    children = {c: [] for c in ordered}
    for i, c in enumerate(ordered):
        for p in ordered[i + 1:]:
            if c < p:
                children[p].append(c)
                break
    return leaves, children


def layout(root, children, lengths, default_length=1.0):
    """Return {node: (x, y)}. x = summed branch length from the root; y = evenly spaced tips."""
    pos = {}
    next_y = [0]

    def visit(node, depth):
        kids = sorted(children[node], key=lambda c: sorted(map(str, c)))
        if not kids:
            pos[node] = (depth, next_y[0])
            next_y[0] += 1
            return
        for k in kids:
            visit(k, depth + lengths.get(k, default_length))
        pos[node] = (depth, sum(pos[k][1] for k in kids) / len(kids))

    visit(root, 0.0)
    return pos




def draw_tree(clusters, lengths=None, ax=None, branch_color="black",
              fontsize=10, default_length=1.0, show=True):
    """Draw a rectangular phylogram.

    clusters: iterable of frozensets of tip names
    lengths:  {frozenset: branch_length} for the branch leading to that group
              (groups missing from the dict get default_length)
    """
    lengths = lengths or {}
    leaves, children = build_tree(clusters)
    pos = layout(leaves, children, lengths, default_length)

    if ax is None:
        _, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(leaves))))

    for node, kids in children.items():
        if not kids:
            continue
        x, _ = pos[node]
        ys = [pos[k][1] for k in kids]
        ax.plot([x, x], [min(ys), max(ys)], color=branch_color, lw=1.5)
        for k in kids:
            kx, ky = pos[k]
            ax.plot([x, kx], [ky, ky], color=branch_color, lw=1.5)

    max_x = max(x for x, _ in pos.values())
    for node, (x, y) in pos.items():
        if len(node) == 1:
            ax.text(x + 0.01 * max_x, y, str(next(iter(node))), va="center", fontsize=fontsize)

    ax.set_xlim(-0.02 * max_x, max_x * 1.25)
    ax.axis("off")
    if show:
        plt.tight_layout()
        plt.show()
    return ax

"""
Drop-in changes to plot_tanglegram so tree2 can be supplied as
clusters (list of frozensets) + lengths ({frozenset: branch_length}).

Everything below the three new helpers is your original plot_tanglegram with
the edits marked "# CHANGED". Your existing helpers (_resolve_layout,
_apply_leaf_length_cutoff, _generate_cluster_colors, newick_to_linkage) are
still used for tree1 and for the old tree2 (linkage / Newick) input.
"""
import warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.path import Path
from scipy.cluster.hierarchy import fcluster


# --------------------------------------------------------------------------
# New helpers for the clusters + lengths input
# --------------------------------------------------------------------------
def _build_cluster_tree(clusters, lengths=None, default_length=1.0):
    """clusters -> tree structure with each node's distance from the root.

    Tips and the root are added if missing. Groups missing from `lengths`
    get default_length. Raises ValueError if clusters partially overlap.
    """
    clusters = {frozenset(c) for c in clusters}
    tips = frozenset().union(*clusters)
    clusters.add(tips)
    clusters |= {frozenset([t]) for t in tips}

    ordered = sorted(clusters, key=lambda c: (len(c), sorted(map(str, c))))
    for i, a in enumerate(ordered):
        for b in ordered[i + 1:]:
            if a & b and not (a <= b or b <= a):
                raise ValueError(
                    f"Clusters overlap but are not nested: {set(a)} and {set(b)}. "
                    "Filter to a compatible set first (e.g. majority-rule consensus)."
                )

    children = {c: [] for c in ordered}
    parent = {}
    for i, c in enumerate(ordered):
        for p in ordered[i + 1:]:
            if c < p:                      # smallest strict superset = parent
                children[p].append(c)
                parent[c] = p
                break

    lengths = {frozenset(k): v for k, v in (lengths or {}).items()}
    depth = {tips: 0.0}
    stack = [tips]
    while stack:
        node = stack.pop()
        for k in children[node]:
            depth[k] = depth[node] + lengths.get(k, default_length)
            stack.append(k)
    return {"root": tips, "children": children, "parent": parent, "depth": depth}
import os
import re
import glob
import numpy as np
import pandas as pd

def prepare_PCDH_bootstrap_data(sample_name, regions=None, start_position=None, stop_position=None, 
                                newick_string=None, to_correct_beta=True):
    """
    Reads files, parses tree labels, filters data, and consolidates all colonies
    into a single 2D matrix (positions x colonies) prior to bootstrapping.
    
    `regions` can be a list of (start, stop) tuples: [(start1, stop1), (start2, stop2), ...]
    Single `start_position` and `stop_position` arguments are also supported.
    """

    # Normalize input: convert single start/stop positions into a list of tuples if regions is not provided
    if regions is None:
        if start_position is not None and stop_position is not None:
            regions = [(start_position, stop_position)]
        else:
            raise ValueError("Must provide either 'regions' as a list of (start, stop) tuples or both 'start_position' and 'stop_position'.")

    # 1. Extract leaf tip labels from the Newick string using regex
    tree_labels = None
    if newick_string is not None:
        leaf_pattern = r'(?<=\(|\,)\s*([^\(\),\:\;\s]+)\s*(?=\:|\,|\)|\;)'
        tree_labels = set(re.findall(leaf_pattern, newick_string))

    # 2. Gather all matching .cov files across directories
    cov_files_all = []
    cov_dir = f"/Users/samhackett/building_trees/sanger_cov_files/{sample_name}_merged"
    cov_files_all.extend(sorted(glob.glob(os.path.join(cov_dir, "*.cov"))))

    # 3. Filter files based on tree labels
    cov_files = []
    for f in cov_files_all:
        colony_id = os.path.basename(f).split("_")[1].split(".")[0][4:]
        if tree_labels is None or colony_id in tree_labels:
            cov_files.append(f)

    if len(cov_files) < 2:
        return None, []

    # 4. Load, filter, and aggregate all files into a single aligned DataFrame
    series_dict = {}
    for filepath in cov_files:
        colony_id = os.path.basename(filepath).split("_")[1].split(".")[0][4:]
        df = pd.read_csv(filepath, sep="\t")

        # Initial filtering for coverage
        df_filtered = df[df["total_cov"] >= 5]
        
        # Filter positions falling between ANY of the (start, stop) tuples
        region_mask = pd.Series(False, index=df_filtered.index)
        for start, stop in regions:
            region_mask |= df_filtered["pos_start"].between(start, stop)
        
        df_filtered = df_filtered[region_mask].copy()

        df_filtered["corrected_beta"] = [correct_beta(b) for b in df_filtered["beta"]]

    
        col_name = "corrected_beta" if to_correct_beta else "beta"
        series_dict[colony_id] = df_filtered.set_index("pos_start")[col_name]

    if not series_dict:
        return None, []

    # Combine into a single matrix (positions x colonies)
    combined_df = pd.DataFrame(series_dict)
    if combined_df.empty:
        return None, []

    # Return the underlying 2D NumPy array and list of colony IDs
    return combined_df.values, list(combined_df.columns)


def run_PCDH_bootstrap_iteration(data_matrix, colony_labels, n_sites=1000):
    """
    Performs a single bootstrap iteration using pre-processed matrix data
    and vectorized NumPy math.
    """
    if data_matrix is None or len(colony_labels) < 2:
        return [], []

    n_positions = data_matrix.shape[0]
    if n_positions == 0:
        return [], []

    # 1. Sample row indices with replacement
    sampled_indices = np.random.choice(n_positions, size=n_sites, replace=True)
    sampled_data = data_matrix[sampled_indices, :]  # Shape: (n_sites, n_samples)

    # 2. Vectorized pairwise absolute difference: shape (n_sites, n_samples, n_samples)
    diff = np.abs(sampled_data[:, :, None] - sampled_data[:, None, :])

    # 3. Pairwise mean across sampled sites, ignoring NaNs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        matrix = np.nanmean(diff, axis=0)

    if np.isnan(matrix).any():
        return [], []

    # 4. Build hierarchical tree from distance matrix
    condensed_matrix = squareform(matrix)
    Z = linkage(condensed_matrix, method='average')

    return Z, colony_labels

def _flat_clusters_from_cluster_tree(tree, n_clusters):
    """Equivalent of fcluster(..., 'maxclust'): repeatedly split the node
    closest to the root until there are n_clusters. Returns {tip: cluster_id}.

    Consensus trees are often unresolved (a node with >2 children), so a split
    can overshoot. Splits that would exceed n_clusters are skipped in favour of
    the next-closest node; if nothing fits at all, the closest node is split
    anyway (giving MORE than n_clusters) and a warning is raised.
    """
    children, depth = tree["children"], tree["depth"]
    current = [tree["root"]]
    while len(current) < n_clusters:
        splittable = sorted((n for n in current if children[n]),
                            key=lambda n: (depth[n], -len(n)))
        if not splittable:
            break
        fitting = [n for n in splittable
                   if len(current) - 1 + len(children[n]) <= n_clusters]
        node = fitting[0] if fitting else splittable[0]
        if not fitting:
            warnings.warn(
                f"tree2 is unresolved: cannot split into exactly {n_clusters} clusters "
                f"(a node has {len(children[node])} children). Using more clusters instead."
            )
        current.remove(node)
        current.extend(children[node])
        if not fitting:
            break
    leaf_to_cluster = {}
    for cid, node in enumerate(current, start=1):
        for name in node:
            leaf_to_cluster[name] = cid
    return leaf_to_cluster


def _layout_from_cluster_tree(tree, reference_order=None, leaf_cutoff=None):
    """Produce the layout dict plot_tanglegram expects (order, max_height,
    segments, leaf_height), plus a cut-info dict for break marks.

    A node's height = (largest root-distance in the tree) - (its root-distance),
    so every branch is drawn at exactly its length and the tips face the gap.
    Tips need not be level (non-ultrametric trees are fine).
    """
    root, children, parent, depth = (tree[k] for k in ("root", "children", "parent", "depth"))
    max_depth = max(depth.values())
    height = {n: max_depth - d for n, d in depth.items()}

    ref_pos = {n: i for i, n in enumerate(reference_order)} if reference_order else None

    def child_key(node):
        names = sorted(map(str, node))
        if ref_pos is None:
            return (0.0, names)
        pos = [ref_pos.get(n, len(ref_pos)) for n in node]
        return (sum(pos) / len(pos), names)

    order, x = [], {}

    def place(node):
        kids = sorted(children[node], key=child_key)
        if not kids:
            x[node] = float(len(order))
            order.append(next(iter(node)))
            return
        for k in kids:
            place(k)
        xs = [x[k] for k in kids]
        x[node] = (min(xs) + max(xs)) / 2

    place(root)

    # Optional cap on terminal branch length (same meaning as tree2_leaf_cutoff)
    h, cut = dict(height), {}
    if leaf_cutoff is not None:
        for node, kids in children.items():
            if kids:
                continue
            parent_h = height[parent[node]]
            if parent_h - height[node] > leaf_cutoff:
                new_h = parent_h - leaf_cutoff
                h[node] = new_h
                cut[next(iter(node))] = (parent_h, height[node], new_h)

    # One horizontal bar per internal node and one vertical branch per non-root
    # node. Each segment carries its node's tips, so "strict subtree" colouring
    # works per branch.
    segments = []
    for node, kids in children.items():
        if kids:
            xs = [x[k] for k in kids]
            segments.append(([min(xs), max(xs)], [h[node], h[node]], node))
        if node in parent:
            segments.append(([x[node], x[node]], [h[parent[node]], h[node]], node))

    layout = {
        "order": order,
        "max_height": max(height[root], 1e-12),
        "segments": segments,
        "leaf_height": {next(iter(n)): h[n] for n, kids in children.items() if not kids},
    }
    return layout, cut


# --------------------------------------------------------------------------
# plot_tanglegram (your original, with edits marked "# CHANGED")
# --------------------------------------------------------------------------


import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
from matplotlib.path import Path
from scipy.cluster.hierarchy import fcluster
import warnings

def plot_tanglegram(
    tree1, tree2=None, labels1=None, labels2=None,
    title1="Ground-Truth Tree", title2="PCDH Tree",
    figsize=(12, 9), gap=0.25, line_alpha=0.55, fontsize=6,
    optimize_order=True, n_clusters=3,
    bottom_tree_height_ratio=0.6,
    color_bottom_tree=False,
    cluster_color_desaturation=0.0,
    cluster_color_seed=None,
    n_reorder_passes=4,
    top_tree_linewidth=2.0,
    top_tree_colored_linewidth=None,
    bottom_tree_linewidth=1.0,
    bottom_tree_colored_linewidth=None,
    connecting_linewidth=1.2,
    tree2_leaf_cutoff=None,
    cutoff_marker=True,
    cutoff_marker_size=0.25,
    add_labels=True,
    clusters2=None,
    lengths2=None,
    tree2_default_length=1.0,
    # --- Axis parameters ---
    show_axis=True,                     # Toggle mutation/distance axes on/off
    axis_label1="Mutations",            # Label for top tree axis
    axis_label2="Mutations",            # Label for bottom tree axis
    axis_position="left",              # "left" or "right" side of the plot
    n_axis_ticks=5,                     # Number of ticks per axis
    axis_fontsize=None,                 # Font size for axis labels (defaults to fontsize + 1)
    axis_linewidth=1.2,                 # Line width of axis line & tick marks
    axis_tick_len=0.8,                  # Length of axis tick marks
):
    """Draw a standard tanglegram: tree1 on top, tree2 on the bottom, with vertical mutation axes.

    Provide tree2 EITHER as before (linkage matrix / Newick string via `tree2`)
    OR as `clusters2` (+ `lengths2`). Tree 1 branches are coloured by tree2's
    flat clusters (n_clusters) using a strict-subtree policy.
    """
    # -- Step A: flat cluster colours from tree2 --
    tree2_info = None
    if clusters2 is not None:
        if tree2 is not None:
            raise ValueError("Pass either tree2 or clusters2, not both.")
        tree2_info = _build_cluster_tree(clusters2, lengths2, tree2_default_length)
        leaf_to_cluster = _flat_clusters_from_cluster_tree(tree2_info, n_clusters)
        cluster_assignments = np.array(sorted(set(leaf_to_cluster.values())))
    elif tree2 is None:
        raise ValueError("Provide tree2 or clusters2.")
    else:
        if isinstance(tree2, str):
            pcdh_linkage, pcdh_labels = newick_to_linkage(tree2)
        else:
            pcdh_linkage = np.asarray(tree2, dtype=float)
            pcdh_labels = list(labels2) if labels2 else [str(i) for i in range(pcdh_linkage.shape[0] + 1)]
        cluster_assignments = fcluster(pcdh_linkage, t=n_clusters, criterion='maxclust')
        leaf_to_cluster = {name: cluster_assignments[idx] for idx, name in enumerate(pcdh_labels)}

    if top_tree_colored_linewidth is None:
        top_tree_colored_linewidth = top_tree_linewidth + 0.5
    if bottom_tree_colored_linewidth is None:
        bottom_tree_colored_linewidth = bottom_tree_linewidth + 0.5
    if axis_fontsize is None:
        axis_fontsize = fontsize + 1

    cluster_colors = _generate_cluster_colors(
        np.unique(cluster_assignments),
        desaturation=cluster_color_desaturation,
        seed=cluster_color_seed,
    )

    # -- Step B: layouts, alternating re-sorts --
    def _get_layout2(reference_order):
        if tree2_info is not None:
            return _layout_from_cluster_tree(tree2_info, reference_order, tree2_leaf_cutoff)
        return _resolve_layout(tree2, labels2, reference_order=reference_order), None

    layout1 = _resolve_layout(tree1, labels1, reference_order=None)
    layout2, tree2_cut_info = _get_layout2(None)

    if optimize_order:
        prev_order1 = None
        for _ in range(n_reorder_passes):
            layout2, tree2_cut_info = _get_layout2(layout1["order"])
            layout1 = _resolve_layout(tree1, labels1, reference_order=layout2["order"])
            if layout1["order"] == prev_order1:
                break
            prev_order1 = layout1["order"]

    # Leaf-length cutoff: the cluster path applies it inside the layout already.
    if tree2_info is None:
        layout2, tree2_cut_info = _apply_leaf_length_cutoff(layout2, tree2_leaf_cutoff)

    order1, order2 = layout1["order"], layout2["order"]
    n1, n2 = len(order1), len(order2)

    unmatched = [n for n in order1 if n not in leaf_to_cluster]
    if unmatched:
        warnings.warn(
            f"{len(unmatched)} of {n1} tree1 labels have no cluster in tree2 and won't be "
            f"coloured (e.g. {unmatched[:3]!r}). Check the labels match in type and spelling."
        )

    sy1 = 1.0 / layout1["max_height"]
    sy2 = (1.0 / layout2["max_height"]) * bottom_tree_height_ratio

    gap_size = gap
    baseline_top = 0.0
    baseline_bottom = -gap_size

    x1 = {name: 5 + 10 * i for i, name in enumerate(order1)}
    x2_raw = {name: 5 + 10 * i for i, name in enumerate(order2)}

    width1 = 10 * n1
    width2 = 10 * n2
    scale = width1 / width2 if width2 else 1.0
    x2 = {name: x * scale for name, x in x2_raw.items()}

    fig, ax = plt.subplots(figsize=figsize)

    # --- Top tree ---
    for xs, ys, branch_leaves in layout1["segments"]:
        xs_final = [5 + 10 * x for x in xs]
        ys_final = [y * sy1 + baseline_top for y in ys]

        branch_clusters = {leaf_to_cluster[l] for l in branch_leaves if l in leaf_to_cluster}
        if len(branch_clusters) == 1:
            color = cluster_colors[list(branch_clusters)[0]]
        else:
            color = "black"

        lw = top_tree_colored_linewidth if color != "black" else top_tree_linewidth
        ax.plot(xs_final, ys_final, color=color, linewidth=lw)

    # --- Bottom tree ---
    for xs, ys, branch_leaves in layout2["segments"]:
        xs_final = [(5 + 10 * x) * scale for x in xs]
        ys_final = [baseline_bottom - y * sy2 for y in ys]

        color = "black"
        if color_bottom_tree:
            branch_clusters = {leaf_to_cluster[l] for l in branch_leaves if l in leaf_to_cluster}
            if len(branch_clusters) == 1:
                color = cluster_colors[list(branch_clusters)[0]]

        lw = bottom_tree_colored_linewidth if color != "black" else bottom_tree_linewidth
        ax.plot(xs_final, ys_final, color=color, linewidth=lw)

    # --- Break marks for cut-off tree2 leaves ---
    if cutoff_marker and tree2_cut_info:
        half = cutoff_marker_size / 2.0
        for name, (parent_h, orig_h, new_h) in tree2_cut_info.items():
            x = x2[name]
            y = baseline_bottom - new_h * sy2
            for dx in (-half * 0.5, half * 0.5):
                ax.plot(
                    [x + dx - half * 0.35, x + dx + half * 0.35],
                    [y - half, y + half],
                    color="black", linewidth=bottom_tree_linewidth,
                    solid_capstyle="round", zorder=5,
                )

    # --- Connecting lines ---
    common = [n for n in order1 if n in x2]
    for name in common:
        xt, xb = x1[name], x2[name]
        yt = layout1["leaf_height"][name] * sy1 + baseline_top
        yb = baseline_bottom - layout2["leaf_height"][name] * sy2
        ym = (yt + yb) / 2
        verts = [(xt, yt), (xt, ym), (xb, ym), (xb, yb)]
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]

        patch = mpatches.PathPatch(
            Path(verts, codes), facecolor="none", edgecolor="lightgrey",
            lw=connecting_linewidth, alpha=line_alpha,
        )
        ax.add_patch(patch)

    # --- Vertical Mutation / Distance Axes ---
    if show_axis:
        max_w = max(width1, width2 * scale)
        x_axis = -3.0 if axis_position == "left" else max_w + 3.0
        tick_dir = -1.0 if axis_position == "left" else 1.0
        ha_text = "right" if axis_position == "left" else "left"
        pad = 0.5

        # --- Top Tree Axis ---
        max_h1 = layout1["max_height"]
        locator1 = ticker.MaxNLocator(nbins=n_axis_ticks)
        ticks1 = [t for t in locator1.tick_values(0, max_h1) if 0 <= t <= max_h1]

        y1_min, y1_max = 0.0, 1.0
        ax.plot([x_axis, x_axis], [y1_min, y1_max], color="black", lw=axis_linewidth, zorder=10)

        for t in ticks1:
            y_pos = t * sy1
            ax.plot([x_axis, x_axis + tick_dir * axis_tick_len], [y_pos, y_pos],
                    color="black", lw=axis_linewidth, zorder=10)
            lbl = f"{int(t)}" if t == int(t) else f"{t:g}"
            ax.text(x_axis + tick_dir * (axis_tick_len + pad), y_pos, lbl,
                    ha=ha_text, va="center", fontsize=axis_fontsize)

        if axis_label1:
            ax.text(x_axis + tick_dir * (axis_tick_len + pad + 3.5), (y1_min + y1_max) / 2.0,
                    axis_label1, ha="center", va="center",
                    rotation=90 if axis_position == "left" else 270,
                    fontsize=axis_fontsize + 2, fontweight="bold")

        # --- Bottom Tree Axis ---
        max_h2 = layout2["max_height"]
        locator2 = ticker.MaxNLocator(nbins=n_axis_ticks)
        ticks2 = [t for t in locator2.tick_values(0, max_h2) if 0 <= t <= max_h2]

        y2_min = -gap_size
        y2_max = -gap_size - bottom_tree_height_ratio
        ax.plot([x_axis, x_axis], [y2_min, y2_max], color="black", lw=axis_linewidth, zorder=10)

        for t in ticks2:
            y_pos = -gap_size - t * sy2
            ax.plot([x_axis, x_axis + tick_dir * axis_tick_len], [y_pos, y_pos],
                    color="black", lw=axis_linewidth, zorder=10)
            lbl = f"{int(t)}" if t == int(t) else f"{t:g}"
            ax.text(x_axis + tick_dir * (axis_tick_len + pad), y_pos, lbl,
                    ha=ha_text, va="center", fontsize=axis_fontsize)

        if axis_label2:
            ax.text(x_axis + tick_dir * (axis_tick_len + pad + 3.5), (y2_min + y2_max) / 2.0,
                    axis_label2, ha="center", va="center",
                    rotation=90 if axis_position == "left" else 270,
                    fontsize=axis_fontsize + 2, fontweight="bold")

    # --- Leaf labels & Titles ---
    if add_labels:
        for name in order1:
            y = layout1["leaf_height"][name] * sy1 + baseline_top
            ax.text(x1[name], y - 0.02 * gap_size, name,
                    rotation=0, ha="center", va="top", fontsize=fontsize)
        for name in order2:
            y = baseline_bottom - layout2["leaf_height"][name] * sy2
            ax.text(x2[name], y + 0.02 * gap_size, name,
                    rotation=0, ha="center", va="bottom", fontsize=fontsize)

        ax.text(width1 / 2, 1.03, title1, ha="center", va="bottom",
                fontsize=fontsize + 3, fontweight="bold")
        ax.text(width1 / 2, -gap_size - bottom_tree_height_ratio - 0.03, title2, ha="center", va="top",
                fontsize=fontsize + 3, fontweight="bold")

    # Adjust x-limits to prevent axis labels from clipping
    max_x = max(width1, width2 * scale)
    if show_axis:
        xmin = -14 if axis_position == "left" else -5
        xmax = max_x + 14 if axis_position == "right" else max_x + 5
    else:
        xmin, xmax = -5, max_x + 5

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-gap_size - bottom_tree_height_ratio - 0.15, 1.15)
    ax.axis("off")
    fig.tight_layout()
    return fig, ax

from Bio import Phylo

def get_sample_PCDH_tree_bootstrap(sample_name, start_position, stop_position, newick_string=None,
                                   beta_filter=False, to_correct_beta=True, n_sites=1000):
    if to_correct_beta and beta_filter:
        raise ValueError("Error - can't use beta filter AND correct beta")

    # NEW: get the set of tip labels from the newick string
    tree_labels = None
    if newick_string is not None:
        tree = Phylo.read(StringIO(newick_string), "newick")
        tree_labels = {str(leaf.name) for leaf in tree.get_terminals()}

    for individual_id in os.listdir("/Users/samhackett/building_trees/sanger_cov_files"):
        if not sample_name in individual_id:
            continue
        cov_dir = f"/Users/samhackett/building_trees/sanger_cov_files/{individual_id}_merged"
        file_pattern = os.path.join(cov_dir, "*.cov")
        all_cov_files = sorted(glob.glob(file_pattern))

        # NEW: keep only files whose colony_id is in the newick tree
        cov_files = []
        colony_labels = []
        for f in all_cov_files:
            colony_id = os.path.basename(f).split("_")[1].split(".")[0][4:]
            if tree_labels is None or colony_id in tree_labels:
                cov_files.append(f)
                colony_labels.append(colony_id)

        # NEW: need at least 2 colonies to build a tree
        if len(cov_files) < 2:
            return [], []

        num_files = len(cov_files)
        file_names = [os.path.basename(f) for f in cov_files]

        # Step 1: Load and filter each file beforehand to save time
        processed_data = {}
        all_sites_set = set()

        for filepath in cov_files:
            name = os.path.basename(filepath)
            # (colony_labels is now built above, so the append is removed here)
            df = pd.read_csv(filepath, sep="\t")

            df_filtered = df[df["total_cov"] >= 5]
            df_filtered = df_filtered[df_filtered["pos_start"].between(start_position, stop_position)].copy()

            df_filtered["corrected_beta"] = [correct_beta(b) for b in df_filtered["beta"]]

            if beta_filter:
                df_filtered = df_filtered[
                    (df_filtered["beta"].between(0, 10)) |
                    (df_filtered["beta"].between(45, 55)) |
                    (df_filtered["beta"].between(90, 100))
                ]

            if to_correct_beta:
                series = df_filtered.set_index("pos_start")["corrected_beta"]
            else:
                series = df_filtered.set_index("pos_start")["beta"]

            processed_data[name] = series
            all_sites_set.update(series.index)

        # Step 2: Sample n_sites randomly (with replacement) from all available sites
        all_sites_list = list(all_sites_set)
        if len(all_sites_list) == 0:
            return [], []

        sampled_site_indices = np.random.choice(len(all_sites_list), size=n_sites, replace=True)
        sampled_sites = [all_sites_list[i] for i in sampled_site_indices]

        # Step 3: Initialize the matrix
        matrix = np.zeros((num_files, num_files))

        # Step 4: Pairwise average absolute differences using sampled sites
        for i in range(num_files):
            for j in range(i + 1, num_files):
                vals_i = processed_data[file_names[i]].reindex(sampled_sites)
                vals_j = processed_data[file_names[j]].reindex(sampled_sites)

                combined = pd.concat([vals_i, vals_j], axis=1).dropna()

                if not combined.empty:
                    avg_diff = np.abs(combined.iloc[:, 0] - combined.iloc[:, 1]).mean()
                    matrix[i, j] = avg_diff
                    matrix[j, i] = avg_diff
                else:
                    matrix[i, j] = np.nan
                    matrix[j, i] = np.nan

        if np.isnan(matrix).any():
            return [], []

        # Step 5: Build tree from distance matrix
        condensed_matrix = squareform(matrix)
        Z = linkage(condensed_matrix, method='average')

        return Z, colony_labels

def get_all_sites(sample_name,beta_filter = False,to_correct_beta=True,):
    if to_correct_beta and beta_filter:
        raise ValueError("Error - can't use beta filter AND correct beta")
    cov_dir = f"/Users/samhackett/building_trees/sanger_cov_files/{sample_name}_merged"
    print(cov_dir)
    file_pattern = os.path.join(cov_dir, "*.cov")
    cov_files = sorted(glob.glob(file_pattern))

    num_files = len(cov_files)
    file_names = [os.path.basename(f) for f in cov_files]

    #print(f"Found {num_files} .cov files. Processing...")

    # Step 1: Load and filter each file beforehand to save time
    # We index by (chromosome, start) to easily align sites between files
    processed_data = {}
    colony_labels = []
    all_sites = []
    for filepath in cov_files:
        name = os.path.basename(filepath)
        colony_id = name.split("_")[1].split(".")[0][4:]
        colony_labels.append(colony_id)
        # Read Bismark .cov file (tab-separated, no header)
        df = pd.read_csv(
            filepath,
            sep="\t", 
        )
        
        # Filter for coverage >= 5 right away
        df_filtered = df[df["total_cov"] >= 5]
        corrected_beta_arr = []
        for beta_val in df_filtered["beta"]:
            corrected_beta_arr.append(correct_beta(beta_val))
        df_filtered["corrected_beta"] = corrected_beta_arr
        all_sites.append(list(df_filtered["pos_start"]))
    flat_all_sites = []
    for site_list in all_sites:
        flat_all_sites = flat_all_sites+site_list
    all_sites = sorted(list(set(flat_all_sites)))
    return all_sites

import os
import re
import glob
import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage

import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

COV_ROOT = "/Users/samhackett/building_trees/sanger_cov_files"
LEAF_PATTERN = r'(?<=\(|\,)\s*([^\(\),\:\;\s]+)\s*(?=\:|\,|\)|\;)'


# ---------------------------------------------------------------------------
# 1. Which colonies do we want?
# ---------------------------------------------------------------------------
def parse_newick_leaf_ids(newick_string):
    """Return the set of leaf (colony) IDs found in a Newick string."""
    return set(re.findall(LEAF_PATTERN, newick_string))


# ---------------------------------------------------------------------------
# 2. Which files do we need?
# ---------------------------------------------------------------------------
def colony_id_from_path(filepath):
    """Extract the colony ID from a .cov file path."""
    name = os.path.basename(filepath)
    return name.split("_")[1].split(".")[0][4:]


def find_cov_files(sample_name, allowed_ids=None, cov_root=COV_ROOT):
    """
    Find all .cov files for individuals whose ID contains `sample_name`.
    If `allowed_ids` is given, keep only files whose colony ID is in it.
    Returns a list of file paths.
    """
    cov_files = []
    for individual_id in os.listdir(cov_root):
        if sample_name not in individual_id:
            continue
        cov_dir = os.path.join(cov_root, f"{individual_id}_merged")
        cov_files.extend(sorted(glob.glob(os.path.join(cov_dir, "*.cov"))))

    if allowed_ids is not None:
        cov_files = [f for f in cov_files if colony_id_from_path(f) in allowed_ids]
    return cov_files


# ---------------------------------------------------------------------------
# 3. Load each file as a beta-value series indexed by (chr, pos_start)
# ---------------------------------------------------------------------------
def load_beta_series(filepath, start_position, stop_position,
                     min_cov=5, beta_filter=False, to_correct_beta=True):
    """
    Read one Bismark .cov file and return a pd.Series of beta values
    indexed by (chr, pos_start), restricted to the requested region
    and coverage threshold.
    """
    df = pd.read_csv(filepath, sep="\t")

    df = df[df["total_cov"] >= min_cov]
    df = df[df["pos_start"].between(start_position, stop_position)].copy()

    if beta_filter:
        df = df[
            df["beta"].between(0, 10)
            | df["beta"].between(45, 55)
            | df["beta"].between(90, 100)
        ]

    if to_correct_beta:
        df["corrected_beta"] = [correct_beta(b) for b in df["beta"]]
        value_col = "corrected_beta"
    else:
        value_col = "beta"

    return df.set_index(["chr", "pos_start"])[value_col]


def load_all_beta_series(cov_files, start_position, stop_position, **kwargs):
    """
    Load every file in `cov_files`.
    Returns (colony_labels, series_list), in the same order as `cov_files`.
    """
    labels = [colony_id_from_path(f) for f in cov_files]
    series_list = [
        load_beta_series(f, start_position, stop_position, **kwargs)
        for f in cov_files
    ]
    return labels, series_list


# ---------------------------------------------------------------------------
# 4. Pairwise distances
# ---------------------------------------------------------------------------
def pairwise_methylation_distance(series_a, series_b):
    """
    Mean absolute beta difference over shared sites.
    Returns (distance, n_shared_sites); distance is NaN if no sites overlap.
    """
    combined = pd.concat([series_a, series_b], axis=1, join="inner")
    if combined.empty:
        return np.nan, 0
    diff = np.abs(combined.iloc[:, 0] - combined.iloc[:, 1]).mean()
    return diff, len(combined)

import numpy as np
import pandas as pd

def build_distance_matrix(series_list):
    n = len(series_list)
    if n < 2:
        return np.zeros((n, n)), 0.0

    # Align all series on the union of sites: shape (n_sites, n_series), NaN where missing
    X = pd.concat(series_list, axis=1, keys=range(n)).to_numpy(dtype=float)
    valid = ~np.isnan(X)
    V = valid.astype(np.float32)

    # State in {0, 1, 2}  (0 / 50 / 100)
    state = np.where(valid, X, 0.0) / 50.0

    # Number of shared sites for every pair
    overlap = V.T @ V

    # |a - b| (in state units) = sum over thresholds k=1,2 of |[a>=k] - [b>=k]|
    total = np.zeros((n, n), dtype=np.float64)
    for k in (1, 2):
        A = ((state >= k) & valid).astype(np.float32)   # indicator, 0 where NaN
        B = V - A                                        # valid and below threshold
        c = A.T @ B                                      # a above, b below
        total += c + c.T                                 # both directions
    total *= 50.0

    with np.errstate(divide="ignore", invalid="ignore"):
        matrix = total / overlap
    np.fill_diagonal(matrix, 0.0)

    iu = np.triu_indices(n, k=1)
    mean_overlap = float(overlap[iu].mean())
    return matrix, mean_overlap


# ---------------------------------------------------------------------------
# 5. Clustering
# ---------------------------------------------------------------------------
def cluster_distance_matrix(distance_matrix, method="average"):
    """Hierarchical clustering (scipy linkage matrix) from a square distance matrix."""
    return linkage(squareform(distance_matrix), method=method)


# ---------------------------------------------------------------------------
# Orchestrator (same signature and return values as before)
# ---------------------------------------------------------------------------
def get_sample_PCDH_tree(sample_name, start_position, stop_position,
                         newick_string=None, beta_filter=False, to_correct_beta=True):
    if to_correct_beta and beta_filter:
        raise ValueError("Error - can't use beta filter AND correct beta")

    allowed_ids = parse_newick_leaf_ids(newick_string) if newick_string is not None else None

    cov_files = find_cov_files(sample_name, allowed_ids)
    if len(cov_files) < 2:
        return [], [], 0.0  # not enough files to build a tree

    colony_labels, series_list = load_all_beta_series(
        cov_files, start_position, stop_position,
        beta_filter=beta_filter, to_correct_beta=to_correct_beta,
    )

    distance_matrix, mean_overlap = build_distance_matrix(series_list)
    if np.isnan(distance_matrix).any():
        return [], [], 0.0  # at least one pair shared no sites

    Z = cluster_distance_matrix(distance_matrix)
    return Z, colony_labels, mean_overlap

def add_errors(processed_data, p, seed=None):
    """
    Simulate sequencing/measurement errors on beta values (0, 0.5, 1, or NaN).

    beta=0    -> 0.5 w.p. 2p-2p^2, 1   w.p. p^2,   else stays 0
    beta=0.5  -> 0   w.p. p-p^2,   1   w.p. p-p^2, else stays 0.5
    beta=1    -> 0.5 w.p. 2p-2p^2, 0   w.p. p^2,   else stays 1

    NaN values are left untouched.

    Errors are independent across all (key, site) pairs.

    Parameters
    ----------
    processed_data : dict[str, pd.Series]
    p : float
    seed : int, optional

    Returns
    -------
    dict[str, pd.Series]
        New dict, called data_with_errors, with the same structure as processed_data.
    """
    rng = np.random.default_rng(seed)

    data_with_errors = {}
    for key, series in processed_data.items():
        beta = series.to_numpy(dtype=float, copy=True)
        result = beta.copy()

        # random draws for each element
        draw = rng.random(beta.shape)

        # masks for each starting value (NaN-safe: NaN != 0/0.5/1 anyway)
        is_0 = beta == 0
        is_half = beta == 50
        is_1 = beta == 100

        # --- beta = 0 ---
        # 1 w.p. p^2, 0.5 w.p. next 2p-2p^2, else stays 0
        result[is_0 & (draw < p**2)] = 100
        result[is_0 & (draw >= p**2) & (draw < p**2 + 2*p - 2*p**2)] = 50

        # --- beta = 0.5 ---
        # 0 w.p. p-p^2, 1 w.p. next p-p^2, else stays 0.5
        result[is_half & (draw < p - p**2)] = 0
        result[is_half & (draw >= p - p**2) & (draw < 2*(p - p**2))] = 100

        # --- beta = 1 ---
        # 0 w.p. p^2, 0.5 w.p. next 2p-2p^2, else stays 1
        result[is_1 & (draw < p**2)] = 0
        result[is_1 & (draw >= p**2) & (draw < p**2 + 2*p - 2*p**2)] = 50

        # NaNs are untouched automatically since is_0/is_half/is_1 are all False for NaN

        data_with_errors[key] = pd.Series(result, index=series.index, name=series.name)

    return data_with_errors


def get_sample_PCDH_tree_with_errors(sample_name, start_position, stop_position,error_rate = 0,newick_string=None, to_correct_beta=True):
    beta_filter = False
    allowed_ids = parse_newick_leaf_ids(newick_string) if newick_string is not None else None

    cov_files = find_cov_files(sample_name, allowed_ids)
    if len(cov_files) < 2:
        return [], [], 0.0  # not enough files to build a tree

    colony_labels, series_list = load_all_beta_series(
        cov_files, start_position, stop_position,
        beta_filter=beta_filter, to_correct_beta=to_correct_beta,
    )
    series_list_with_errors = add_errors(series_list,p=error_rate)
    distance_matrix, mean_overlap = build_distance_matrix(series_list_with_errors)
    if np.isnan(distance_matrix).any():
        return [], [], 0.0  # at least one pair shared no sites

    Z = cluster_distance_matrix(distance_matrix)
    return Z, colony_labels, mean_overlap

def get_processed_data(sample_name, start_position, stop_position, newick_string=None, beta_filter=False, to_correct_beta=True):
    if to_correct_beta and beta_filter:
        raise ValueError("Error - can't use beta filter AND correct beta")
    
    # 1. Extract allowed colony IDs from the Newick string if provided
    allowed_ids = None
    if newick_string is not None:
        leaf_pattern = r'(?<=\(|\,)\s*([^\(\),\:\;\s]+)\s*(?=\:|\,|\)|\;)'
        allowed_ids = set(re.findall(leaf_pattern, newick_string))

    # 2. Gather all matching .cov files across directories
    cov_files_all = []
    for individual_id in os.listdir("/Users/samhackett/building_trees/sanger_cov_files"):
        if sample_name not in individual_id:
            continue
        cov_dir = f"/Users/samhackett/building_trees/sanger_cov_files/{individual_id}_merged"
        file_pattern = os.path.join(cov_dir, "*.cov")
        cov_files_all.extend(sorted(glob.glob(file_pattern)))

    # 3. Filter files based on whether their colony ID is present in the Newick string
    cov_files = []
    #print("Allowed IDs from Newick:", allowed_ids)
    for filepath in cov_files_all:
        name = os.path.basename(filepath)
        colony_id = name.split("_")[1].split(".")[0][4:]
        #print("Found colony ID:", colony_id)
        if allowed_ids is not None and colony_id not in allowed_ids:
            continue
        cov_files.append(filepath)

    num_files = len(cov_files)
    if num_files < 2:
        # Not enough files to build a tree
        return [], [], 0.0

    file_names = [os.path.basename(f) for f in cov_files]

    # Step 4: Load and filter each file beforehand to save time
    processed_data = {}
    colony_labels = []
    all_sites = []
    
    for filepath in cov_files:
        name = os.path.basename(filepath)
        colony_id = name.split("_")[1].split(".")[0][4:]
        colony_labels.append(colony_id)
        
        # Read Bismark .cov file (tab-separated, no header)
        df = pd.read_csv(
            filepath,
            sep="\t", 
        )
        
        # Filter for coverage >= 5 right away
        df_filtered = df[df["total_cov"] >= 5]
        df_filtered = df_filtered[df_filtered["pos_start"].between(start_position, stop_position)]
        
        corrected_beta_arr = [correct_beta(beta_val) for beta_val in df_filtered["beta"]]
        df_filtered["corrected_beta"] = corrected_beta_arr
        
        if beta_filter:
            df_filtered = df_filtered[
                df_filtered["beta"].between(0, 10) | 
                df_filtered["beta"].between(45, 55) | 
                df_filtered["beta"].between(90, 100)
            ]
            
        all_sites.append(list(df_filtered["pos_start"]))
        
        # Set a unique index for genomic positions and keep only the beta value
        if to_correct_beta:
            series = df_filtered.set_index(["chr", "pos_start"])["corrected_beta"]
        else:
            series = df_filtered.set_index(["chr", "pos_start"])["beta"]
        processed_data[name] = series
    return processed_data

import numpy as np
import warnings
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage

def run_PCDH_permuted_iteration(data_matrix, colony_labels):
    """
    Performs a single iteration by randomly permuting sites independently 
    for each cell/sample (column-wise) and returning the resulting UPGMA tree.
    """
    if data_matrix is None or len(colony_labels) < 2:
        return [], []

    n_positions, n_samples = data_matrix.shape
    if n_positions == 0:
        return [], []

    # 1. Permute sites independently for each cell (column-wise shuffle)
    rand_matrix = np.random.rand(n_positions, n_samples)
    perm_indices = np.argsort(rand_matrix, axis=0)
    permuted_data = np.take_along_axis(data_matrix, perm_indices, axis=0)

    # 2. Vectorized pairwise absolute difference: shape (n_positions, n_samples, n_samples)
    diff = np.abs(permuted_data[:, :, None] - permuted_data[:, None, :])

    # 3. Pairwise mean across permuted sites, ignoring NaNs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        matrix = np.nanmean(diff, axis=0)

    if np.isnan(matrix).any():
        return [], []

    # 4. Build hierarchical tree from distance matrix
    condensed_matrix = squareform(matrix)
    Z = linkage(condensed_matrix, method='average')

    return Z, colony_labels



def build_consensus_structure(clades, lengths):
    """Parent links and root-to-node depths from frozenset clades + branch lengths."""
    clades = set(clades)
    root = frozenset().union(*clades)
    clades.add(root)  # make sure the root is present

    by_size = sorted(clades, key=len)
    parent = {}
    for i, c in enumerate(by_size):
        if c == root:
            continue
        # smallest strict superset = parent
        parent[c] = next(p for p in by_size[i + 1:] if c < p)

    depth = {root: lengths.get(root, 0.0)}
    for c in reversed(by_size):  # largest first, so parents are done before children
        if c != root:
            depth[c] = depth[parent[c]] + lengths[c]
    return root, parent, depth


def cut_into_clusters(clades, lengths, n, strict=False):
    """
    Cut the consensus tree at a root-distance threshold t so that there are n clusters.

    A branch is cut if it spans t (parent depth <= t < child depth). Leaves whose
    branch ends before t are kept as singleton clusters, so the clusters always
    partition the taxa even if the tree is not ultrametric.

    If exactly n clusters is not achievable (ties, polytomies, non-ultrametric
    lengths), the closest achievable count is used, unless strict=True, in which
    case a ValueError is raised.
    """
    root, parent, depth = build_consensus_structure(clades, lengths)
    clades = set(parent) | {root}

    def clusters_at(t):
        out = []
        for c in clades:
            if c == root:
                continue
            is_leaf = len(c) == 1
            if depth[parent[c]] <= t and (depth[c] > t or is_leaf):
                out.append(c)
        return out

    # The cluster set only changes at node depths, and is constant on [d_i, d_{i+1}),
    # so evaluating at each distinct depth covers every possible cut.
    candidates = sorted({d for d in depth.values() if d >= depth[root]})
    best, best_diff = None, None
    for t in candidates:
        cl = clusters_at(t)
        diff = abs(len(cl) - n)
        if best is None or diff < best_diff:
            best, best_diff = cl, diff
        if diff == 0:
            break

    if best_diff != 0:
        if strict:
            raise ValueError(f"No cut gives exactly {n} clusters "
                             f"(closest gives {len(best)}).")
        print(f"Warning: couldn't get exactly {n} clusters; using {len(best)}.")
    return best


def newick_clade_sets(newick):
    """Set of leaf-sets (frozensets) for every node in the rooted Newick tree."""
    tree = dendropy.Tree.get(data=newick, schema="newick",
                             rooting="force-rooted", preserve_underscores=True)
    clade_sets = set()
    for node in tree.postorder_node_iter():
        clade_sets.add(frozenset(leaf.taxon.label for leaf in node.leaf_iter()))
    return clade_sets


def clade_quality_score(newick, consensus_clades, consensus_lengths, n,
                        strict=False, return_details=False):
    """
    Proportion of non-trivial (size > 1) clusters from the consensus tree that
    form a complete clade in the Newick tree (MRCA's descendants == the cluster).
    """
    clusters = cut_into_clusters(consensus_clades, consensus_lengths, n, strict)
    newick_clades = newick_clade_sets(newick)

    nontrivial = [c for c in clusters if len(c) > 1]
    if not nontrivial:
        return (float("nan"), []) if return_details else float("nan")

    # In a rooted tree, a set of leaves is a complete clade iff it is exactly
    # the leaf set of some node, i.e. the MRCA has no extra descendants.
    results = [(c, c in newick_clades) for c in nontrivial]
    score = sum(ok for _, ok in results) / len(results)
    return (score, results) if return_details else score


def newick_to_clades_and_lengths(newick):
    """
    Convert a rooted Newick string into (clades, lengths) in the same format as
    the consensus-tree input: a set of frozensets of leaf labels (including the
    root and every leaf) and a dict mapping each frozenset to the length of the
    branch leading to it.

    - Missing branch lengths are treated as 0.
    - A missing root edge length is treated as 0.
    - Unary nodes (a node with a single child) share a leaf set with their child,
      so their branch lengths are summed into one clade. This keeps depths correct.
    """
    tree = dendropy.Tree.get(data=newick, schema="newick",
                             rooting="force-rooted", preserve_underscores=True)
    lengths = {}
    for node in tree.postorder_node_iter():
        clade = frozenset(leaf.taxon.label for leaf in node.leaf_iter())
        length = node.edge_length if node.edge_length is not None else 0.0
        lengths[clade] = lengths.get(clade, 0.0) + length
    return set(lengths), lengths


def clade_quality_score_newick(newick_ref, newick_to_cluster, n,
                               strict=False, return_details=False):
    """
    Same score as clade_quality_score, but the tree that gets cut into n clusters
    is also given as a Newick string.

    newick_ref        : tree on which clusters are tested for being complete clades
    newick_to_cluster : tree that is cut (by root distance) into n clusters
    """
    clades, lengths = newick_to_clades_and_lengths(newick_to_cluster)

    ref_taxa = frozenset().union(*newick_clade_sets(newick_ref))
    cut_taxa = frozenset().union(*clades)
    if ref_taxa != cut_taxa:
        raise ValueError(
            f"Taxon sets differ. Only in reference tree: {sorted(ref_taxa - cut_taxa)}; "
            f"only in tree to cluster: {sorted(cut_taxa - ref_taxa)}"
        )

    return clade_quality_score(newick_ref, clades, lengths, n,
                               strict=strict, return_details=return_details)

import numpy as np


def linkage_to_clusters(Z, labels, n):
    """
    Cut a scipy-style linkage matrix into exactly n clusters by performing the
    first (N - n) merges, in row order. This is the same result as
    scipy.cluster.hierarchy.cut_tree(Z, n_clusters=n).

    Z      : (N-1, 4) linkage matrix; rows are [idx_a, idx_b, height, size].
             Indices < N are original observations; N + k is the cluster
             formed by row k.
    labels : sequence of N taxon labels, in the same order as the observations
             used to build the linkage.
    """
    Z = np.asarray(Z)
    N = len(labels)
    if Z.shape != (N - 1, 4):
        raise ValueError(f"Expected linkage of shape ({N - 1}, 4) for {N} labels, "
                         f"got {Z.shape}.")
    if not 1 <= n <= N:
        raise ValueError(f"n must be between 1 and {N}, got {n}.")

    members = {i: frozenset([labels[i]]) for i in range(N)}
    for k in range(N - n):
        a, b = int(Z[k, 0]), int(Z[k, 1])
        members[N + k] = members.pop(a) | members.pop(b)
    return list(members.values())


def clade_quality_score_linkage(newick_ref, Z, labels, n, return_details=False):
    """
    Same score as before, but the tree that gets cut into n clusters is a
    linkage matrix.

    newick_ref : rooted Newick tree on which clusters are tested for being
                 complete clades
    Z, labels  : linkage matrix and the taxon labels of its observations
    """
    newick_clades = newick_clade_sets(newick_ref)
    ref_taxa = frozenset().union(*newick_clades)
    if ref_taxa != frozenset(labels) or len(set(labels)) != len(labels):
        raise ValueError(
            "Labels must be unique and match the Newick taxa. "
            f"Only in Newick: {sorted(ref_taxa - set(labels))}; "
            f"only in labels: {sorted(set(labels) - ref_taxa)}"
        )

    clusters = linkage_to_clusters(Z, labels, n)
    nontrivial = [c for c in clusters if len(c) > 1]
    if not nontrivial:
        return (float("nan"), []) if return_details else float("nan")

    results = [(c, c in newick_clades) for c in nontrivial]
    score = sum(ok for _, ok in results) / len(results)
    return (score, results) if return_details else score
