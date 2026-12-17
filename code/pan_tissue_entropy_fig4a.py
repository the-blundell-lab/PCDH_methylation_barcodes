#!/usr/bin/env python3
"""
region_epiallele_entropy.py
===========================

C. Boniface, PhD; 2026; Oregon Health & Science University (OHSU); boniface@ohsu.edu; compiled for generic use by Claude AI

Compute single-cell methylation **epiallele entropy** for an arbitrary set of
genomic regions, and emit the per-sample, per-region entropy table that
underlies the per-sample entropy distributions (box-and-whisker) in
Hackett/Boniface et al.

What it does
------------
For each sample (a directory of per-cell ALLC files) and each region in an
input BED, it:

  1. Reads every cell's ALLC, keeps CpG-context calls, collapses the two
     strands of each CpG dyad onto one coordinate (summing coverage), and keeps
     only positions observed exactly once in that cell (coverage == 1). Each
     cell's retained in-region calls are treated as one phased pseudo-read.
  2. Builds an anchor grid over the union of covered CpG positions in the region
     and extracts all overlapping `window_size`-CpG windows (default 10-mers).
  3. For each window, pools the fully-called pseudo-reads across cells (reads
     with an uncalled CpG beyond `n_tolerance` are excluded; fully-called only
     contribute to entropy) and computes Shannon entropy of the epiallele
     (methylation-pattern) frequency distribution.
  4. Summarizes the per-window entropies to one row per region (median, mean,
     quartiles, 10th/90th percentiles, and median full-read depth).

Entropy units (`--unit`, default `nats`):
  - `nats`         : ME = -sum_i f_i * ln(f_i)        (the paper's Eq. 1)
  - `bits_per_site`: (-sum_i f_i * log2(f_i)) / window_size   (depth- and
                     width-normalized form; identical ranking, differs by the
                     constant window_size*ln2)

Input layout
------------
One subdirectory per sample under --allc-root, each holding that sample's
per-cell ALLC files:

    <allc_root>/<sample>/<cell>.allc.tsv.gz      (or .allc.tsv)

ALLC is the methylpy/ALLCools tabular format: one row per cytosine with columns
chromosome, position(1-based), strand, context, methylated_count, coverage, ...

Output
------
A single tab-separated table with one row per (sample, region):

    sample  chr  start  end  n_windows  entropy_median  entropy_mean
    entropy_q25  entropy_q75  entropy_p10  entropy_p90  obs_median

Scope / scale
-------------
This is a self-contained reference implementation for a defined region set
(no download, caching, or cluster scheduling). It holds each sample's in-region
calls in memory, so for whole-genome-scale region sets (tens of thousands of
islands) use the chunked, scheduler-driven pipeline instead; for targeted or
candidate-region BEDs this script is sufficient.

Requires: numpy, pandas (plus the Python standard library).

Example
-------
    python region_epiallele_entropy.py \
        --regions-bed regions.bed \
        --allc-root /path/to/allc \
        --out region_entropy.tsv \
        --window-size 10 --n-tolerance 0.10 --min-observations 20 --workers 8
"""
import argparse
import bisect
import gzip
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ALLC_GLOBS = ("*.allc.tsv.gz", "*.allc.tsv")
OUT_COLUMNS = [
    "sample", "chr", "start", "end", "n_windows",
    "entropy_median", "entropy_mean", "entropy_q25", "entropy_q75",
    "entropy_p10", "entropy_p90", "obs_median",
]


# ---------------------------------------------------------------------------
# Region index
# ---------------------------------------------------------------------------

def load_regions(bed_path):
    """Return a list of (chrom, start, end) from a BED, sorted by (chrom, start,
    end). Half-open BED coordinates are used as-is."""
    regions = []
    with open(bed_path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith(("#", "track", "browser")):
                continue
            p = line.split("\t")
            if len(p) < 3:
                p = line.split()
            regions.append((p[0], int(p[1]), int(p[2])))
    regions.sort(key=lambda r: (r[0], r[1], r[2]))
    if not regions:
        sys.exit(f"No regions parsed from {bed_path}")
    return regions


def build_region_index(regions):
    """chrom -> (starts[], ends[], region_ids[]) sorted by start, for O(log n)
    position lookup. Regions are assumed non-overlapping (as CpG-dense islands
    are); if any overlap, the first by (start, end) wins."""
    by_chrom = defaultdict(list)
    for rid, (c, s, e) in enumerate(regions):
        by_chrom[c].append((s, e, rid))
    index = {}
    for c, ivs in by_chrom.items():
        ivs.sort()
        index[c] = ([s for s, _, _ in ivs],
                    [e for _, e, _ in ivs],
                    [i for _, _, i in ivs])
    return index


def region_of(chrom, pos, index):
    """Region id containing `pos` (BED half-open: start <= pos < end), or None."""
    entry = index.get(chrom)
    if entry is None:
        return None
    starts, ends, ids = entry
    i = bisect.bisect_right(starts, pos) - 1
    if i >= 0 and pos < ends[i]:
        return ids[i]
    return None


# ---------------------------------------------------------------------------
# ALLC reading: strand-collapsed, coverage==1 in-region CpG calls
# ---------------------------------------------------------------------------

def read_cell_region_calls(cell_file, index):
    """Parse one cell's ALLC and return {region_id: {pos: binary_mc}} for CpG
    positions inside any region, strand-collapsed, keeping only canonical
    positions with total coverage == 1.

    Strand collapse: a '-' strand cytosine at `pos` maps to the dyad coordinate
    `pos - 1`; methylated_count and coverage are summed across strands at that
    canonical position. A position seen on both strands (or twice) has coverage
    >= 2 and is dropped, because it cannot be assigned to a single allele.
    """
    opener = gzip.open if str(cell_file).endswith(".gz") else open
    mc = {}
    cov = {}
    prev_chrom = None
    have_chrom = False
    chrom_max_end = -1
    with opener(cell_file, "rt") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            parts = line.split("\t", 6)
            if len(parts) < 6:
                continue
            if not parts[3].startswith("CG"):
                continue
            chrom = parts[0]
            if chrom != prev_chrom:
                prev_chrom = chrom
                entry = index.get(chrom)
                have_chrom = entry is not None
                chrom_max_end = entry[1][-1] if have_chrom and entry[1] else -1
            if not have_chrom:
                continue
            pos = int(parts[1])
            if pos > chrom_max_end + 1:        # +1: '-' strand canonicalizes to pos-1
                continue
            c = int(parts[5])
            if c < 1:
                continue
            m = int(parts[4])
            canonical = pos - 1 if parts[2] == "-" else pos
            key = (chrom, canonical)
            mc[key] = mc.get(key, 0) + m
            cov[key] = cov.get(key, 0) + c

    out = defaultdict(dict)
    for (chrom, cpos), c in cov.items():
        if c != 1:
            continue
        rid = region_of(chrom, cpos, index)
        if rid is None:
            continue
        out[rid][cpos] = 1 if mc[(chrom, cpos)] >= 1 else 0
    return dict(out)


# multiprocessing worker state (set once per worker; avoids re-pickling index)
_WORKER_INDEX = {}


def _worker_init(index):
    _WORKER_INDEX["index"] = index


def _worker_read(cell_file_str):
    try:
        return read_cell_region_calls(Path(cell_file_str), _WORKER_INDEX["index"])
    except (OSError, EOFError, gzip.BadGzipFile) as exc:
        return f"bad:{exc}"


# ---------------------------------------------------------------------------
# Anchor-grid epiallele entropy
# ---------------------------------------------------------------------------

def region_window_entropies(callmaps, window_size, n_tolerance, unit):
    """From each cell's {pos: binary_mc} callmap for ONE region, return a list of
    (entropy, n_full) over all anchor windows that have at least one fully-called
    pseudo-read.

    A cell contributes to a window only if its covered span brackets the window
    (so interior gaps become 'N'); windows with more than floor(n_tolerance *
    window_size) N's for a cell exclude that cell, and only fully-called (0 N)
    pseudo-reads enter the entropy calculation.
    """
    max_n = int(np.floor(n_tolerance * window_size))
    grid = sorted({p for cm in callmaps for p in cm})
    if len(grid) < window_size:
        return []
    windows = [tuple(grid[i:i + window_size])
               for i in range(len(grid) - window_size + 1)]
    spans = [(min(cm), max(cm)) if cm else (None, None) for cm in callmaps]

    results = []
    for aw in windows:
        w_start, w_end = aw[0], aw[-1]
        counter = Counter()
        n_full = 0
        for cm, (cmin, cmax) in zip(callmaps, spans):
            if cmin is None or cmin > w_start or cmax < w_end:
                continue
            pattern = "".join(str(cm[p]) if p in cm else "N" for p in aw)
            n_missing = pattern.count("N")
            if n_missing > max_n:
                continue
            if n_missing == 0:
                counter[pattern] += 1
                n_full += 1
        if n_full == 0:
            continue
        tot = sum(counter.values())
        ps = np.array([v / tot for v in counter.values()])
        if unit == "nats":
            H = float(-(ps * np.log(ps)).sum())              # ME = -sum f ln f
        else:  # bits_per_site
            H = float(-(ps * np.log2(ps)).sum()) / window_size
        results.append((H, n_full))
    return results


def summarize_region(chrom, start, end, win):
    ent = np.array([h for h, _ in win])
    obs = np.array([d for _, d in win])
    return {
        "chr": chrom, "start": start, "end": end,
        "n_windows": len(ent),
        "entropy_median": float(np.median(ent)),
        "entropy_mean": float(np.mean(ent)),
        "entropy_q25": float(np.percentile(ent, 25)),
        "entropy_q75": float(np.percentile(ent, 75)),
        "entropy_p10": float(np.percentile(ent, 10)),
        "entropy_p90": float(np.percentile(ent, 90)),
        "obs_median": float(np.median(obs)),
    }


# ---------------------------------------------------------------------------
# Per-sample driver
# ---------------------------------------------------------------------------

def find_cell_files(sample_dir):
    for pat in ALLC_GLOBS:
        files = sorted(sample_dir.glob(pat))
        if files:
            return files
    return []


def process_sample(sample, sample_dir, regions, index, args):
    """Return a list of per-region summary row dicts (with `sample`) for one
    sample, or an empty list if it has no usable cells/regions."""
    cell_files = find_cell_files(sample_dir)
    if not cell_files:
        print(f"  [{sample}] no ALLC files in {sample_dir} — skipped", file=sys.stderr)
        return []
    if args.max_cells:
        cell_files = cell_files[:args.max_cells]

    # per-region list of per-cell callmaps
    per_region = defaultdict(list)
    n_bad = 0

    def _ingest(cell_calls):
        nonlocal n_bad
        if isinstance(cell_calls, str):          # "bad:<reason>"
            n_bad += 1
            return
        for rid, cm in cell_calls.items():
            if cm:
                per_region[rid].append(cm)

    if args.workers and args.workers > 1:
        import multiprocessing as mp
        with mp.Pool(args.workers, initializer=_worker_init, initargs=(index,)) as pool:
            for cc in pool.imap_unordered(_worker_read, [str(p) for p in cell_files],
                                          chunksize=16):
                _ingest(cc)
    else:
        for cf in cell_files:
            _ingest(_safe_read(cf, index))

    rows = []
    drop = {"no_cells": 0, "grid_lt_window": 0, "no_full_windows": 0, "below_min_obs": 0}
    for rid, (chrom, start, end) in enumerate(regions):
        callmaps = per_region.get(rid, [])
        if not callmaps:
            drop["no_cells"] += 1
            continue
        if len({p for cm in callmaps for p in cm}) < args.window_size:
            drop["grid_lt_window"] += 1
            continue
        win = region_window_entropies(callmaps, args.window_size, args.n_tolerance, args.unit)
        if not win:
            drop["no_full_windows"] += 1
            continue
        win = [(h, d) for h, d in win if d >= args.min_observations]
        if not win:
            drop["below_min_obs"] += 1
            continue
        row = summarize_region(chrom, start, end, win)
        row["sample"] = sample
        rows.append(row)

    print(f"  [{sample}] {len(cell_files)} cells, {len(rows)}/{len(regions)} regions "
          f"scored (drop: no_cells={drop['no_cells']}, "
          f"grid<window={drop['grid_lt_window']}, "
          f"no_full_windows={drop['no_full_windows']}, "
          f"below_min_obs={drop['below_min_obs']}"
          + (f", unreadable_cells={n_bad}" if n_bad else "") + ")",
          file=sys.stderr)
    return rows


def _safe_read(cell_file, index):
    try:
        return read_cell_region_calls(cell_file, index)
    except (OSError, EOFError, gzip.BadGzipFile) as exc:
        return f"bad:{exc}"


def discover_samples(allc_root, requested):
    if requested:
        dirs = [(s, allc_root / s) for s in requested]
    else:
        dirs = [(p.name, p) for p in sorted(allc_root.iterdir()) if p.is_dir()]
    missing = [s for s, d in dirs if not d.is_dir()]
    if missing:
        sys.exit(f"Sample directory not found: {', '.join(missing)}")
    if not dirs:
        sys.exit(f"No sample subdirectories under {allc_root}")
    return dirs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regions-bed", type=Path, required=True,
                    help="BED of regions to score (>=3 columns; half-open).")
    ap.add_argument("--allc-root", type=Path, required=True,
                    help="Directory with one subdirectory per sample, each "
                         "holding that sample's per-cell ALLC files.")
    ap.add_argument("--out", type=Path, required=True,
                    help="Output TSV: one row per (sample, region).")
    ap.add_argument("--samples", nargs="*", default=None,
                    help="Sample names (subdirectory names) to process. "
                         "Default: every subdirectory of --allc-root.")
    ap.add_argument("--window-size", type=int, default=10,
                    help="CpG sites per anchor window / epiallele length (default 10).")
    ap.add_argument("--n-tolerance", type=float, default=0.10,
                    help="Max fraction of uncalled CpGs tolerated in a window for "
                         "coverage accounting; entropy uses fully-called windows "
                         "only (default 0.10 -> 1 of 10).")
    ap.add_argument("--min-observations", type=int, default=20,
                    help="Minimum fully-called pseudo-read depth per window "
                         "(default 20). Scales with cell count; lower for small "
                         "tests.")
    ap.add_argument("--max-cells", type=int, default=None,
                    help="Cap cells per sample (default: use all).")
    ap.add_argument("--unit", choices=("nats", "bits_per_site"), default="nats",
                    help="Entropy unit. 'nats' = ME = -sum f ln f (Eq. 1, default); "
                         "'bits_per_site' = normalized log2 form.")
    ap.add_argument("--workers", type=int, default=1,
                    help="Parallel worker processes for ALLC parsing within a "
                         "sample (default 1).")
    args = ap.parse_args()

    regions = load_regions(args.regions_bed)
    index = build_region_index(regions)
    samples = discover_samples(args.allc_root, args.samples)
    print(f"{len(regions)} regions, {len(samples)} samples; "
          f"window={args.window_size}, n_tolerance={args.n_tolerance}, "
          f"min_observations={args.min_observations}, unit={args.unit}",
          file=sys.stderr)

    all_rows = []
    for sample, sdir in samples:
        all_rows.extend(process_sample(sample, sdir, regions, index, args))

    out = pd.DataFrame(all_rows, columns=OUT_COLUMNS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, sep="\t", index=False)
    print(f"\nWrote {len(out)} (sample, region) rows for {out['sample'].nunique()} "
          f"samples -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
