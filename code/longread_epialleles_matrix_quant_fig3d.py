#!/usr/bin/env python3
"""
mutant_epialleles_matrix_quant.py

C. Boniface, PhD; Oregon Health & Science University (OHSU) 2026; boniface@ohsu.edu

Build a read x CpG methylation matrix from long reads (nanopore) spanning a target position,
split it by haplotype, impute missing calls, cluster reads (hierarchical + k-means sub-clustering),
and write cluster-size quantification, a dendrogram + pileup PDF per haplotype, and a
Wald-Wolfowitz runs test of how mutant-carrying reads segregate within the major clade.

Inputs (made by run_mutant_epialleles_matrix_quant.sh):
  --modcalls              `modkit extract calls --cpg` TSV for the region
  --haplotyped_readnames  read_id <tab> HP1|HP2 (from the HP tag of a haplotagged BAM)
  --mutant_readnames      one read_id per line (reads carrying a variant of interest)
  --ref                   reference FASTA (indexed)
  --bam                   (recommended) indexed BAM the calls came from; reads whose alignment crosses the
                          target position inside a deletion / ref skip >= --min_del bp have no sequence there
                          and are excluded (eg reads from the deleted haplotype of a germline deletion)

Outputs in --outdir:
  <base>_matrix_quant.tsv                    cluster sizes per haplotype and clustering level
                                             (subclust 0 = hclust into --max_clusters,
                                              1 = k-means k=2, 2 = hclust k=2 of one k-means cluster)
  pdfs/<base>_hap{0,1}[_low_reads]_<pct mutant>.pdf   dendrogram + matrix pileup
  mut_runs_tests/<base>_hap{0,1}_mut_clade_test.tsv   runs test (chrom, pos, runs, expected, sd, z, p, pdf)
  dill_files/<base>_hap{0,1}.dill            all local variables for that haplotype

Version 1.11 (from v1.10): reads kept in file order (v1.10 used set order, so results changed
between runs); level-2 sub-clustering now splits the larger k-means cluster (v1.10 always took
k-means label 1); modkit calls with fail=true are dropouts ('N'); read spans use + strand
C coordinates for both strands (v1.10 dropped the first CpG of every '-' read).

Version 1.12: with --bam, reads with no sequence at the target position (target inside a CIGAR
deletion / ref skip >= --min_del bp) are excluded. Before, such reads passed the "first-to-last CpG
call spans the target" test and entered the matrix as mostly-'N' rows that were then imputed.
"""
import builtins
import os
import re
import shutil
from argparse import ArgumentParser
from collections import Counter, defaultdict

import dill
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pysam
import scipy.cluster.hierarchy as sch
import scipy.stats as stats
from pyfaidx import Fasta
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans


###################################################################
######################### Define Workflow #########################
###################################################################

def main():
    parser = ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument("--outdir", default="./")
    parser.add_argument("--modcalls", dest="modcalls_file", required=True,
                        help="read-level CpG modification calls TSV from 'modkit extract calls'")
    parser.add_argument("--haplotyped_readnames", dest="haplotype_readnames_file", required=True,
                        help="read_id <tab> haplotype (HP1/HP2; optional header containing 'haplotype')")
    parser.add_argument("--mutant_readnames", dest="mutant_readnames_file", required=True,
                        help="one read_id per line")
    parser.add_argument("--ref", dest="genome_fasta_file", required=True, help="reference FASTA")
    parser.add_argument("--bam", dest="bam_file", default=None,
                        help="indexed BAM the calls came from; excludes reads with no sequence at the target "
                             "(target inside a deletion / ref skip >= --min_del). Recommended.")
    parser.add_argument("--min_del", type=int, default=50,
                        help="min deletion / ref-skip length (bp) at the target that excludes a read [50]")
    parser.add_argument("--mut_chrom", required=True, help="chromosome of the target position (as in the TSV)")
    parser.add_argument("--mut_position", required=True, help="target position; only reads spanning it are used")
    parser.add_argument("--info", default=None, help="label for the region (plot title and quant table)")
    parser.add_argument("--min_read_cov", required=True, type=float,
                        help="min fraction of matrix CpGs with a call, per read")
    parser.add_argument("--min_cpg_cov", required=True, type=float,
                        help="min fraction of reads with a call, per CpG")
    parser.add_argument("--max_clusters", required=True, type=int, help="clusters for the hclust cut")
    parser.add_argument("--cpg_range", required=True,
                        help="keep CpGs whose methylation fraction is in (min, max) after imputation, eg 0.2-0.8")
    parser.add_argument("--impute_method", default="hamming", choices=["hamming", "None"],
                        help="'hamming' (kNN on masked Hamming distance) or 'None'")

    arg = parser.parse_args()
    outdir = arg.outdir
    modcalls_file = arg.modcalls_file
    mutant_readnames_file = arg.mutant_readnames_file
    haplotype_readnames_file = arg.haplotype_readnames_file
    genome_fasta_file = arg.genome_fasta_file
    bam_file = arg.bam_file
    min_del = arg.min_del
    mut_chrom = arg.mut_chrom
    mut_position = arg.mut_position
    info = arg.info
    min_read_cov = arg.min_read_cov
    min_cpg_cov = arg.min_cpg_cov
    max_clusters = arg.max_clusters
    cpg_range = arg.cpg_range
    impute_method = arg.impute_method
    ham_k = 5  ## number of similar reads to check for Hamming imputation
    print(f'Using CpG methylation range for positions in matrix: {cpg_range}')
    min_meth = float(cpg_range.split("-")[0])
    max_meth = float(cpg_range.split("-")[1])

    if info is None:
        info = ''

    file_base_out = os.path.basename(modcalls_file).split('.tsv')[0]  # base name for all result files
    os.makedirs(f'{outdir}/pdfs', exist_ok=True)
    os.makedirs(f'{outdir}/dill_files', exist_ok=True)

    print("Using local variables:")
    for k, v in locals().items():
        if str(k) == 'arg' or str(k) == 'parser':
            continue
        print(f'{k}: {v}')

    hap_reads_dict = get_haplotype_readnames(haplotype_readnames_file)

    ## Reads with no sequence at the target (target inside a large deletion in that read's alignment)
    no_seq_at_target = set()
    if bam_file:
        no_seq_at_target = reads_in_deletion_at(bam_file, mut_chrom, int(mut_position), min_del)
        hp_counts = Counter(hap_reads_dict.get(r, 'none') for r in no_seq_at_target)
        print(f'Excluding {len(no_seq_at_target)} reads whose alignment crosses the target inside a '
              f'deletion >= {min_del} bp (no sequence at the target); haplotype: '
              f'H1 {hp_counts.get(1, 0)}, H2 {hp_counts.get(2, 0)}, untagged {hp_counts.get("none", 0)}')
    else:
        print('WARNING: no --bam given; reads spanning the target inside a large deletion cannot be detected and may enter the matrix.')

    ## Load read ids
    print('Loading reads from tsv file...')
    read_dict, fract_covered_cpgs_list, low_cov_reads = load_epialleles(
        modcalls_file,
        genome_fasta_file,
        chrom=str(mut_chrom),
        target_position=int(mut_position),
        exclude_reads=no_seq_at_target,
    )
    if not read_dict:
        print("No reads found spanning the target position.")
        return

    ## Build matrix and filter
    print(f'Building matrix and filtering best reads/CpGs (min_cpg_cov:{min_cpg_cov}  min_read_cov:{min_read_cov})')
    matrix, cpgs, read_ids = build_matrix(read_dict)
    submatrix, cpgs, read_ids = filter_submatrix(matrix, cpgs, read_ids, min_read_cov=min_read_cov, min_cpg_cov=min_cpg_cov)
    if submatrix.shape[0] < 2 or submatrix.shape[1] < 2:
        print("Matrix too small after filtering (rows or columns < 2). Try reducing min_fract.")
        return

    with open(f'{outdir}/{file_base_out}_matrix_quant.tsv', 'w') as f:
        print('region_info\tchr_pos\thaploid\tcluster_id\tsubclust\tread_cnt\tread_fract\tnode_dist', file=f)

    ## Cluster reads in matrix by haplotype
    hap_list = [0, 1]
    for hap in hap_list:
        print(f'Isolating reads for haplotype {hap} from filtered matrix and clustering...')
        file_base_out_hap = f'{file_base_out}_hap{hap}'
        read_ids_hap = []
        submatrix_hap = []
        hap_hits = 0
        for read_id, mat_row in zip(read_ids, submatrix):
            read_hap = hap_reads_dict.get(read_id, 'none')  # 'none' if read name is not in dictionary
            if read_hap != 'none':
                if int(read_hap) - 1 == hap:  # haplotype files use 1/2, loop uses 0/1
                    read_ids_hap.append(read_id)
                    submatrix_hap.append(mat_row)
                    hap_hits += 1
        if hap_hits < 10:
            file_base_out_hap = f'{file_base_out}_hap{hap}_low_reads'
        if hap_hits == 0:
            continue
        if np.array(submatrix_hap).shape[0] < 2 or np.array(submatrix_hap).shape[1] < 2:
            print("Submatrix too small after filtering (rows or columns < 2). Try reducing min_read_cov or min_cpg_cov.")
            continue

        ## Get mutant read names and convert to list of True/False in order of submatrix read_ids
        with open(mutant_readnames_file) as f:
            mutant_readnames = [line.strip() for line in f if line.strip() in read_ids_hap]
        if not mutant_readnames:
            print("No matching subset read IDs found in filtered matrix.")
            mutant_readnames = []
        is_mut_list = []
        for read_id in read_ids_hap:
            if read_id in mutant_readnames:
                is_mut_list.append(True)
            else:
                is_mut_list.append(False)

        print('Haplotype filtered submatrix shape (reads, CpGs):', np.array(submatrix_hap).shape)

        if impute_method == 'hamming':
            print(f'Imputing missing data using Hamming KNN method (k={ham_k})')
            submat_imputed_pref, report = impute_with_hamming_knn(submatrix_hap, k=ham_k)
        else:
            submat_imputed_pref = submatrix_hap
            report = defaultdict(int)

        submat_imputed, row_indices, col_indices = filter_cpg_site_by_fract(np.array(submat_imputed_pref),
                                                                            min_meth=min_meth,
                                                                            max_meth=max_meth,
                                                                            reverse_filters=False)

        # Plot dendrogram-pileup
        print(f'Plotting haplotype {hap} matrix and hclust dendrogram...')
        savepath = f'{outdir}/pdfs/{file_base_out_hap}'
        title_loc = file_base_out_hap.split('lap_reads_')[-1]  # trim all but location and haplotype from file name
        title = f'{info} {title_loc} (cpg_cov>{min_cpg_cov} read_cov>{min_read_cov})'
        cluster_ids, linkage_matrix = cluster_binary_matrix(submat_imputed, max_clusters=max_clusters)  # hamming, average linkage
        cluster_ids, leaf_order, final_savepath = plot_dendrogram_with_matrix(
            submat_imputed,
            linkage_matrix,
            cluster_ids,
            max_clusters=max_clusters,
            is_mut_list=is_mut_list,
            save=True,
            savepath=savepath,
            show=False,
            title=title,
        )

        ## Quantify clusters: level 0 = hclust cut into max_clusters
        subclust_n = 0
        c = Counter(cluster_ids)
        clust_dist_dict = cluster_distances_by_id(linkage_matrix, cluster_ids)
        with open(f'{outdir}/{file_base_out}_matrix_quant.tsv', 'a') as f:
            i = 0
            for k, v in c.items():
                print(f'{info}\t{mut_chrom}_{mut_position}\t{hap}\t{i}\t{subclust_n}\t{v}\t{v/len(submat_imputed)}\t{clust_dist_dict[k]}', file=f)
                i += 1

        ## Sub-clustering: level 1 = k-means k=2 on the whole haploid matrix (node_dist reported as 0)
        subclust_n = 1
        cluster_ids, consensus_sequences = kmeans_cluster(submat_imputed, n_clusters=2)
        c = Counter(cluster_ids)
        with open(f'{outdir}/{file_base_out}_matrix_quant.tsv', 'a') as f:
            i = 0
            for k, v in c.items():
                print(f'{info}\t{mut_chrom}_{mut_position}\t{hap}\t{i}\t{subclust_n}\t{v}\t{v/len(submat_imputed)}\t0', file=f)
                i += 1

        ## level 2 = hclust k=2 within the larger k-means cluster
        subclust_n = 2
        clustered_Mf, clusterIDs_out, c0_Mf, c1_Mf = sort_epialleles_into_cluster_0or1(cluster_ids, submat_imputed, major_first=True)
        if len(c0_Mf) < 2:   # c0_Mf is the larger cluster
            print('Larger k-means cluster has < 2 reads; skipping level-2 sub-clustering.')
        else:
            c0_Mf_cluster_ids, c0_Mf_linkage_matrix = cluster_binary_matrix(c0_Mf, max_clusters=2)
            c = Counter(c0_Mf_cluster_ids)
            print('c:', c)
            clust_dist_dict = cluster_distances_by_id(c0_Mf_linkage_matrix, c0_Mf_cluster_ids)
            print('clust_dist_dict:', clust_dist_dict)
            with open(f'{outdir}/{file_base_out}_matrix_quant.tsv', 'a') as f:
                i = 0
                for k, v in c.items():
                    print(f'{info}\t{mut_chrom}_{mut_position}\t{hap}\t{i}\t{subclust_n}\t{v}\t{v/len(c0_Mf_cluster_ids)}\t{clust_dist_dict[k]}', file=f)
                    i += 1

        ## Segregation analysis for mutant reads in major cluster
        print("Evaluating clustering of mutant reads in major cluster with Wald-Wolfowitz runs test...")
        try:
            result = WW_runs_test(cluster_ids,
                                  is_mut_list,
                                  leaf_order,
                                  min_depth=40,
                                  min_minorclade_depth=8,
                                  min_majorclade_depth=10,
                                  min_wt_fract=0.8,
                                  )
        except Exception:
            print('Failed...')
            result = []

        if len(result) == 0:
            print("No valid mutation runs test results. Skipping save...")
        else:
            os.makedirs(f'{outdir}/mut_runs_tests', exist_ok=True)
            outfile = f"{outdir}/mut_runs_tests/{file_base_out_hap}_mut_clade_test.tsv"
            print('Results:')
            print("   Observed number of mutant or WT read runs:", result["observed_runs"])
            print("   Expected runs:", round(result["expected_runs"], 2))
            print("   Standard deviation:", round(result["std_dev"], 2))
            print("   Z-score:", round(result["z_score"], 2))
            print("   P-value:", result["p_value"])
            print("Saving results...")
            with open(outfile, 'w') as f:
                print(f'{mut_chrom}\t{mut_position}\t{result["observed_runs"]}\t{round(result["expected_runs"], 2)}\t{result["std_dev"]}\t{result["z_score"]}\t{result["p_value"]}\t{final_savepath}', file=f)
            os.makedirs(f'{outdir}/mut_runs_tests/pdfs', exist_ok=True)
            shutil.copy(final_savepath, f'{outdir}/mut_runs_tests/pdfs/{os.path.basename(final_savepath)}')

        print('Saving variables to dill file...')
        vars_dict_out = {}
        snapshot = locals().copy()
        for k, v in snapshot.items():
            if str(k) == 'arg' or str(k) == 'parser':
                continue
            vars_dict_out[k] = v
        results_file_name = save_obj(vars_dict_out, dir=f'{outdir}/dill_files/', filename=file_base_out_hap)
        print(f'Results saved as {results_file_name}')


###################################################################
### Matrix building, filtering, and clustering functions        ###
###################################################################

# --- Find CpGs in genome ---
def find_genomic_cpgs_positive_strand(genome, chrom, start, end):
    """0-based positions of the C of every CpG in [start, end] (+ strand)."""
    q_start = int(start)
    q_end = int(end) + 2  # +2 to catch CpGs at end
    seq = genome[str(chrom)][q_start:q_end].seq.upper()
    return [start + i for i in range(len(seq) - 1) if seq[i:i+2] == 'CG']


def call_is_fail(value):
    """modkit 'fail' column -> bool (pandas may read it as bool or as the strings true/false)."""
    return value is True or str(value).strip().lower() == 'true'


def assign_methylation_state(call_code):
    """1 = methylated ('m'), 0 = anything else ('-' canonical; 'h' 5hmC also scored 0)."""
    return 1 if call_code == 'm' else 0


def back_to_back_check(poses_in):
    cnt = 0
    pos = 0
    for pos_i in poses_in:
        if pos_i - pos == 1:
            cnt += 1
        pos = pos_i
    return cnt


# --- Reads without sequence at the target ---
def reads_in_deletion_at(bam_file, chrom, pos0, min_del=50):
    """Names of primary reads whose alignment crosses 0-based reference position pos0 inside a
    D or N CIGAR operation of >= min_del bp, i.e. reads with no sequence at pos0 (bam.fetch returns
    them because their start-to-end span covers pos0)."""
    out = set()
    with pysam.AlignmentFile(bam_file) as bam:
        contig = next((c for c in (str(chrom), f'chr{chrom}', str(chrom).removeprefix('chr')) if c in bam.references), None)
        if contig is None:
            raise SystemExit(f'contig {chrom!r} not in {bam_file}')
        for aln in bam.fetch(contig, pos0, pos0 + 1):
            if aln.is_unmapped or aln.is_secondary or aln.is_supplementary:
                continue
            ref = aln.reference_start
            for op, length in aln.cigartuples:
                if op in (0, 7, 8):            # M, =, X: aligned bases
                    ref += length
                elif op in (2, 3):             # D, N: reference without bases
                    if length >= min_del and ref <= pos0 < ref + length:
                        out.add(aln.query_name)
                        break
                    ref += length
                if ref > pos0:
                    break
    return out


# --- Haplotype read names ---
def strip_haplotype_text(hap_str):
    return int(re.sub(r'\D', '', hap_str))  # 'HP1' / 'H1' / '1' -> 1


def get_haplotype_readnames(haplotype_readnames_file):
    with open(haplotype_readnames_file) as f:
        first_line = f.readline().strip('\n')
    if "haplotype" in first_line:
        print(f'Loading haplotype reads file:\n{haplotype_readnames_file}')
        haplotype_reads = pd.read_csv(haplotype_readnames_file, sep='\t', usecols=[0, 1])
    else:
        print(f'Loading haplotype reads file and adding header:\n{haplotype_readnames_file}')
        haplotype_reads = pd.read_csv(haplotype_readnames_file, sep='\t', usecols=[0, 1], names=["#readname", "haplotype"])
    haplotype_reads["readname"] = haplotype_reads["#readname"].str.replace(" ", "")  # sometimes there is a space in the readname
    haplotype_reads["haplotype"] = haplotype_reads["haplotype"].str.replace(" ", "")
    haplotype_reads = haplotype_reads[haplotype_reads['haplotype'] != 'none']
    return dict(zip(haplotype_reads["readname"].tolist(),
                    [strip_haplotype_text(h) for h in haplotype_reads["haplotype"].tolist()]))


# --- Load modkit calls and map to positive-strand CpGs ---
def load_epialleles(tsv_path, genome_fasta, chrom=None, target_position=None, exclude_reads=frozenset()):
    genome = Fasta(genome_fasta, sequence_always_upper=True)
    readcalls_df = pd.read_csv(f'{tsv_path}',
                               sep='\t',
                               usecols=[0, 2, 3, 5, 11, 17],
                               skiprows=1,
                               names=['read_name', 'ref_position', 'chrom', 'strand', 'call_code', 'fail'],
                               )

    readnames = list(dict.fromkeys(readcalls_df['read_name'].to_list()))  # unique, in file order (deterministic)
    print(f'Loaded {len(readnames)} reads.')
    assert len(readnames) != 0, 'TSV FILE was empty...'

    print('Building epialleles from reads...')
    called_cpgs = sorted(set(readcalls_df['ref_position']))

    chroms = set(readcalls_df['chrom'].astype(str).to_list())
    if len(chroms) > 1:
        raise SystemExit(f'input tsv covers more than one chromosome ({chroms}), which is unsupported; filter to one chromosome')
    start, stop = called_cpgs[0], called_cpgs[-1]
    genomic_cpgs_positive_strand = find_genomic_cpgs_positive_strand(genome, chrom, start, stop)  # C of each CpG, + strand
    print(f'Reads in tsv file include: {len(called_cpgs)} unique Cs in CpGs (both strands), or {len(genomic_cpgs_positive_strand)} CpGs as single units (positive strand)')
    print('Sanity check: infile CpGs back-to-back positions (include positive and negative strands, so back-to-back positions expected...):', back_to_back_check(called_cpgs))
    print('Sanity check: genome CpGs back-to-back positions (back-to-back positions not expected, should be 0):', back_to_back_check(genomic_cpgs_positive_strand))

    ## build epialleles
    all_cpgs_within_reads = []
    fract_covered_cpgs_list = []
    low_cov_reads = []
    read_dict = {}
    print(f'Scanning {len(readnames)} reads in tsv...')
    for readname in readnames:
        if readname in exclude_reads:
            continue  # no sequence at the target (inside a large deletion in this read)
        readcalls_df_read_name = readcalls_df[readcalls_df['read_name'] == readname]

        chromosome = str(readcalls_df_read_name.iloc[0]['chrom'])
        readstrand = readcalls_df_read_name.iloc[0]['strand']
        assert chromosome == chrom, f'the chromosome of the input reads ({chromosome}) does not match the target chromosome ({chrom})!'

        ## CpG positions on the + strand C: '-' rows report the G of the CpG, so shift by -1
        called_cpg_poses = readcalls_df_read_name['ref_position'].to_list()
        if readstrand == '-':
            called_cpg_poses = [e - 1 for e in called_cpg_poses]

        ## Read span = first to last CpG with a row (either strand, any row order)
        epistart, epistop = min(called_cpg_poses), max(called_cpg_poses)
        if epistart > target_position or epistop < target_position:
            continue  # read does not span the target position

        ## Calls; failed calls (no confidence in either state) are left out -> 'N' (dropout) below
        read_dict[readname] = {}
        called_cpg_dict = {pos: assign_methylation_state(code)
                           for pos, code, fail in zip(called_cpg_poses,
                                                      readcalls_df_read_name['call_code'].to_list(),
                                                      readcalls_df_read_name['fail'].to_list())
                           if not call_is_fail(fail)}

        ## Reference CpGs between the read's first and last call
        all_cpgs_within_read = []
        for cpg_site in genomic_cpgs_positive_strand:
            if epistart <= cpg_site <= epistop:
                all_cpgs_within_read.append(cpg_site)
                if cpg_site not in all_cpgs_within_reads:
                    all_cpgs_within_reads.append(cpg_site)

        ## Fraction of expected CpGs that have a (passing) call (a very low value suggests a coordinate problem)
        fract_covered_cpgs = len(set(all_cpgs_within_read) & set(called_cpg_dict)) / len(all_cpgs_within_read)
        fract_covered_cpgs_list.append(fract_covered_cpgs)
        if fract_covered_cpgs < 0.5:
            low_cov_reads.append(readname)

        ## Every CpG in the read's span gets a state; 'N' where the read has no call
        for cpg_position in all_cpgs_within_read:
            if cpg_position in called_cpg_dict:
                cpg_state = called_cpg_dict[cpg_position]
            else:
                cpg_state = 'N'  # no call: dropout, deletion or failed call
            read_dict[readname][cpg_position] = cpg_state

    print(f"Found {len(read_dict)} usable reads with {len(all_cpgs_within_reads)} called CpGs sites")
    return read_dict, fract_covered_cpgs_list, low_cov_reads


# --- Build matrix ---
def build_matrix(read_dict):
    all_cpgs = sorted({pos for call in read_dict.values() for pos in call})
    matrix = []
    read_ids = []
    for rid, call_dict in read_dict.items():
        matrix.append([call_dict.get(pos, 'N') for pos in all_cpgs])
        read_ids.append(rid)
    return np.array(matrix, dtype=object), all_cpgs, read_ids


# --- Filter matrix ---
def compute_missing_fractions(matrix):
    row_miss = [builtins.sum(1 for val in row if val == 'N') / len(row) for row in matrix]
    col_miss = [builtins.sum(1 for row in matrix if row[j] == 'N') / len(matrix) for j in range(len(matrix[0]))]
    return row_miss, col_miss


def filter_largest_submatrix(matrix, min_read_cov=0.8, min_cpg_cov=0.8):
    """Greedily drop the row or column with the most missing calls until all rows and columns pass."""
    max_missing_cpg_row = 1 - min_read_cov
    max_missing_cpg_col = 1 - min_cpg_cov
    row_indices = list(range(len(matrix)))
    col_indices = list(range(len(matrix[0])))
    while True:
        current_matrix = [[matrix[i][j] for j in col_indices] for i in row_indices]
        row_miss, col_miss = compute_missing_fractions(current_matrix)
        worst_row = max((val, idx) for idx, val in enumerate(row_miss))
        worst_col = max((val, idx) for idx, val in enumerate(col_miss))
        if worst_row[0] < max_missing_cpg_row and worst_col[0] < max_missing_cpg_col:
            break
        if worst_row[0] >= worst_col[0]:
            del row_indices[worst_row[1]]
        else:
            del col_indices[worst_col[1]]
        if not row_indices or not col_indices:
            return [], [], []
    final_matrix = np.array([[matrix[i][j] for j in col_indices] for i in row_indices])
    return final_matrix, row_indices, col_indices


def filter_submatrix(matrix, cpgs, read_ids, min_read_cov=0.8, min_cpg_cov=0.8):
    matrix = np.array(matrix, dtype=object)
    print(f'Prefilter matrix shape: {matrix.shape}')
    filtered_matrix, valid_reads, valid_cpgs = filter_largest_submatrix(matrix, min_read_cov=min_read_cov, min_cpg_cov=min_cpg_cov)
    print(f'Constructed submatrix with {min_cpg_cov}')
    if len(valid_reads) == 0:
        print(f'Unable to create submatrix with min_cpg_cov of {min_cpg_cov}. Falling back to min_cpg_cov of 0.5...')
        filtered_matrix, valid_reads, valid_cpgs = filter_largest_submatrix(matrix, min_read_cov=min_read_cov, min_cpg_cov=0.5)
        if len(valid_reads) == 0:
            print(f'Unable to create submatrix with min_cpg_cov of {min_cpg_cov}. Falling back to min_cpg_cov of 0.3...')
            filtered_matrix, valid_reads, valid_cpgs = filter_largest_submatrix(matrix, min_read_cov=min_read_cov, min_cpg_cov=0.3)
            if len(valid_reads) == 0:
                print('Unable to construct matrix...')
                return np.empty((0, 0)), [], []
    print(f'Postfilter matrix shape: {filtered_matrix.shape}')
    final_read_ids = [read_ids[i] for i in valid_reads]
    final_cpgs = [cpgs[j] for j in valid_cpgs]
    return np.array(filtered_matrix), final_cpgs, final_read_ids


def filter_cpg_site_by_fract(submatrix, min_meth=0.1, max_meth=0.9, reverse_filters=False):
    print(f'Filtering CpG positions in imputed matrix to meet the conditions:  min_meth:{min_meth}; max_meth:{max_meth}; reverse_filters{reverse_filters}')
    print(f'Matrix shape before: {submatrix.shape}')
    valid_cpg_idxs = []
    for i, col in enumerate(submatrix.T):
        col_meth_fract = builtins.sum([1 for e in col if e in [1, '1']]) / len([e for e in col if e != 'N'])
        if reverse_filters:
            if col_meth_fract < min_meth or col_meth_fract > max_meth:
                valid_cpg_idxs.append(i)
        else:
            if min_meth < col_meth_fract < max_meth:
                valid_cpg_idxs.append(i)
    row_indices = range(len(submatrix))
    submatrix_out = np.array([[submatrix[i][j] for j in valid_cpg_idxs] for i in row_indices])
    print(f'Matrix shape After: {submatrix_out.shape}')
    return submatrix_out, row_indices, valid_cpg_idxs


# --- Imputation: Hamming-distance kNN ---
# Each 'N' is filled with the majority value at that column among the k rows with the smallest
# masked Hamming distance (non-'N' positions only); if no row qualifies, the column's most common value.
def hamming_distance_masked(row1, row2):
    matches = [(a, b) for a, b in zip(row1, row2) if a != 'N' and b != 'N']
    if not matches:
        return None
    return sum(a != b for a, b in matches) / len(matches)


def impute_with_hamming_knn(matrix, k=3):
    matrix = np.array(matrix, dtype=object)
    rows, cols = matrix.shape
    imputation_report = defaultdict(int)
    for i in range(rows):
        for j in range(cols):
            if matrix[i, j] == 'N':
                distances = []
                for r in range(rows):
                    if r == i or matrix[r, j] == 'N':
                        continue
                    dist = hamming_distance_masked(matrix[i], matrix[r])
                    if dist is not None:
                        distances.append((dist, matrix[r, j]))
                if distances:
                    distances.sort(key=lambda x: x[0])
                    nearest_values = [val for _, val in distances[:k]]
                    matrix[i, j] = Counter(nearest_values).most_common(1)[0][0]
                    imputation_report[(i, j)] = k
                else:
                    col_values = [matrix[r, j] for r in range(rows) if matrix[r, j] != 'N']
                    if col_values:
                        matrix[i, j] = Counter(col_values).most_common(1)[0][0]
                    else:
                        np.random.seed(42)
                        matrix[i, j] = np.random.choice(['0', '1'])  # degenerate case: column all 'N'
                    imputation_report[(i, j)] = 0
    return matrix.tolist(), imputation_report


# --- Clustering ---
def kmeans_cluster(matrix, n_clusters=2):
    """K-means labels (0..n_clusters-1) for the rows of a 0/1 matrix."""
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    km_clusters = km.fit_predict(matrix)
    return km_clusters, {}


def sort_epialleles_into_cluster_0or1(clusters, epiallele_matrix_in, major_first=True):
    """Split rows by k-means label (0 / 1) into two groups; with major_first, the larger group first."""
    assert len(clusters) == len(epiallele_matrix_in), 'Number of epialleles is different than number of clusters!'
    cluster_0_matrix = [epi_i for cluster, epi_i in zip(clusters, epiallele_matrix_in) if cluster == 0]
    cluster_1_matrix = [epi_i for cluster, epi_i in zip(clusters, epiallele_matrix_in) if cluster == 1]
    if major_first and len(cluster_0_matrix) < len(cluster_1_matrix):
        cluster_out1, cluster_out2 = cluster_1_matrix, cluster_0_matrix
        clusterIDs_out = [1] * len(cluster_1_matrix) + [0] * len(cluster_0_matrix)
    else:
        cluster_out1, cluster_out2 = cluster_0_matrix, cluster_1_matrix
        clusterIDs_out = [0] * len(cluster_0_matrix) + [1] * len(cluster_1_matrix)
    return cluster_out1 + cluster_out2, clusterIDs_out, cluster_out1, cluster_out2


# Modified Hamming distance that ignores 'N'
def modified_hamming(x, y):
    valid = [(a, b) for a, b in zip(x, y) if a != 'N' and b != 'N']
    if len(valid) == 0:
        return 1.0
    return builtins.sum(a != b for a, b in valid) / len(valid)


def cluster_binary_matrix(matrix, method='average', max_clusters=5):
    """Hierarchical clustering on modified Hamming distance (average linkage), cut into max_clusters."""
    matrix = np.array(matrix, dtype=object)
    dists = pdist(matrix, metric=modified_hamming)
    linkage_matrix = sch.linkage(dists, method=method)
    cluster_ids = sch.fcluster(linkage_matrix, t=max_clusters, criterion='maxclust')
    return cluster_ids, linkage_matrix


def cluster_distances_by_id(linkage_matrix, clusters):
    """Map each final cluster ID to the merge distance at which it was formed (0 for singletons)."""
    n_samples = len(clusters)
    cluster_map = {i: [i] for i in range(n_samples)}
    cluster_distances = {}
    for cluster_id, (i1, i2, dist, _) in enumerate(linkage_matrix, start=n_samples):
        i1, i2 = int(i1), int(i2)
        members = cluster_map.pop(i1) + cluster_map.pop(i2)
        cluster_map[cluster_id] = members
        for final_cluster_id in set(clusters):
            member_indices = np.where(clusters == final_cluster_id)[0].tolist()
            if sorted(member_indices) == sorted(members):
                cluster_distances[final_cluster_id] = dist
    for final_cluster_id in set(clusters):
        if final_cluster_id not in cluster_distances:
            cluster_distances[final_cluster_id] = 0.0
    return cluster_distances


# --- Wald-Wolfowitz runs test ---
# Within the major clade, reads are taken in dendrogram order and coded 1 (mutant) / 0 (WT).
# Fewer runs than expected (negative z) = mutant reads cluster together; low p = non-random order.
def runs_test(sequence):
    n1 = sequence.count(1)
    n2 = sequence.count(0)
    if n1 == 0 or n2 == 0:
        raise ValueError("Sequence must contain both 0s and 1s")
    runs = 1
    for i in range(1, len(sequence)):
        if sequence[i] != sequence[i - 1]:
            runs += 1
    expected_runs = ((2 * n1 * n2) / (n1 + n2)) + 1
    std_runs = ((2 * n1 * n2 * (2 * n1 * n2 - n1 - n2)) /
                (((n1 + n2) ** 2) * (n1 + n2 - 1))) ** 0.5
    z = (runs - expected_runs) / std_runs
    p = 2 * (1 - stats.norm.cdf(abs(z)))  # two-tailed
    return {"observed_runs": runs, "expected_runs": expected_runs, "std_dev": std_runs, "z_score": z, "p_value": p}


def WW_runs_test(cluster_ids, is_mut_list, leaf_order, min_depth=40, min_minorclade_depth=10,
                 min_majorclade_depth=10, min_wt_fract=0.95):
    ordered_cluster_ids = [int(cluster_ids[e]) for e in leaf_order]
    ordered_is_mut_list = [int(is_mut_list[e]) for e in leaf_order]

    if len(cluster_ids) < min_depth:
        print('Not enough reads for cluster segregation analysis...')
        return {}

    c = Counter(cluster_ids)
    print(c.most_common(2))
    top_2_clades = [int(e[0]) for e in c.most_common(2)]

    cladeA_idxs = [idx for idx, e in enumerate(ordered_cluster_ids) if e == top_2_clades[0]]
    cladeA_is_mut = [ordered_is_mut_list[idx] for idx in cladeA_idxs]
    cladeB_idxs = [idx for idx, e in enumerate(ordered_cluster_ids) if e == top_2_clades[1]]
    cladeB_is_mut = [ordered_is_mut_list[idx] for idx in cladeB_idxs]
    cladeB_is_mut_fract = sum(cladeB_is_mut) / len(cladeB_idxs)

    if cladeB_is_mut_fract >= min_wt_fract:
        print(f'Minor clade mutant-read fraction {cladeB_is_mut_fract:.2f} >= {min_wt_fract}; skipping runs test')
        return {}
    if len(cladeB_idxs) < min_minorclade_depth:
        print('Not enough reads in minor clade for cluster segregation analysis...')
        return {}
    if len(cladeA_idxs) < min_majorclade_depth:
        print('Not enough reads in major clade for cluster segregation analysis...')
        return {}

    result = runs_test(cladeA_is_mut)
    print(result)
    return result


###################################################################
###### Plotting                                               ######
###################################################################

def plot_dendrogram_with_matrix(original_matrix, linkage_matrix, cluster_ids, max_clusters=5, bar_var='1',
                                is_mut_list=(), save=True, savepath='./default', show=False, title=''):
    """Dendrogram (left), read x CpG pileup (purple = 1, green = 0, grey = N), per-CpG fraction of
    bar_var (top), and per-read call fraction coloured red for mutant reads (right).
    Saved as <savepath>_<percent mutant reads>.pdf."""
    is_mut_list = list(is_mut_list)
    if len(is_mut_list) == 0:
        print('No is_mut list provided, treating all reads as WT...(grey in hbar plot)')
        is_mut_list = [False] * len(original_matrix)
    else:
        print(f'"is_mut" counts for reads in matrix (True = mut read, False = ref read): {Counter(is_mut_list)}')
    wd, ht = 18, 8
    matrix_dendro_ht = 0.85
    dendro_wd = 0.15
    bar_ht = 1 - matrix_dendro_ht
    hbar_wd = 0.025
    matrix_wd = 1 - (dendro_wd + hbar_wd)

    # distance cut that gives max_clusters (for clade colouring)
    distances = linkage_matrix[:, 2]
    if len(distances) < max_clusters - 1:
        color_threshold = 0
    else:
        color_threshold = sorted(distances)[-max_clusters + 1]

    fig, ax = plt.subplots(figsize=(wd, ht))
    ax.remove()

    ## dendrogram
    ax_d = fig.add_axes([0, 0, dendro_wd, matrix_dendro_ht])
    dendro_data = sch.dendrogram(linkage_matrix, distance_sort=True, orientation='left', color_threshold=color_threshold)
    leaf_order = dendro_data['leaves']
    d_xticks = ax_d.get_xticks()
    ax_d.set_xticks(d_xticks[1:])
    ax_d.set_yticks([])
    for s in ('top', 'right', 'bottom', 'left'):
        ax_d.spines[s].set_visible(False)
    y0, y1 = ax_d.get_ylim()
    ax_d.set_ylim(-5, y1 + 5)
    ax_d.vlines(x=color_threshold, ymin=y0, ymax=y1, color='gray', linestyle='--')

    ## order matrix rows as in the dendrogram
    ordered_matrix = [original_matrix[i] for i in leaf_order]
    ordered_is_mut_list = [is_mut_list[i] for i in leaf_order]
    num_rows = len(ordered_matrix)
    num_cols = len(ordered_matrix[0])

    ## pileup
    ax_m = fig.add_axes([dendro_wd, 0.005, matrix_wd, matrix_dendro_ht - 0.01])
    mat_color_map = {1: 'purple', 0: 'green', '1': 'purple', '0': 'green', 'N': 'grey'}
    for row_idx, row in enumerate(ordered_matrix):
        for col_idx, cell in enumerate(row):
            ax_m.add_patch(plt.Rectangle((col_idx, row_idx), 1, 1, facecolor=mat_color_map[cell], edgecolor='grey'))
    ax_m.set_xlim(0, num_cols)
    ax_m.set_ylim(0, num_rows)
    ax_m.yaxis.tick_right()
    for s in ('top', 'right', 'bottom', 'left'):
        ax_m.spines[s].set_visible(False)

    ## per-CpG fraction of bar_var
    ax_b = fig.add_axes([dendro_wd, matrix_dendro_ht, matrix_wd, bar_ht])
    col_meth_fracts = [np.mean(col == bar_var) for col in np.array(ordered_matrix).T]
    ax_b.bar(np.arange(0, len(col_meth_fracts)), col_meth_fracts, width=1)
    ax_b.set_ylim(0, 1)
    ax_b.set_xticks([])
    ax_b.margins(x=0)
    for s in ('top', 'right', 'bottom', 'left'):
        ax_b.spines[s].set_visible(False)

    ## per-read call fraction, red = mutant read
    ax_h = fig.add_axes([matrix_wd + dendro_wd, 0.005, hbar_wd, matrix_dendro_ht - 0.01])
    row_var_fracts = [builtins.sum([1 for e in row if e != 'N']) / len(row) for row in np.array(ordered_matrix)]
    barh_colors = ['r' if is_mut else 'grey' for is_mut in ordered_is_mut_list]
    fract_muts = builtins.sum([1 for e in barh_colors if e == 'r']) / len(barh_colors)
    ax_h.barh(np.arange(0, len(row_var_fracts)), row_var_fracts, height=1, color=barh_colors, alpha=0.7)
    ax_h.set_xlim(0, 1)
    ax_h.set_yticks([])
    ax_h.margins(y=0)
    for s in ('top', 'right', 'bottom', 'left'):
        ax_h.spines[s].set_visible(False)

    ax_b.set_title(f'{title} (mat frac: {int(fract_muts*100)}%)', loc='left')

    final_savepath = None
    if save:
        print('Saving Dendrogram-Pileup...')
        final_savepath = f'{savepath}_{int(fract_muts*100)}.pdf'
        plt.savefig(final_savepath, bbox_inches='tight', transparent=True, dpi=100)
        print(f'Dendrogram-Pileup saved as:\n {final_savepath}')
    if show:
        plt.show()
    plt.close(fig)
    return list(cluster_ids), leaf_order, final_savepath


def save_obj(obj_to_save, dir='', filename='default'):
    if '.dill' not in filename:
        filename = f'{filename}.dill'
    path = filename if dir in filename else f'{dir}/{filename}'
    with open(path, 'wb') as f:
        dill.dump(obj_to_save, f)
    return f'{dir}/{filename}'


if __name__ == '__main__':
    main()
