# ## --- Script to process phased chr5 reads to PCDH barcodes  
# Barbara Walkowiak bw18 
# February 2026 
# Input: phased reads from phase_chr5.sh
# Output: phased read by position matrix 
# Output: comparison of methylation across each CpG where both haplotypes are called 

### --- Imports
import pysam
import pandas as pd
from pathlib import Path 
import matplotlib.pyplot as plt
import seaborn as sns
import argparse 

### --- Directories and paths
DATA_DIR=Path("/lustre/scratch125/cellgen/behjati/bw18/platinum_blood/phasing/haplotag")
FILES_DIR=Path("/lustre/scratch125/cellgen/behjati/bw18/platinum_blood/pcdh/files")
OUT_DIR=Path("/lustre/scratch125/cellgen/behjati/bw18/platinum_blood/pcdh/out")
RES_DIR=Path("/lustre/scratch125/cellgen/behjati/bw18/platinum_blood/pcdh/results")

CPGS=FILES_DIR / "cpg_coords_chr5_hg38.tsv"
GENOME=Path("/lustre/scratch124/casm/references/pipeline_ref/Homo_sapiens/GRCh38_full_analysis_set_plus_decoy_hla/genome.fa")

### --- Constant inputs ---  

# these can be easily modified or converted to arguments to this script
# I did not do that because I only had two regions of interest
chrom = "chr5"
constant_start = 140770415
constant_end = 141515433

meth_map = {'Z': 1, 'z': 0}
cpgs_expanded = set()

cpgs_chr5 = pd.read_csv(CPGS)
cpgs_chr5_list = cpgs_chr5["position"].tolist()
cpgs_chr5_list = set(cpgs_chr5_list)

for p in cpgs_chr5_list:
    cpgs_expanded.add(p)
    cpgs_expanded.add(p - 1)

### --- Functions
def process_read(read, cpgs_set, cpgs_expanded, meth_map):
    xm = read.get_tag("XM")
    haplotype_id = read.get_tag("HP") if read.has_tag("HP") else "unphased"

    read_cpgs = {}
    aligned_pairs = read.get_aligned_pairs(matches_only=True)
    
    for qpos, ref_pos in aligned_pairs:
        val = meth_map.get(xm[qpos])
        if val is None:
            continue

        if ref_pos not in cpgs_expanded:
            continue
        if ref_pos not in cpgs_set:
            ref_pos += 1

        if ref_pos in read_cpgs:
            read_cpgs[ref_pos] = (read_cpgs[ref_pos], val)
        else:
            read_cpgs[ref_pos] = val

    if not read_cpgs:
        return None

    positions = []
    meth_values = []

    for pos, calls in read_cpgs.items():
        if isinstance(calls, tuple):
            meth_values.append(0.5 if calls[0] != calls[1] else calls[0])
        else:
            meth_values.append(calls)
        positions.append(pos)

    read_id = read.query_name + ("/1" if read.is_read1 else "/2")
    return read_id, [(positions, meth_values, haplotype_id)]

def to_dataframe(reads_dict: dict):
    """convert dictionary with info for each read to dataframe"""
    
    reads_dt = pd.DataFrame(
        [
            (read, pos_i, meth_i, hap)
            for read, [(pos, meth, hap)] in reads_dict.items()
            for pos_i, meth_i in zip(pos, meth)
        ],
        columns=["read", "position", "meth", "haplotype"]
    )
    
    return reads_dt

def get_cgi_per_hap(
    reads_dt: pd.DataFrame
    ):
    """
    this function takes a read by position matrix with each read being haplotagged 
    calculates the mean methylation per CGI for each haplotype 
    returns a dataframe that can be used to plot a heatmap to display result 
    """
    
    cgi_per_hap = pd.DataFrame(reads_dt.groupby(["position", "haplotype"])["meth"].agg("mean")).reset_index()
    cgi_per_hap = pd.pivot_table(
       cgi_per_hap, values="meth", index=["haplotype"], columns=["position"]
    )
    cgi_per_hap = cgi_per_hap.dropna(axis=1, how='any')
    
    return cgi_per_hap  

def plot_cgi_per_hap(
    cgi_per_hap: pd.DataFrame,
    out_path: Path
    ):
    
    fig, ax = plt.subplots(figsize=(12,4))                        
    heatmap = sns.heatmap(cgi_per_hap, cmap="coolwarm")
    fig = heatmap.get_figure()
    fig.savefig(out_path) 

### --- Read the bam file into pysam
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process phased chr5 reads for a sample")
    parser.add_argument("sample", help="Name of sample to process, in the format: PD60826m_lo0001")

    args = parser.parse_args()
    sample=args.sample
    
    bam_path = DATA_DIR / f"{sample}.{chrom}.bismark.haplo.whatshap.bam" 
    # haplotype tagged bam, phased with a common set of SNPs
    out_path = OUT_DIR / f"{sample}.{chrom}.common_snps.phased_matrix.tsv" 
    # path to processed out matrix 
    heatmap_path = RES_DIR / f"{sample}.{chrom}.common_snps.cgi_per_haplotype.pdf" 
    # path to save heatmap 

    ### --- Read the bam file into pysam 
    bam = pysam.AlignmentFile(bam_path, "rb") 
   
    ### --- Create a read dictionary
    reads_dict = {}

    for read in bam.fetch(chrom, constant_start, constant_end):

        if read.is_unmapped or not read.has_tag("XM"):
            continue

        res = process_read(read, cpgs_chr5_list, cpgs_expanded, meth_map)

        if res is not None:
            read_id, data = res
            reads_dict[read_id] = data


    ### --- Process output and save                                
    reads_dt = to_dataframe(reads_dict)
    reads_dt["sample"]=sample

    reads_dt.to_csv(out_path, sep = '\t', index=False) 

    cgi_per_hap = get_cgi_per_hap(reads_dt)
    plot_cgi_per_hap(cgi_per_hap, heatmap_path)
