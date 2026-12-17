#!/bin/bash
#SBATCH --job-name=mut_epi_matrix
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
## #SBATCH --partition=<partition>
## #SBATCH --account=<account>
#
# run_mutant_epialleles_matrix_quant.sh
#
# C. Boniface, PhD; Oregon Health & Science University (OHSU) 2026; boniface@ohsu.edu
#
# For every region in a BED file, run one SLURM array task that:
#   1. extracts reads spanning the region midpoint from a haplotagged long-read BAM (samtools)
#   2. extracts per-read CpG modification calls over the region (modkit extract calls)
#   3. lists reads carrying a variant from VARIANT_VCF (jvarkit biostar322664)
#   4. lists read haplotypes from the HP tag (samtools)
#   5. runs mutant_epialleles_matrix_quant.py (matrix, imputation, clustering, quant table, plots, runs test);
#      reads with no sequence at the midpoint (inside a >= MIN_DEL bp deletion in their alignment) are excluded
#
# Submit by running with bash (not sbatch); the script submits itself as an array, one task per BED line:
#
#   BAM=path/to/haplotagged.bam BED=path/to/regions.bed REF=path/to/reference.fa \
#   VARIANT_VCF=path/to/variants.vcf OUTDIR=path/to/output \
#   bash run_mutant_epialleles_matrix_quant.sh
#
# BED: chrom <tab> start <tab> end <tab> info   (info = region label used in plots and the quant table)
#      contig names must match the BAM / FASTA (eg '5' vs 'chr5'); the target position is the region midpoint.
#
# Requirements: samtools, modkit, jvarkit (biostar322664) on PATH (or in MODKIT_ENV / TOOLS_ENV),
#               python with numpy, pandas, scipy, scikit-learn, matplotlib, pyfaidx, dill (PY_ENV).
#               The BAM must be indexed and haplotagged (HP tag, eg whatshap haplotag).
#
# Settings (environment variables; defaults in brackets):
#   BAM, BED, REF, VARIANT_VCF, OUTDIR      required inputs / output directory
#   SCRIPT_DIR        directory with mutant_epialleles_matrix_quant.py [directory of this script]
#   MIN_READ_COV      min fraction of matrix CpGs called per read [0.2]
#   MIN_CPG_COV       min fraction of reads with a call per CpG [0.6]
#   IMPUTE_METHOD     hamming | None [hamming]
#   MAX_CLUSTERS      clusters for the hierarchical-clustering cut [4]
#   CPG_RANGE         keep CpGs with methylation fraction in (min,max) [0.2-0.8]
#   FILTER_PERCENTILE modkit --filter-percentile [0.05]
#   MIN_DEL           deletion length (bp) at the midpoint that excludes a read [50]
#   REUSE_EXISTING    1 = skip steps 1-4 when their outputs already exist in OUTDIR [0]
#   MAX_PARALLEL      max array tasks running at once [100]
#   MODKIT_ENV, TOOLS_ENV, PY_ENV   optional conda envs for modkit / samtools+jvarkit / python

set -euo pipefail

BAM="${BAM:?set BAM}"
BED="${BED:?set BED}"
REF="${REF:?set REF}"
VARIANT_VCF="${VARIANT_VCF:?set VARIANT_VCF}"
OUTDIR="${OUTDIR:?set OUTDIR}"
SCRIPT_DIR="${SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
MIN_READ_COV="${MIN_READ_COV:-0.2}"
MIN_CPG_COV="${MIN_CPG_COV:-0.6}"
IMPUTE_METHOD="${IMPUTE_METHOD:-hamming}"
MAX_CLUSTERS="${MAX_CLUSTERS:-4}"
CPG_RANGE="${CPG_RANGE:-0.2-0.8}"
FILTER_PERCENTILE="${FILTER_PERCENTILE:-0.05}"
MIN_DEL="${MIN_DEL:-50}"
REUSE_EXISTING="${REUSE_EXISTING:-0}"
MAX_PARALLEL="${MAX_PARALLEL:-100}"
MODKIT_ENV="${MODKIT_ENV:-}"
TOOLS_ENV="${TOOLS_ENV:-}"
PY_ENV="${PY_ENV:-}"

REGIONS="$OUTDIR/logs/regions.tsv"

## ------------------------------------------------------------------ submit mode
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    mkdir -p "$OUTDIR/logs" "$OUTDIR/res" "$OUTDIR/bams"
    for f in "$BAM" "$BED" "$REF" "$VARIANT_VCF" "$SCRIPT_DIR/mutant_epialleles_matrix_quant.py"; do
        [ -e "$f" ] || { echo "Missing: $f"; exit 1; }
    done
    grep -vE '^(#|track|browser)|^\s*$' "$BED" > "$REGIONS"
    N=$(wc -l < "$REGIONS")
    [ "$N" -gt 0 ] || { echo "No regions in $BED"; exit 1; }
    echo "Submitting $N regions from $BED (max $MAX_PARALLEL at once); logs in $OUTDIR/logs"
    sbatch --array=1-"$N"%"$MAX_PARALLEL" --output="$OUTDIR/logs/%x_%A_%a.out" \
        --export=ALL,BAM="$BAM",BED="$BED",REF="$REF",VARIANT_VCF="$VARIANT_VCF",OUTDIR="$OUTDIR",SCRIPT_DIR="$SCRIPT_DIR",MIN_READ_COV="$MIN_READ_COV",MIN_CPG_COV="$MIN_CPG_COV",IMPUTE_METHOD="$IMPUTE_METHOD",MAX_CLUSTERS="$MAX_CLUSTERS",CPG_RANGE="$CPG_RANGE",FILTER_PERCENTILE="$FILTER_PERCENTILE",MIN_DEL="$MIN_DEL",REUSE_EXISTING="$REUSE_EXISTING",MODKIT_ENV="$MODKIT_ENV",TOOLS_ENV="$TOOLS_ENV",PY_ENV="$PY_ENV" \
        "$0"
    exit 0
fi

## ------------------------------------------------------------------ task mode
use_env() {   # activate a conda env if one is named
    [ -n "$1" ] || return 0
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$1"
}

THREADS="${SLURM_CPUS_PER_TASK:-1}"
IFS=$'\t' read -r CHROM START END INFO _ < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$REGIONS")
INFO="${INFO:-${CHROM}_${START}_${END}}"
POSITION=$(( START + (END - START) / 2 ))

BASE="$(basename "$BAM" .bam)_${CHROM}_${POSITION}"
SUB_BAM="$OUTDIR/bams/${BASE}.bam"
CALLS="$OUTDIR/res/${BASE}_reads_extract_calls_${FILTER_PERCENTILE}fp.tsv"
MUT_READS="$OUTDIR/res/${BASE}.mutant_readnames_only"
HAP_READS="$OUTDIR/res/${BASE}.hap_readnames"

echo "[$(date)] task $SLURM_ARRAY_TASK_ID: $INFO $CHROM:$START-$END (target $POSITION)"

if [ "$REUSE_EXISTING" = "1" ] && [ -s "$CALLS" ] && [ -e "$MUT_READS" ] && [ -e "$HAP_READS" ] && [ -e "$SUB_BAM.bai" ]; then
    echo "Reusing existing calls / read lists for $BASE"
else
    use_env "$TOOLS_ENV"
    echo "Extracting reads spanning $CHROM:$POSITION (samtools)..."
    samtools view -b -@ "$THREADS" "$BAM" "$CHROM:$POSITION" > "$SUB_BAM"
    samtools index "$SUB_BAM"

    echo "Listing reads carrying variants from $VARIANT_VCF (biostar322664)..."
    biostar322664 --no-mate --index --variant "$VARIANT_VCF" "$SUB_BAM" | awk '{print $1}' > "$MUT_READS"

    echo "Listing read haplotypes from the HP tag (samtools)..."
    samtools view -e '[HP]==1' "$SUB_BAM" | awk '{print $1"\tHP1"}' >  "$HAP_READS"
    samtools view -e '[HP]==2' "$SUB_BAM" | awk '{print $1"\tHP2"}' >> "$HAP_READS"
    [ -n "$TOOLS_ENV" ] && conda deactivate

    use_env "$MODKIT_ENV"
    echo "Extracting CpG calls over $CHROM:$START-$END (modkit)..."
    modkit extract calls \
        -i 1000000 \
        --filter-percentile "$FILTER_PERCENTILE" \
        -t "$THREADS" \
        --region "$CHROM:$START-$END" \
        --cpg \
        --reference "$REF" \
        --force \
        --log-filepath "$OUTDIR/logs/${BASE}.modkit_log" \
        "$SUB_BAM" "$CALLS"
    [ -n "$MODKIT_ENV" ] && conda deactivate

    echo "Trimming calls to $CHROM:$START-$END..."
    awk -v chr="$CHROM" -v start="$START" -v end="$END" \
        '($1=="read_id") || ($4==chr && $3>=start && $3<=end)' "$CALLS" > "$CALLS.tmp"
    mv "$CALLS.tmp" "$CALLS"
fi

use_env "$PY_ENV"
echo "Running matrix builder..."
python -u "$SCRIPT_DIR/mutant_epialleles_matrix_quant.py" \
    --outdir "$OUTDIR" \
    --modcalls "$CALLS" \
    --haplotyped_readnames "$HAP_READS" \
    --mutant_readnames "$MUT_READS" \
    --ref "$REF" \
    --bam "$SUB_BAM" \
    --mut_chrom "$CHROM" \
    --mut_position "$POSITION" \
    --info "$INFO" \
    --min_read_cov "$MIN_READ_COV" \
    --min_cpg_cov "$MIN_CPG_COV" \
    --impute_method "$IMPUTE_METHOD" \
    --max_clusters "$MAX_CLUSTERS" \
    --cpg_range "$CPG_RANGE" \
    --min_del "$MIN_DEL"

echo "[$(date)] done"
