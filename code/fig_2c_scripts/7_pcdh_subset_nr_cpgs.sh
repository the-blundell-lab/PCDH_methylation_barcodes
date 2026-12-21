#!/bin/bash

source /software/cellgen/team274/miniconda3/envs/emseq_bw18/bin/activate

SCRIPT_PATH="7_pcdh_subset_nr_cpgs.py"
JOBS_FILE="../../data/files_for_blood_phylogeny/sim_nr_cpgs/simulations_subsets_cpgs.tsv"

for i in {1..29}; do
    NR_CPGS=$(sed -n "${i}p" "$JOBS_FILE" | awk '{print $1}')

    echo "[$i/29] Simulation subsetting to # contiguous CpGs: $NR_CPGS"

    python3 "$SCRIPT_PATH" "$NR_CPGS" || echo "Task $i failed (NR_CPGS=$NR_CPGS)" >&2
done

# to run:
# bash 7_pcdh_subset_nr_cpgs.sh