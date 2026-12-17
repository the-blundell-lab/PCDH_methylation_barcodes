#!/usr/bin/env python3
"""
epiallele_builder v3.0 -- build epiallele objects directly from a Bismark BAM.

C. Boniface 2026, Oregon Health & Science University (OHSU), boniface@ohsu.edu

Script for building epiallele objects from bismark bam input (deduped and sorted)
Note: output filenaming code uses Blundell Lab UKCTOCS dataset sample/run encoding system. 
Please create input sample sheet and update filenaming code according to user needs.

One epiallele object per read pair with >= 1 CpG call in the region; the list is
saved with dill as
    <outdir>/<library_id>_<chrom>_<first CpG>_<last CpG>_<nametag>_epiallele_objects.dill
(same naming and object layout as beta_v2.x).

Methylation calls:
  * Calls come from the XM tag: Z = methylated (1), z = unmethylated (0).
  * Positions are + strand C coordinates (1-based). Calls on original-bottom
    alignments (XG:Z:GA) sit on the G of the CpG and are shifted -1.
  * Mate overlap (--overlap r1, default) follows the extractor's --no_overlap
    rule: read 1 is kept whole; read 2 is walked 5'->3' and stops at the first
    call reaching read 1's aligned end. --overlap mask instead keeps both mates
    and sets CpGs where they disagree to NaN.
  * Only reference CpGs (from --fasta) are kept; calls elsewhere (e.g. a SNP
    that creates a CpG) are dropped and counted in the log.
  * cpg_poses = every reference CpG from the pair's first to last called CpG,
    with np.nan in cpg_states where the pair has no call (e.g. the gap between
    mates). epistart / epistop = first / last called CpG on both strands;
    length = epistop - epistart + 1 (inclusive, as in beta_v2.x).
  * readstrand: '+' for original-top (XG:Z:CT), '-' for original-bottom (XG:Z:GA).

Changes from beta_v2.x (built from the CpG_context file)
  * beta_v2.x took epistart/epistop from the first/last line of each read in the
    extractor file, which is read 2's call nearest read 1, not the far end of the
    pair, so most read-2 calls (and the leftmost CpG of every '-' pair) were
    dropped, and pairs with only read 2 in the region got the wrong strand
    (all-NaN objects). v3.0 keeps every call. Calls retained in beta_v2.x files
    are a subset of v3.0 calls with identical states.

SNP genotyping (optional; --snps VCF or --call-snps)
  Each pair is genotyped at every heterozygous SNV it covers, strand-aware:
  on top-strand (CT) reads a reference-orientation C may read as C or T, on
  bottom-strand (GA) reads a G may read as G or A; if the two alleles can look
  identical on that read the call is 'na'. Base quality < --min-bq -> 'na';
  mates that disagree -> 'na'.
    obj.snps = {pos: 'ref' | 'alt' | 'oth' | 'na'} for every SNP the pair covers
    obj.hap  = 'H1' if all informative (ref/alt) calls are ref, 'H2' if all alt,
               'none' if there are no informative calls or they are mixed.
  Note: H1/H2 = ref/alt allele, not a phased haplotype. With >1 SNP in a region,
  'ref' at one SNP and 'ref' at another need not be on the same chromosome; use
  obj.snps to split reads at a single SNP.
  mut_read and snvs are left empty (False / {}).

Metadata (library_id, donor_id, timepoint, age, matched_ctrl) is looked up in
--sample-sheet: a tab-separated file with a header row and one row per library. The builder uses the
columns library_id (eg SLX-22877.E2, '.' not '_'; must match --library-id exactly once), donor_id,
timepoint (eg s4), age (years, float), and matched_ctrl (donor ID of the matched case/control). Extra
columns (eg sample_id) are ignored, and missing values can be written as NaN or left empty.

Example
  python epiallele_builder_v3.0.py \
      --bam sorted_SLX-22877.E2...deduplicated.bam --region chr5:140136000-140905000 \
      --fasta hg19.fa --sample-sheet ukctocs_sample_sheet.tsv --library-id SLX-22877.E2 \
      --nametag 261201 --call-snps --outdir epiallele_objects/
"""

import argparse
import collections
import math
import os
import re
import sys
import time

import dill
import numpy as np
import pandas as pd
import pysam

BUILDER_VERSION = 'v3.0'

## ----------------------------------------------------------------------------
## Define Epiallele Class
## ----------------------------------------------------------------------------
class epiallele:
    def __init__(self,
                 builder_version='unknown',
                 library_id='',      # str, sequencing library id (eg: "SLX-22810.A3")
                 donor_id='',        # str, donor ID (eg: 'C92_008')
                 timepoint='',       # str, time point (eg: 's10'); NaN if unknown
                 age=np.nan,         # float, age (years) at collection; NaN if unknown
                 matched_ctrl='',    # str, donor ID of the matched case/control donor (eg: 'CNTRL_161')
                 nametag='',         # str, user string embedded in the output filename
                 readname='',        # str, read name (BAM QNAME; Bismark keeps read 1's name incl. '_1:N:0:...')
                 chromosome='',      # str, chromosome without 'chr'
                 epistart=0,         # int, first called CpG (+ strand C position)
                 epistop=0,          # int, last called CpG (+ strand C position)
                 length=0,           # int, epistop - epistart + 1
                 readstrand='',      # str, '+' original top (XG:CT), '-' original bottom (XG:GA)
                 ref_genome='hg19',  # str, reference genome of cpg_poses
                 hap='none',         # str, 'H1' (ref allele), 'H2' (alt allele) or 'none'; see snps
                 mut_read=False,     # bool, read carries a somatic variant (not yet implemented)
                 snps=None,          # dict, {SNP pos: 'ref'|'alt'|'oth'|'na'}
                 snvs=None,          # dict, {somatic SNV pos: 'ref'|'alt'} (not yet implemented)
                 cpg_poses=None,     # list, reference CpGs from epistart to epistop (+ strand C positions)
                 cpg_states=None,    # list, 1 / 0 / np.nan for each CpG in cpg_poses
                 ):
        self.builder_version = str(builder_version)
        self.library_id = str(library_id)
        self.donor_id = str(donor_id)
        self.timepoint = timepoint if isinstance(timepoint, float) else str(timepoint)
        self.age = float(age)
        self.matched_ctrl = str(matched_ctrl)
        self.nametag = str(nametag)
        self.readname = str(readname)
        self.chromosome = str(chromosome).removeprefix('chr')
        self.epistart = int(epistart)
        self.epistop = int(epistop)
        self.length = int(length)
        self.readstrand = str(readstrand)
        self.ref_genome = str(ref_genome)
        self.hap = str(hap)
        self.mut_read = bool(mut_read)
        self.snps = {} if snps is None else snps
        self.snvs = {} if snvs is None else snvs
        self.cpg_poses = [] if cpg_poses is None else cpg_poses
        self.cpg_states = [] if cpg_states is None else cpg_states
        self.cpg_dict = {pos: state for pos, state in zip(self.cpg_poses, self.cpg_states)}


## ----------------------------------------------------------------------------
## Define general helper functions
## ----------------------------------------------------------------------------
def parse_region(region):
    m = re.fullmatch(r'([^:]+):([\d,]+)-([\d,]+)', region)
    if not m:
        sys.exit(f'Bad --region {region!r}; use chrom:start-end (1-based, inclusive)')
    return m.group(1), int(m.group(2).replace(',', '')), int(m.group(3).replace(',', ''))


def match_contig(name, contigs):
    """Return the contig in `contigs` matching `name` with or without 'chr'."""
    for c in (name, f'chr{name}', name.removeprefix('chr')):
        if c in contigs:
            return c
    sys.exit(f'Contig {name!r} not found (have e.g. {list(contigs)[:5]})')


def reference_cpgs(fasta, contig, start, end):
    """1-based + strand C positions of every CpG with its C in [start, end]."""
    seq = fasta.fetch(contig, start - 1, end + 1).upper()
    return [start + i for i in range(len(seq) - 1) if seq[i] == 'C' and seq[i + 1] == 'G']


def read_calls(read):
    """CpG calls of one alignment, 5'->3' in read order: [(1-based + strand C pos, 0/1)]."""
    xm = read.get_tag('XM')
    shift = -1 if read.get_tag('XG') == 'GA' else 0
    calls = [(r + 1 + shift, 1 if xm[q] == 'Z' else 0, r + 1)          # (C pos, state, raw ref pos)
             for q, r in read.get_aligned_pairs(matches_only=True) if xm[q] in 'Zz']
    return calls[::-1] if read.is_reverse else calls


def pair_calls(r1, r2, overlap):
    """Merge mate calls -> {C pos: 0/1/nan}. r1 or r2 may be None (mate not available)."""
    out = {}
    if r1 is not None:
        for p, s, _ in read_calls(r1):
            out[p] = s
    if r2 is None:
        return out
    if overlap == 'r1' and r1 is not None:
        # bismark_methylation_extractor --no_overlap: stop read 2 at read 1's aligned end
        if not r1.is_reverse:
            end1 = r1.reference_end              # 1-based rightmost base of read 1
            keep = lambda raw: raw > end1
        else:
            end1 = r1.reference_start + 1        # 1-based leftmost base of read 1
            keep = lambda raw: raw < end1
        for p, s, raw in read_calls(r2):
            if not keep(raw):
                break
            out.setdefault(p, s)
    else:
        for p, s, _ in read_calls(r2):
            if p in out and not (isinstance(out[p], float)) and out[p] != s:
                out[p] = np.nan
            else:
                out.setdefault(p, s)
    return out


## ----------------------------------------------------------------------------
## Functions for SNPs: load / call, and strand-aware per-pair genotyping
## ----------------------------------------------------------------------------
AMBIG = {'CT': ('C', 'T'), 'GA': ('G', 'A')}   # XG -> (true base, how it may also read)


def allele_match(base, allele, xg):
    """Can `base` on a read of conversion type `xg` be `allele`?"""
    true_b, conv_b = AMBIG[xg]
    return base == allele or (allele == true_b and base == conv_b)


def genotype_base(base, ref, alt, xg):
    m_ref, m_alt = allele_match(base, ref, xg), allele_match(base, alt, xg)
    if m_ref and m_alt:
        return 'na'
    if m_ref:
        return 'ref'
    if m_alt:
        return 'alt'
    return 'oth'


def load_vcf_snps(path, contig, lo, hi):
    """Heterozygous single-base SNVs from a VCF in [lo, hi] -> {pos: (ref, alt)}."""
    snps = {}
    vcf = pysam.VariantFile(path)
    sample = list(vcf.header.samples)[0] if vcf.header.samples else None
    want = contig.removeprefix('chr')
    try:                                   # bgzipped + indexed VCF
        vc = match_contig(contig, set(vcf.header.contigs))
        recs = vcf.fetch(vc, lo - 1, hi)
    except (ValueError, SystemExit):       # plain / unindexed VCF: scan it
        recs = (r for r in vcf if r.chrom.removeprefix('chr') == want and lo <= r.pos <= hi)
    for rec in recs:
        if rec.alts is None or len(rec.alts) != 1 or len(rec.ref) != 1 or len(rec.alts[0]) != 1:
            continue
        if sample is not None:
            gt = rec.samples[sample].get('GT')
            if gt is None or None in gt or len(set(gt)) != 2:
                continue
        snps[rec.pos] = (rec.ref.upper(), rec.alts[0].upper())
    return snps


def call_snps(bam, fasta, contig, fa_contig, lo, hi, min_depth, min_alt, af_lo, af_hi, min_bq, min_mapq):
    """Call heterozygous SNVs from the BAM, counting each allele pair only on reads
    where the two alleles look different (strand-aware). Returns ({pos: (ref, alt)}, table)."""
    idx = {b: i for i, b in enumerate('ACGT')}
    counts = {}
    for xg in ('CT', 'GA'):
        def cb(r, xg=xg):
            return (not (r.is_unmapped or r.is_secondary or r.is_supplementary or r.is_duplicate)
                    and r.mapping_quality >= min_mapq and r.has_tag('XG') and r.get_tag('XG') == xg)
        counts[xg] = np.array(bam.count_coverage(contig, lo - 1, hi, quality_threshold=min_bq,
                                                 read_callback=cb))      # 4 x L
    seq = fasta.fetch(fa_contig, lo - 1, hi).upper()
    snps, rows = {}, []
    for i, ref in enumerate(seq):
        if ref not in idx:
            continue
        best = None
        for alt in 'ACGT':
            if alt == ref:
                continue
            n_ref = n_alt = 0
            for xg, (true_b, conv_b) in AMBIG.items():
                if {ref, alt} == {true_b, conv_b}:
                    continue                      # alleles indistinguishable on these reads
                c = counts[xg][:, i]
                n_ref += c[idx[ref]] + (c[idx[conv_b]] if ref == true_b else 0)
                n_alt += c[idx[alt]] + (c[idx[conv_b]] if alt == true_b else 0)
            depth = n_ref + n_alt
            if depth >= min_depth and n_alt >= min_alt and af_lo <= n_alt / depth <= af_hi:
                if best is None or n_alt > best[2]:
                    best = (alt, n_ref, n_alt)
        if best:
            pos = lo + i
            snps[pos] = (ref, best[0])
            rows.append(dict(chrom=contig, pos=pos, ref=ref, alt=best[0], n_ref=int(best[1]),
                             n_alt=int(best[2]), alt_frac=round(best[2] / (best[1] + best[2]), 3)))
    return snps, pd.DataFrame(rows)


def read_snp_calls(read, snp_items, min_bq):
    """{pos: call} for SNPs (sorted [(pos, (ref, alt))]) inside this alignment."""
    if not snp_items:
        return {}
    xg = read.get_tag('XG')
    s, e = read.reference_start + 1, read.reference_end
    pos2q = None
    out = {}
    for pos, (ref, alt) in snp_items:
        if pos < s or pos > e:
            continue
        if pos2q is None:
            pos2q = {r + 1: q for q, r in read.get_aligned_pairs(matches_only=True)}
        q = pos2q.get(pos)
        if q is None or read.query_qualities[q] < min_bq:
            out[pos] = 'na'
            continue
        out[pos] = genotype_base(read.query_sequence[q].upper(), ref, alt, xg)
    return out


def merge_snp_calls(a, b):
    out = dict(a)
    for p, c in b.items():
        if p not in out or out[p] == 'na':
            out[p] = c
        elif c != 'na' and c != out[p]:
            out[p] = 'na'                          # mates disagree
    return out


def hap_from_snps(snps):
    inf = {c for c in snps.values() if c in ('ref', 'alt')}
    if inf == {'ref'}:
        return 'H1'
    if inf == {'alt'}:
        return 'H2'
    return 'none'


## ----------------------------------------------------------------------------
## Function to get read pairs
## ----------------------------------------------------------------------------
def iter_pairs(bam, contig, lo, hi, min_mapq):
    """Yield (name, read1, read2) for primary alignments in [lo, hi]; a mate that is
    filtered or outside the fetched span is None."""
    pending = {}
    for r in bam.fetch(contig, lo - 1, hi):
        if r.is_unmapped or r.is_secondary or r.is_supplementary or r.is_duplicate:
            continue
        if r.mapping_quality < min_mapq or not r.has_tag('XM'):
            continue
        d = pending.setdefault(r.query_name, [None, None])
        d[0 if (r.is_read1 or not r.is_paired) else 1] = r
        if r.is_paired and d[0] is not None and d[1] is not None:
            del pending[r.query_name]
            yield r.query_name, d[0], d[1]
    for name, (r1, r2) in pending.items():
        yield name, r1, r2


## ----------------------------------------------------------------------------
## Epiallele builder function
## ----------------------------------------------------------------------------
def build(args):
    t0 = time.perf_counter()
    region_chrom, start, end = parse_region(args.region)
    bam = pysam.AlignmentFile(args.bam)
    fasta = pysam.FastaFile(args.fasta)
    contig = match_contig(region_chrom, set(bam.references))
    fa_contig = match_contig(region_chrom, set(fasta.references))
    lo, hi = max(1, start - args.flank), end + args.flank

    # metadata
    meta = dict(
        library_id=args.library_id, # str, sequencing library id (eg: "SLX-22810.A3")
        donor_id='', # str, donor ID (eg: 'C92_008')
        timepoint=np.nan, # str, time point (eg: 's10')
        age=np.nan, #float, age (in years) at time of collection
        matched_ctrl='' # str, sequencing library id of matched control
        )
    if args.sample_sheet:
        ss = pd.read_csv(args.sample_sheet, sep='\t', dtype=str)
        key = args.library_id.replace('_', '.')
        hit = ss[ss.library_id == key]
        if len(hit) != 1:
            sys.exit(f'library {key!r}: {len(hit)} rows in {args.sample_sheet}')
        h = hit.iloc[0]
        meta.update(library_id=key, donor_id=h.donor_id,
                    timepoint=np.nan if pd.isna(h.timepoint) or h.timepoint == 'NaN' else h.timepoint,
                    age=float(h.age), matched_ctrl='' if pd.isna(h.matched_ctrl) else h.matched_ctrl)
    print(f'{meta["library_id"]}  donor={meta["donor_id"]}  tp={meta["timepoint"]}  age={meta["age"]}  '
          f'matched={meta["matched_ctrl"]}')

    # SNPs
    snps = {}
    if args.snps:
        snps = load_vcf_snps(args.snps, region_chrom, lo, hi)
        print(f'{len(snps)} het SNVs loaded from {args.snps} in {contig}:{lo}-{hi}')
    elif args.call_snps:
        snps, tab = call_snps(bam, fasta, contig, fa_contig, lo, hi, args.snp_min_depth, args.snp_min_alt,
                              args.snp_af[0], args.snp_af[1], args.min_bq, args.min_mapq)
        print(f'{len(snps)} het SNVs called from the BAM in {contig}:{lo}-{hi}')
        if len(tab) and args.save:
            os.makedirs(args.outdir, exist_ok=True)
            p = os.path.join(args.outdir, f'{meta["library_id"]}_{contig}_{start}_{end}_{args.nametag}_snps.tsv')
            tab.to_csv(p, sep='\t', index=False)
            print(f'SNP table: {p}')
    snp_items = sorted(snps.items())

    # reference CpGs for the region (CpG columns stay inside the region)
    ref_cpgs = reference_cpgs(fasta, fa_contig, start, end)
    ref_set = set(ref_cpgs)
    print(f'{len(ref_cpgs)} reference CpGs in {contig}:{start}-{end}')

    objs, stats = [], collections.Counter()
    for name, r1, r2 in iter_pairs(bam, contig, lo, hi, args.min_mapq):
        stats['pairs' if (r1 is not None and r2 is not None) else 'lone_mates'] += 1
        calls = pair_calls(r1, r2, args.overlap)
        in_region = {p: s for p, s in calls.items() if start <= p <= end}
        off_ref = [p for p in in_region if p not in ref_set]
        stats['non_ref_cpg_calls'] += len(off_ref)
        called = {p: s for p, s in in_region.items() if p in ref_set and not
                  (isinstance(s, float) and math.isnan(s))}
        if not called:
            stats['no_calls_in_region'] += 1
            continue
        es, ee = min(called), max(called)
        i0, i1 = np.searchsorted(ref_cpgs, es), np.searchsorted(ref_cpgs, ee, side='right')
        poses = ref_cpgs[i0:i1]
        states = [in_region.get(p, np.nan) for p in poses]
        anchor = r1 if r1 is not None else r2
        strand = '-' if anchor.get_tag('XG') == 'GA' else '+'
        snp_calls = {}
        for r in (r1, r2):
            if r is not None:
                snp_calls = merge_snp_calls(snp_calls, read_snp_calls(r, snp_items, args.min_bq))
        objs.append(epiallele(
            builder_version=BUILDER_VERSION, 
            nametag=args.nametag, # str, user specified string that is embeded into epiallele objects filename
            ref_genome=args.ref_genome, # str, reference genome of cpg positions in cpg_poses attribute (eg, hg19, hg38, etc) 
            readname=name, # str, read name from bam, (eg: 'A00489:1689:HNHMGDSX5:3:1101:3369:15875')
            chromosome=contig, 
            epistart=es, 
            epistop=ee, 
            length=ee - es + 1,
            readstrand=strand, 
            hap=hap_from_snps(snp_calls), # see script header for explaination
            mut_read=False, # Bool, optional, does the read contain somatic mutation (requires tsv with readname -> True/False lookup file)
            snps=snp_calls, # germline snps called and covered by read pair
            snvs={}, # list of somatic snvs covered in read, optional (future-proofing)
            cpg_poses=list(poses),  # list, list of CpG positions covered by read pair in positive orientation, (eg: [140202835, 140202846, 140202849, 140202857, 140202861, 140202865, 140202871, 140202878])
            cpg_states=states, # list, list of CpG states for CpGs covered by read, ie, in cpg_locs (eg: [1,0,0,1,0,0,np.nan,1])
            **meta
            ))
        stats['objects'] += 1
        stats['calls'] += len(called)
        if len(objs) >= args.max_reads:
            break

    hap = collections.Counter(o.hap for o in objs)
    print(f'{stats["objects"]} epialleles ({stats["calls"]} CpG calls) from {stats["pairs"]} pairs + '
          f'{stats["lone_mates"]} lone mates; {stats["no_calls_in_region"]} without calls in region; '
          f'{stats["non_ref_cpg_calls"]} calls at non-reference CpGs dropped')
    if snp_items:
        print(f'hap: H1 {hap["H1"]}  H2 {hap["H2"]}  none {hap["none"]}')
    if not objs:
        print('No epiallele objects created.')
        return objs, None
    fname = (f'{meta["library_id"]}_{contig}_{min(o.epistart for o in objs)}_'
             f'{max(o.epistop for o in objs)}_{args.nametag}_epiallele_objects.dill')
    out = None
    if args.save:
        os.makedirs(args.outdir, exist_ok=True)
        out = os.path.join(args.outdir, fname)
        with open(out, 'wb') as f:
            dill.dump(objs, f)
        print(f'Saved {out}')
    print(f'Done in {time.perf_counter() - t0:.1f} s')
    return objs, out


## ----------------------------------------------------------------------------
## Main
## ----------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bam', required=True, help='coordinate-sorted, indexed, deduplicated Bismark BAM')
    ap.add_argument('--region', required=True, help='chrom:start-end (1-based inclusive); CpGs kept in here')
    ap.add_argument('--fasta', required=True, help='indexed reference FASTA (same build as the BAM)')
    ap.add_argument('--library-id', required=True, help='eg SLX-22877.E2 (or SLX-22877_E2)')
    ap.add_argument('--sample-sheet', help='TSV from make_sample_sheet.py (metadata lookup)')
    ap.add_argument('--nametag', default=time.strftime('%y%m%d'), help='string for filename (default yymmdd)')
    ap.add_argument('--ref-genome', default='hg19')
    ap.add_argument('--outdir', default='./')
    ap.add_argument('--overlap', choices=['r1', 'mask'], default='r1',
                    help="mate overlap: 'r1' = extractor --no_overlap (read 1 wins, default); "
                         "'mask' = NaN where mates disagree")
    ap.add_argument('--min-mapq', type=int, default=0, help='default 0 (extractor applies no filter)')
    ap.add_argument('--flank', type=int, default=1000,
                    help='bp beyond the region to fetch mates and SNPs (CpGs stay in region); default 1000')
    snp = ap.add_mutually_exclusive_group()
    snp.add_argument('--snps', help='VCF of the sample/donor; heterozygous single-base SNVs are used')
    snp.add_argument('--call-snps', action='store_true', help='call het SNVs from this BAM (strand-aware)')
    ap.add_argument('--min-bq', type=int, default=20, help='min base quality for SNP calls (default 20)')
    ap.add_argument('--snp-min-depth', type=int, default=20)
    ap.add_argument('--snp-min-alt', type=int, default=5)
    ap.add_argument('--snp-af', type=float, nargs=2, default=(0.3, 0.7))
    ap.add_argument('--max-reads', type=int, default=10**9)
    ap.add_argument('--no-save', dest='save', action='store_false')
    return build(ap.parse_args(argv))


if __name__ == '__main__':
    main()