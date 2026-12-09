"""Pairwise nucleotide identity of the eight HPV genomes in the hybrid reference.

Proper viral-genome reporting: global pairwise alignment (Needleman-Wunsch,
EMBOSS needle scoring: match +5, mismatch -4, gap open -10, gap extend -0.5)
of each genome pair, with identity = identical columns / alignment length
(the EMBOSS "Identity" definition, gaps in the denominator). All eight
GenBank genomes are numbered from the conventional origin (E6 starts at
102-110 nt in every one), so the linear sequences are directly comparable.

Two measures per pair, both saved:
  genome_identity  whole genome
  L1_identity      the L1 ORF (exon span from assets/hpv_genes.gtf), the
                   region papillomavirus taxonomy uses to define a type
                   (>10 % divergence in L1 = a different type)

Inputs : $HNSCOPE_INPUTS_DIR/code_inputs/figure_inputs/hpv_genomes.fa (the eight chrHPV* contigs of the hybrid
         reference, one sequence per line), assets/hpv_genes.gtf
Output : $HNSCOPE_CACHE_DIR/hpv_pairwise_identity.csv
Run    : python figures/compute_hpv_identity.py   (~1 min)
"""
import sys
from itertools import combinations
from pathlib import Path
import pandas as pd
from Bio import SeqIO
from Bio.Align import PairwiseAligner

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import hnscope_style as S

CACHE = S.cache_dir()


seqs = {r.id.replace("chr", ""): str(r.seq).upper()
        for r in SeqIO.parse(S.input_file("code_inputs/figure_inputs/hpv_genomes.fa"), "fasta")}

L1 = {}
for line in open(ROOT / "assets/hpv_genes.gtf"):
    f = line.rstrip("\n").split("\t")
    if len(f) < 9 or not f[0].startswith("chrHPV") or f[2] != "exon" or 'gene_name "L1"' not in f[8]:
        continue
    L1[f[0].replace("chr", "")] = (int(f[3]), int(f[4]))
assert set(L1) == set(seqs), (set(L1) ^ set(seqs))

al = PairwiseAligner(mode="global", match_score=5, mismatch_score=-4,
                     open_gap_score=-10, extend_gap_score=-0.5)


def identity(a, b):
    aln = al.align(a, b)[0]
    c = aln.counts()                       # identities, mismatches, gaps
    n = c.identities + c.mismatches + c.gaps
    return c.identities / n, n, c.identities, c.gaps


rows = []
for x, y in combinations(sorted(seqs), 2):
    gi, gn, gid, ggap = identity(seqs[x], seqs[y])
    li, ln, lid, lgap = identity(seqs[x][L1[x][0] - 1:L1[x][1]], seqs[y][L1[y][0] - 1:L1[y][1]])
    rows.append(dict(a=x, b=y, genome_identity=gi, genome_aln_len=gn, genome_identical=gid, genome_gaps=ggap,
                     L1_identity=li, L1_aln_len=ln, L1_identical=lid, L1_gaps=lgap,
                     len_a=len(seqs[x]), len_b=len(seqs[y]), L1_len_a=L1[x][1] - L1[x][0] + 1, L1_len_b=L1[y][1] - L1[y][0] + 1))
    print(f"{x}-{y}: genome {gi*100:.1f} %  L1 {li*100:.1f} %", flush=True)
out = pd.DataFrame(rows)
out.to_csv(CACHE / "hpv_pairwise_identity.csv", index=False)
print("wrote", CACHE / "hpv_pairwise_identity.csv")
