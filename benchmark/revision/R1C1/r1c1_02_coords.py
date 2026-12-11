#!/usr/bin/env python3
"""Map benchmark variants to GRCh38 coordinates using ClinVar"""
import re, numpy as np, pandas as pd
from pathlib import Path
B = Path.home() / 'p53_family_analysis/benchmark'
OUT = B / 'revision/R1C1'
VS = B / 'data/clinvar/variant_summary.txt.gz'
m = pd.read_csv(B / 'results/master_scores.csv', low_memory=False, usecols=['target_gene', 'variant_id', 'position', 'wt_aa', 'mut_aa', 'label', 'clinvar_variation_id'])
m['position'] = m.position.astype(int)
m['variant_id'] = m.target_gene + ':' + m.variant_id.astype(str)
m['vid'] = pd.to_numeric(m.clinvar_variation_id, errors='coerce').astype('Int64').astype(str)
genes = sorted(m.target_gene.unique())
gene_re = '(?:^|;)(?:' + '|'.join(map(re.escape, genes)) + ')(?:;|$)'
ids = set(m.vid[m.vid != '<NA>'])
cols = ['Type', 'Name', 'GeneSymbol', 'Assembly', 'Chromosome', 'VariationID', 'PositionVCF', 'ReferenceAlleleVCF', 'AlternateAlleleVCF']
keep = []
for ch in pd.read_csv(VS, sep='\t', usecols=cols, dtype=str, chunksize=500000):
    ch = ch[ch.Assembly == 'GRCh38']
    keep.append(ch[ch.GeneSymbol.fillna('').str.contains(gene_re) | ch.VariationID.isin(ids)])
vs = pd.concat(keep, ignore_index=True)
print('GRCh38 ClinVar rows kept:', len(vs))
AA = dict(Ala='A', Arg='R', Asn='N', Asp='D', Cys='C', Gln='Q', Glu='E', Gly='G', His='H', Ile='I', Leu='L', Lys='K', Met='M', Phe='F', Pro='P', Ser='S', Thr='T', Trp='W', Tyr='Y', Val='V')
pc = vs.Name.str.extract('\\(p\\.([A-Z][a-z]{2})(\\d+)([A-Z][a-z]{2})\\)')
vs['wt'] = pc[0].map(AA)
vs['ppos'] = pd.to_numeric(pc[1], errors='coerce')
vs['mt'] = pc[2].map(AA)
vs['tx'] = vs.Name.str.extract('^(N[MR]_\\d+\\.\\d+)')[0]
vs['gene'] = vs.Name.str.extract('^N[MR]_\\d+\\.\\d+\\(([^)]+)\\)')[0]
acgt = list('ACGT')
vs['is_snv'] = vs.ReferenceAlleleVCF.isin(acgt) & vs.AlternateAlleleVCF.isin(acgt)
p = vs.dropna(subset=['wt', 'ppos', 'mt']).copy()
p['ppos'] = p.ppos.astype(int)
a = m.merge(p, left_on=['target_gene', 'position', 'wt_aa', 'mut_aa'], right_on=['gene', 'ppos', 'wt', 'mt'], how='inner')
a['match'] = 'protein_change'
miss = m[~m.variant_id.isin(a.variant_id)]
b = miss.merge(vs, left_on='vid', right_on='VariationID', how='inner')
b['match'] = 'variation_id'
hits = pd.concat([a, b], ignore_index=True)
hits['is_primary'] = hits.VariationID == hits.vid
hits = hits.drop_duplicates(['variant_id', 'Chromosome', 'PositionVCF', 'ReferenceAlleleVCF', 'AlternateAlleleVCF'])
keepc = ['variant_id', 'target_gene', 'position', 'wt_aa', 'mut_aa', 'label', 'VariationID', 'is_primary', 'match', 'tx', 'Chromosome', 'PositionVCF', 'ReferenceAlleleVCF', 'AlternateAlleleVCF', 'is_snv', 'Type', 'Name']
hits[keepc].to_csv(OUT / 'variant_coords_grch38.csv', index=False)
per = hits.groupby('variant_id').agg(n_records=('VariationID', 'nunique'), n_snv=('is_snv', 'sum'), primary_found=('is_primary', 'any'))
s = m.merge(per, on='variant_id', how='left')
s[['n_records', 'n_snv']] = s[['n_records', 'n_snv']].fillna(0).astype(int)
s['primary_found'] = s.primary_found.fillna(False).astype(bool)
s['coord_status'] = np.select([s.n_snv > 0, s.n_records > 0], ['snv', 'non_snv_only'], 'not_found')
s.to_csv(OUT / 'variant_coord_status.csv', index=False)
t = s.groupby('target_gene').agg(n=('variant_id', 'size'), snv=('coord_status', lambda x: (x == 'snv').sum()), non_snv_only=('coord_status', lambda x: (x == 'non_snv_only').sum()), not_found=('coord_status', lambda x: (x == 'not_found').sum()), multi_snv=('n_snv', lambda x: (x > 1).sum()), primary_pct=('primary_found', lambda x: round(100 * x.mean(), 1)))
t['chrom'] = hits.groupby('target_gene').Chromosome.agg(lambda x: ','.join(sorted(set(x.dropna()))))
print(t.to_string())
print('\nTOTAL:', s.coord_status.value_counts().to_dict())
print('\nWT1 transcripts used by ClinVar:', hits[hits.target_gene == 'WT1'].tx.value_counts().head(3).to_dict())
