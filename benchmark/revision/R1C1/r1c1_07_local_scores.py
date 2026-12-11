#!/usr/bin/env python3
"""Coordinate-keyed scores from the local dbNSFP 4.8a files"""
import io, re, shutil, subprocess, pandas as pd
from pathlib import Path
B = Path.home() / 'p53_family_analysis/benchmark'
OUT = B / 'revision/R1C1'
Z = Path.home() / 'VariantBenchPy/data/dbnsfp48a'
sh = lambda c: subprocess.run(c, shell=True, executable='/bin/bash', capture_output=True, text=True).stdout
norm = lambda s: re.sub('[^a-z0-9]', '', s.lower())
K4 = ['c', 'pos', 'ref', 'alt']
co = pd.read_csv(OUT / 'variant_coords_grch38.csv', dtype={'Chromosome': str})
snv = co[co.is_snv].copy()
snv['c'] = snv.Chromosome.str.replace('^chr', '', regex=True)
snv['pos'] = snv.PositionVCF.astype(int)
snv = snv.rename(columns={'ReferenceAlleleVCF': 'ref', 'AlternateAlleleVCF': 'alt'})
chroms = sorted(snv.c.unique(), key=lambda x: (len(x), x))
files = [Z / f'dbNSFP4.8a_variant.chr{c}.gz' for c in chroms]
assert all((f.exists() for f in files))
hdr = sh(f"zcat '{files[0]}' | head -1").rstrip('\n').split('\t')
H = {norm(c): c for c in hdr}
keys = OUT / 'local48a_keys.tsv'
k = snv[K4].drop_duplicates()
keys.write_text('\n'.join(k.c + '\t' + k.pos.astype(str) + '\t' + k.ref + '\t' + k.alt) + '\n')
fl = ' '.join((f"'{f}'" for f in files))
print('scanning local dbNSFP 4.8a ...', flush=True)
raw = sh(f"awk -F'\\t' 'NR==FNR{{K[$1 FS $2 FS $3 FS $4];next}} ($1 FS $2 FS $3 FS $4) in K' '{keys}' <(zcat {fl})")
WANT = {'alphamissense': 'alphamissenserankscore', 'bayesdel_add_af': 'bayesdeladdafrankscore', 'bayesdel_no_af': 'bayesdelnoafrankscore', 'clinpred': 'clinpredrankscore', 'deogen2': 'deogen2rankscore', 'esm1b': 'esm1brankscore', 'eve': 'everankscore', 'fathmm': 'fathmmconvertedrankscore', 'gmvp': 'gmvprankscore', 'list_s2': 'lists2rankscore', 'm_cap': 'mcaprankscore', 'metalr': 'metalrrankscore', 'metarnn': 'metarnnrankscore', 'metasvm': 'metasvmrankscore', 'mpc': 'mpcrankscore', 'mutationassessor': 'mutationassessorrankscore', 'mutformer': 'mutformerrankscore', 'mutpred': 'mutpredrankscore', 'mvp': 'mvprankscore', 'phactboost': 'phactboostrankscore', 'polyphen2_hdiv': 'polyphen2hdivrankscore', 'primateai': 'primateairankscore', 'provean': 'proveanconvertedrankscore', 'revel': 'revelrankscore', 'sift': 'siftconvertedrankscore', 'sift4g': 'sift4gconvertedrankscore', 'varity_er': 'varityerrankscore', 'varity_r': 'varityrrankscore', 'vest4': 'vest4rankscore', 'cadd': 'caddrawrankscore', 'cadd_phred': 'caddphred'}
cm = {k: H[v] for k, v in WANT.items() if v in H}
assert len(cm) == len(WANT), set(WANT) - set(cm)
D = pd.read_csv(io.StringIO(raw), sep='\t', header=None, names=hdr, usecols=hdr[:4] + list(cm.values()), dtype=str)
D = D.rename(columns=dict(zip(hdr[:4], K4)))
D['pos'] = D.pos.astype(int)
for k, col in cm.items():
    e = D[col].fillna('.').str.split(';').explode()
    D[k] = pd.to_numeric(e, errors='coerce').groupby(level=0).max()
D = D.groupby(K4, as_index=False)[list(cm)].max()
D['in_dbnsfp'] = True
S = snv.merge(D, on=K4, how='left')
S['in_dbnsfp'] = S.in_dbnsfp.eq(True)
L = S.groupby('variant_id').agg({**{k: 'max' for k in cm}, 'in_dbnsfp': 'any'})
L.to_csv(OUT / 'scores_local48a.csv')
V = pd.read_csv(OUT / 'scores_rescored_grch38.csv').set_index('variant_id')
bk = OUT / 'scores_rescored_grch38_myvariant.csv'
if not bk.exists():
    shutil.copy(OUT / 'scores_rescored_grch38.csv', bk)
L = L.reindex(V.index)
for k in cm:
    before = int(V[k].notna().sum()) if k in V else 0
    V[k] = L[k]
    print(f'  {k:16s} {before:5d} -> {int(V[k].notna().sum()):5d}')
V['in_dbnsfp'] = L.in_dbnsfp.fillna(False)
V.reset_index().to_csv(OUT / 'scores_rescored_grch38.csv', index=False)
print('WROTE scores_rescored_grch38.csv (local dbNSFP 4.8a); MyVariant version kept as', bk.name)
