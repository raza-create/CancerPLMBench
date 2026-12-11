#!/usr/bin/env python3
"""Compare local dbNSFP 4.8a scores with MyVariant.info"""
import io, re, subprocess, numpy as np, pandas as pd
from pathlib import Path
B = Path.home() / 'p53_family_analysis/benchmark'
OUT = B / 'revision/R1C1'
Z = Path.home() / 'VariantBenchPy/data/dbnsfp48a'
ZIP = Z / 'dbNSFP4.8a.zip'
sh = lambda c: subprocess.run(c, shell=True, executable='/bin/bash', capture_output=True, text=True).stdout
norm = lambda s: re.sub('[^a-z0-9]', '', s.lower())
K4 = ['c', 'pos', 'ref', 'alt']
print(sh(f"unzip -l '{ZIP}' | head -45"))
co = pd.read_csv(OUT / 'variant_coords_grch38.csv', dtype={'Chromosome': str})
snv = co[co.is_snv].copy()
snv['c'] = snv.Chromosome.str.replace('^chr', '', regex=True)
snv['pos'] = snv.PositionVCF.astype(int)
snv = snv.rename(columns={'ReferenceAlleleVCF': 'ref', 'AlternateAlleleVCF': 'alt'})
chroms = sorted(snv.c.unique(), key=lambda x: (len(x), x))
print('chromosomes:', chroms)
sh(f"cd '{Z}' && unzip -o -j -q '{ZIP}' '*readme*' " + ' '.join((f"'*variant.chr{c}.gz'" for c in chroms)))
files = [next(Z.glob(f'*variant.chr{c}.gz')) for c in chroms]
rd = next(Z.glob('*readme*'), None)
if rd:
    print('README version lines:\n' + sh(f"grep -n -i -E 'CADD|AlphaMissense|EVE_' '{rd}' | head -12"))
hdr = sh(f"zcat '{files[0]}' | head -1").rstrip('\n').split('\t')
H = {norm(c): c for c in hdr}
keys = OUT / 'local48a_keys.tsv'
k = snv[K4].drop_duplicates()
keys.write_text('\n'.join(k.c + '\t' + k.pos.astype(str) + '\t' + k.ref + '\t' + k.alt) + '\n')
fl = ' '.join((f"'{f}'" for f in files))
raw = sh(f"awk -F'\\t' 'NR==FNR{{K[$1 FS $2 FS $3 FS $4];next}} ($1 FS $2 FS $3 FS $4) in K' '{keys}' <(zcat {fl})")
V = pd.read_csv(OUT / 'scores_rescored_grch38.csv').set_index('variant_id')
WANT = {'alphamissense': 'alphamissenserankscore', 'bayesdel_add_af': 'bayesdeladdafrankscore', 'bayesdel_no_af': 'bayesdelnoafrankscore', 'clinpred': 'clinpredrankscore', 'deogen2': 'deogen2rankscore', 'esm1b': 'esm1brankscore', 'eve': 'everankscore', 'fathmm': 'fathmmconvertedrankscore', 'gmvp': 'gmvprankscore', 'list_s2': 'lists2rankscore', 'm_cap': 'mcaprankscore', 'metalr': 'metalrrankscore', 'metarnn': 'metarnnrankscore', 'metasvm': 'metasvmrankscore', 'mpc': 'mpcrankscore', 'mutationassessor': 'mutationassessorrankscore', 'mutformer': 'mutformerrankscore', 'mutpred': 'mutpredrankscore', 'mvp': 'mvprankscore', 'phactboost': 'phactboostrankscore', 'polyphen2_hdiv': 'polyphen2hdivrankscore', 'primateai': 'primateairankscore', 'provean': 'proveanconvertedrankscore', 'revel': 'revelrankscore', 'sift': 'siftconvertedrankscore', 'sift4g': 'sift4gconvertedrankscore', 'varity_er': 'varityerrankscore', 'varity_r': 'varityrrankscore', 'vest4': 'vest4rankscore', 'cadd': 'caddrawrankscore', 'cadd_phred': 'caddphred'}
cm = {k: H[v] for k, v in WANT.items() if v in H}
print(f'local rows matched: {raw.count(chr(10))} | predictors found in local header: {len(cm)}/{len(WANT)}', [k for k in WANT if k not in cm])
D = pd.read_csv(io.StringIO(raw), sep='\t', header=None, names=hdr, usecols=hdr[:4] + list(cm.values()), dtype=str)
D = D.rename(columns=dict(zip(hdr[:4], K4)))
D['pos'] = D.pos.astype(int)
for k, col in cm.items():
    e = D[col].fillna('.').str.split(';').explode()
    D[k] = pd.to_numeric(e, errors='coerce').groupby(level=0).max()
D = D.groupby(K4, as_index=False)[list(cm)].max()
L = snv.merge(D, on=K4, how='left').groupby('variant_id')[list(cm)].max().reindex(V.index)
rows = []
for k in cm:
    if k not in V:
        continue
    a, b = (L[k], V[k])
    both = a.notna() & b.notna()
    rows.append(dict(predictor=k, both=int(both.sum()), identical=round(float(np.isclose(a[both], b[both], atol=1e-06).mean()), 4), local_only=int((a.notna() & b.isna()).sum()), myvariant_only=int((a.isna() & b.notna()).sum())))
T = pd.DataFrame(rows)
T.to_csv(OUT / 'verify_local48a_vs_myvariant.csv', index=False)
print('\n=== local dbNSFP 4.8a vs per-variant MyVariant (dbNSFP 4.8a) ===')
print(T.to_string(index=False))
