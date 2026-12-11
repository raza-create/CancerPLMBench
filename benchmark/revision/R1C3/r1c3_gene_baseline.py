#!/usr/bin/env python3
"""Gene-identity baseline"""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
B = Path.home() / 'p53_family_analysis/benchmark'
OUT = B / 'revision/R1C3'
m = pd.read_csv(B / 'results/master_scores.csv', low_memory=False)
TEN = {'AlphaMissense': 's_alphamissense', 'SaProt': 's_saprot', 'REVEL': 's_revel', 'ESM-2 650M': 's_esm2_650m', 'CADD': 's_cadd', 'SIFT': 's_sift', 'PolyPhen-2': 's_polyphen2', 'ESM-2 150M': 's_esm2_150m', 'ESM-1v': 's_esm1v', 'EVE': 's_eve'}
DUP = {'alphamissense', 'eve', 'sift', 'polyphen2_hdiv', 'revel'}
CTRL = ('gerp', 'phylop', 'phastcons', 'siphy')
M34 = {**TEN, **{c[6:]: c for c in m.columns if c.startswith('s_new_') and c[6:] not in DUP and (not any((x in c for x in CTRL)))}}
truth = lambda s: s.astype(str).str.lower().isin(['true', '1', '1.0'])
views = {'full benchmark': m, 'ten-method shared subset': m[truth(m.in_shared_all)], '34-method intersection': m[m[list(M34.values())].notna().all(axis=1)]}
rng = np.random.default_rng(1213)
rows = []
for vn, d in views.items():
    d = d.copy()
    y = d.label.astype(int)
    g = d.groupby('target_gene').label
    base_in = g.transform('mean')
    base_loo = (g.transform('sum') - d.label) / (g.transform('size') - 1)
    a_in, a_loo = (roc_auc_score(y, base_in), roc_auc_score(y, base_loo))
    genes = d.target_gene.unique()
    parts = {k: v for k, v in d.groupby('target_gene')}
    boots = []
    for _ in range(1000):
        s = pd.concat([parts[k] for k in rng.choice(genes, len(genes))], ignore_index=True)
        if s.label.nunique() == 2:
            boots.append(roc_auc_score(s.label, s.groupby('target_gene').label.transform('mean')))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    meth = M34 if vn == '34-method intersection' else TEN
    res = [(nm, roc_auc_score(d.loc[d[c].notna(), 'label'], d.loc[d[c].notna(), c]), int(d[c].notna().sum())) for nm, c in meth.items() if d.loc[d[c].notna(), 'label'].nunique() == 2]
    R = pd.DataFrame(res, columns=['method', 'pooled_auc', 'n']).sort_values('pooled_auc', ascending=False)
    R['minus_baseline'] = R.pooled_auc - a_in
    print(f'\n=== {vn}: {len(d)} variants, {len(genes)} genes, {100 * y.mean():.1f}% pathogenic')
    print(f'gene-identity baseline: in-sample AUC {a_in:.3f} (gene-bootstrap 95% CI {lo:.3f}-{hi:.3f}) | leave-one-out AUC {a_loo:.3f} | within-gene (macro) AUC 0.500 by construction')
    print(f'methods at or below the in-sample baseline: {(R.pooled_auc <= a_in).sum()}/{len(R)}', R.loc[R.pooled_auc <= a_in, 'method'].tolist())
    print(f'methods at or below the leave-one-out baseline: {(R.pooled_auc <= a_loo).sum()}/{len(R)}')
    if vn != '34-method intersection':
        print(R.round(3).to_string(index=False))
    rows.append(dict(view=vn, n=len(d), genes=len(genes), baseline_in=round(a_in, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4), baseline_loo=round(a_loo, 4), n_below_in=int((R.pooled_auc <= a_in).sum()), n_methods=len(R)))
pd.DataFrame(rows).to_csv(OUT / 'gene_identity_baseline.csv', index=False)
print('\nWROTE revision/R1C3/gene_identity_baseline.csv')
