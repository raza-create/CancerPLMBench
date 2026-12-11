#!/usr/bin/env python3
"""Like-for-like ranking on the 34-method intersection"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
B = Path.home() / 'p53_family_analysis/benchmark'
OUT = B / 'revision/R1C2'
m = pd.read_csv(B / 'results/master_scores.csv', low_memory=False)
TEN = {'AlphaMissense': 's_alphamissense', 'SaProt': 's_saprot', 'REVEL': 's_revel', 'ESM-2 650M': 's_esm2_650m', 'CADD': 's_cadd', 'SIFT': 's_sift', 'PolyPhen-2': 's_polyphen2', 'ESM-2 150M': 's_esm2_150m', 'ESM-1v': 's_esm1v', 'EVE': 's_eve'}
DUP = {'alphamissense', 'eve', 'sift', 'polyphen2_hdiv', 'revel'}
CTRL = ('gerp', 'phylop', 'phastcons', 'siphy')
NEW = {c[6:]: c for c in m.columns if c.startswith('s_new_') and c[6:] not in DUP and (not any((x in c for x in CTRL)))}
M = {**TEN, **NEW}
assert len(M) == 34, len(M)
PLM = {'SaProt', 'ESM-2 650M', 'ESM-2 150M', 'ESM-1v', 'esm1b'}

def gene_aucs(df, col, genes, minc):
    out = {}
    for g in genes:
        d = df[(df.target_gene == g) & df[col].notna()]
        if (d.label == 1).sum() >= minc and (d.label == 0).sum() >= minc:
            out[g] = roc_auc_score(d.label, d[col])
    return out
inter = m[m[list(M.values())].notna().all(axis=1)]
cnt = inter.groupby('target_gene').label.agg(P='sum', n='size')
cnt['B'] = cnt.n - cnt.P
e10 = cnt[(cnt.P >= 10) & (cnt.B >= 10)].index.tolist()
e5 = cnt[(cnt.P >= 5) & (cnt.B >= 5)].index.tolist()
print(f'34-method intersection: {len(inter)} variants, {inter.target_gene.nunique()} genes')
print(cnt.sort_values('n', ascending=False).to_string())
print(f'\ngenes with >=10P & >=10B: {len(e10)} {e10}\ngenes with >=5P & >=5B: {len(e5)}')
rows, A = ([], {})
for nm, c in M.items():
    g10 = gene_aucs(inter, c, e10, 10)
    A[nm] = g10
    g5 = gene_aucs(inter, c, e5, 5)
    gn = gene_aucs(m, c, m.target_gene.unique(), 10)
    rows.append(dict(method=nm, plm=nm in PLM, micro_inter=roc_auc_score(inter.label, inter[c]), macro_inter=np.mean(list(g10.values())), genes_inter=len(g10), macro_inter_5=np.mean(list(g5.values())), genes_inter_5=len(g5), macro_native=np.mean(list(gn.values())), genes_native=len(gn)))
T = pd.DataFrame(rows)
for col in ['micro_inter', 'macro_inter', 'macro_inter_5', 'macro_native']:
    T['rank_' + col] = T[col].rank(ascending=False, method='min').astype(int)
G = pd.DataFrame(A).loc[e10]
rng = np.random.default_rng(1213)
R = []
for _ in range(2000):
    s = G.iloc[rng.integers(0, len(G), len(G))].mean()
    R.append(s.rank(ascending=False, method='min'))
R = pd.DataFrame(R)
T['boot_rank_lo'] = T.method.map(R.quantile(0.025)).astype(int)
T['boot_rank_hi'] = T.method.map(R.quantile(0.975)).astype(int)
T = T.sort_values('rank_micro_inter')
T.to_csv(OUT / 'TableS4_like_for_like.csv', index=False)
show = ['method', 'micro_inter', 'rank_micro_inter', 'macro_inter', 'rank_macro_inter', 'boot_rank_lo', 'boot_rank_hi', 'rank_macro_inter_5', 'macro_native', 'rank_macro_native', 'genes_native']
print('\n=== ALL 34 METHODS ===')
print(T[show].round(3).to_string(index=False))
print('\nrank corr. intersection micro vs intersection macro: rho=%.3f' % spearmanr(T.rank_micro_inter, T.rank_macro_inter).statistic)
print('rank corr. intersection macro vs native macro:      rho=%.3f' % spearmanr(T.rank_macro_inter, T.rank_macro_native).statistic)
print('\n=== PLMs ===')
print(T[T.plm][show].round(3).to_string(index=False))
