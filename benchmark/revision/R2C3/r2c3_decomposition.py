#!/usr/bin/env python3
"""One-factor-at-a-time decomposition of design effects on rank."""
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
B = Path(__file__).resolve().parents[2]
TEN = {'AlphaMissense': 's_alphamissense', 'SaProt': 's_saprot', 'REVEL': 's_revel', 'ESM-2 650M': 's_esm2_650m', 'CADD': 's_cadd', 'SIFT': 's_sift', 'PolyPhen-2': 's_polyphen2', 'ESM-2 150M': 's_esm2_150m', 'ESM-1v': 's_esm1v', 'EVE': 's_eve'}
DUP = {'alphamissense', 'eve', 'sift', 'polyphen2_hdiv', 'revel'}
CTRL = ('gerp', 'phylop', 'phastcons', 'siphy')
m = pd.read_csv(B / 'results/master_scores.csv', low_memory=False)
M34 = {**TEN, **{c[6:]: c for c in m.columns if c.startswith('s_new_') and c[6:] not in DUP and (not any((x in c for x in CTRL)))}}
sh10 = m[m.in_shared_all.astype(str).str.lower().isin(['true', '1', '1.0'])]
in34 = m[m[list(M34.values())].notna().all(axis=1)]

def rank(d, meth):
    a = pd.Series({k: roc_auc_score(d.label, d[c]) for k, c in meth.items()})
    return (a, a.rank(ascending=False, method='min').astype(int))
aA, rA = rank(sh10, TEN)
aB, rB = rank(in34, TEN)
aC, rC = rank(in34, M34)
L = pd.read_csv(B / 'revision/R1C2/TableS4_like_for_like.csv').set_index('method')
cell = lambda r, a, k: f'{r[k]} ({a[k]:.3f})' if k in r else '-'
rows = [dict(method=k, A_10m_sh10_pooled=cell(rA, aA, k), B_10m_in34_pooled=cell(rB, aB, k), C_34m_in34_pooled=cell(rC, aC, k), D_34m_in34_macro=f'{int(L.loc[k, 'rank_macro_inter'])} ({L.loc[k, 'macro_inter']:.3f})', E_34m_native_macro=f'{int(L.loc[k, 'rank_macro_native'])} ({L.loc[k, 'macro_native']:.3f})') for k in ['SaProt', 'ESM-2 650M', 'esm1b', 'ESM-2 150M', 'ESM-1v', 'AlphaMissense', 'REVEL']]
T = pd.DataFrame(rows)
T.to_csv(B / 'revision/R2C3/decomposition.csv', index=False)
print(f'A: {len(sh10)} variants | B-D: {len(in34)} variants')
print(T.to_string(index=False))
