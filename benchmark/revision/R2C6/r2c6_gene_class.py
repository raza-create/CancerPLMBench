#!/usr/bin/env python3
"""Tumour suppressors versus oncogenes."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import rankdata, mannwhitneyu
B = Path(__file__).resolve().parents[2]
TEN = {'AlphaMissense': 's_alphamissense', 'SaProt': 's_saprot', 'REVEL': 's_revel', 'ESM-2 650M': 's_esm2_650m', 'CADD': 's_cadd', 'SIFT': 's_sift', 'PolyPhen-2': 's_polyphen2', 'ESM-2 150M': 's_esm2_150m', 'ESM-1v': 's_esm1v', 'EVE': 's_eve'}
ONC = ['ALK', 'BRAF', 'EGFR', 'ERBB2', 'HRAS', 'KIT', 'MET', 'MYCN', 'RET']

def auc(y, s):
    r = rankdata(s)
    p = y == 1
    n1 = p.sum()
    n0 = len(y) - n1
    return (r[p].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
ok = lambda g: (g.label == 1).sum() >= 5 and (g.label == 0).sum() >= 5
m = pd.read_csv(B / 'results/master_scores.csv', low_memory=False)
m['cls'] = np.where(m.target_gene.isin(ONC), 'ONC', 'TSG')
sh = m[m.in_shared_all.astype(str).str.lower().isin(['true', '1', '1.0'])]
pergene = lambda cl, c: [auc(g.label.values, g[c].values) for _, g in m[(m.cls == cl) & m[c].notna()].groupby('target_gene') if ok(g)]
res = pd.DataFrame(index=list(TEN))
for cl in ['TSG', 'ONC']:
    x = sh[sh.cls == cl]
    res[f'{cl}_pooled'] = [round(auc(x.label.values, x[c].values), 3) for c in TEN.values()]
    res[f'{cl}_rk'] = res[f'{cl}_pooled'].rank(ascending=False, method='min').astype(int)
W = pd.DataFrame({g: pd.Series({k: auc(x.label.values, x[c].values) for k, c in TEN.items()}).rank(ascending=False) for g, x in sh.groupby('target_gene') if ok(x)}).T
W['cls'] = ['ONC' if g in ONC else 'TSG' for g in W.index]
for cl in ['TSG', 'ONC']:
    res[f'{cl}_withingene_rank'] = W[W.cls == cl][list(TEN)].mean().round(1)
res['withingene_MW_P'] = [round(mannwhitneyu(W[W.cls == 'TSG'][k], W[W.cls == 'ONC'][k]).pvalue, 3) for k in TEN]
for cl in ['TSG', 'ONC']:
    res[f'{cl}_native_macro'] = [round(np.mean(pergene(cl, c)), 3) for c in TEN.values()]
    res[f'{cl}_nmrk'] = res[f'{cl}_native_macro'].rank(ascending=False, method='min').astype(int)
res['native_pergene_MW_P'] = [round(mannwhitneyu(pergene('TSG', c), pergene('ONC', c)).pvalue, 3) for c in TEN.values()]
res.to_csv(B / 'revision/R2C6/tsg_vs_onc.csv')
pd.set_option('display.width', 250)
print(res.to_string())
