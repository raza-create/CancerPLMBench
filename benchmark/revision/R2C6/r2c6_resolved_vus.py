#!/usr/bin/env python3
"""Resolved-VUS accuracy with gene-clustered intervals."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import rankdata
B = Path(__file__).resolve().parents[2]
NB = 1000
TEN = {'AlphaMissense': 's_alphamissense', 'SaProt': 's_saprot', 'REVEL': 's_revel', 'ESM-2 650M': 's_esm2_650m', 'CADD': 's_cadd', 'SIFT': 's_sift', 'PolyPhen-2': 's_polyphen2', 'ESM-2 150M': 's_esm2_150m', 'ESM-1v': 's_esm1v', 'EVE': 's_eve'}
DUP = {'alphamissense', 'eve', 'sift', 'polyphen2_hdiv', 'revel'}
CTRL = ('gerp', 'phylop', 'phastcons', 'siphy')
m = pd.read_csv(B / 'results/master_scores.csv', low_memory=False)
M34 = {**TEN, **{c[6:]: c for c in m.columns if c.startswith('s_new_') and c[6:] not in DUP and (not any((x in c for x in CTRL)))}}
KEY = [k for k in ['AlphaMissense', 'phactboost', 'metarnn', 'SaProt', 'REVEL', 'ESM-2 650M', 'CADD', 'SIFT', 'PolyPhen-2', 'ESM-2 150M', 'ESM-1v', 'EVE'] if k in M34]
m['key'] = m.target_gene + ':' + m.variant_id.astype(str)

def auc(y, s):
    r = rankdata(s)
    p = y == 1
    n1 = p.sum()
    n0 = len(y) - n1
    return (r[p].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
rng = np.random.default_rng(2026)
out = []
lfl = []
for yr in ['2020', '2022']:
    r = pd.read_csv(B / f'results/step30_resolved_vus_{yr}.csv', low_memory=False)
    res = m.key.isin(set(r.target_gene + ':' + r.variant_id.astype(str)))
    for name, c in M34.items():
        ok = m[c].notna()
        R, S = (m[ok & res], m[ok & ~res])
        row = dict(archive=yr, method=name, n_res=len(R), genes=R.target_gene.nunique(), auc_res=auc(R.label.values, R[c].values), auc_rest=auc(S.label.values, S[c].values))
        row['delta'] = row['auc_res'] - row['auc_rest']
        if name in KEY:
            gR = {g: (x.label.values, x[c].values) for g, x in R.groupby('target_gene')}
            gS = {g: (x.label.values, x[c].values) for g, x in S.groupby('target_gene')}
            gl = np.array(sorted(set(gR) | set(gS)))
            br, bd = ([], [])
            for _ in range(NB):
                pk = rng.choice(gl, len(gl))
                y1 = np.concatenate([gR[g][0] for g in pk if g in gR])
                s1 = np.concatenate([gR[g][1] for g in pk if g in gR])
                y0 = np.concatenate([gS[g][0] for g in pk if g in gS])
                s0 = np.concatenate([gS[g][1] for g in pk if g in gS])
                if 0 < y1.mean() < 1 and 0 < y0.mean() < 1:
                    a = auc(y1, s1)
                    br.append(a)
                    bd.append(a - auc(y0, s0))
            row['auc_res_CI'] = f'[{np.percentile(br, 2.5):.3f}, {np.percentile(br, 97.5):.3f}]'
            row['delta_CI'] = f'[{np.percentile(bd, 2.5):+.3f}, {np.percentile(bd, 97.5):+.3f}]'
        out.append(row)
    I = m[res & m[[M34[k] for k in KEY]].notna().all(axis=1)]
    a = pd.Series({k: auc(I.label.values, I[M34[k]].values) for k in KEY})
    lfl.append(pd.DataFrame({'archive': yr, 'method': a.index, 'lfl_auc': a.values.round(3), 'lfl_rank': a.rank(ascending=False, method='min').astype(int).values, 'lfl_n': len(I)}))
T = pd.DataFrame(out)
T['rank34'] = T.groupby('archive').auc_res.rank(ascending=False, method='min').astype(int)
T = T.merge(pd.concat(lfl), on=['archive', 'method'], how='left')
T.to_csv(B / 'revision/R2C6/resolved_vus_stats.csv', index=False)
pd.set_option('display.width', 250)
print(T[T.method.isin(KEY)].round(3).to_string(index=False))
