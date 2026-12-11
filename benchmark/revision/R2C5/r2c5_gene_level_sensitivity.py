#!/usr/bin/env python3
"""Gene-level comparisons with more genes and precision weighting."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import rankdata, wilcoxon, t as tdist
B = Path(__file__).resolve().parents[2]
NB = 2000
PAIRS = [('SaProt', 's_saprot', 'ESM-2 650M', 's_esm2_650m'), ('AlphaMissense', 's_alphamissense', 'SaProt', 's_saprot'), ('ESM-2 650M', 's_esm2_650m', 'ESM-2 150M', 's_esm2_150m')]

def auc(y, s):
    r = rankdata(s)
    p = y == 1
    n1 = p.sum()
    n0 = len(y) - n1
    return (r[p].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def compare(d, ac, bc, k, rng):
    genes = [(g, x.label.values.astype(int), x[ac].values, x[bc].values) for g, x in d.groupby('target_gene') if (x.label == 1).sum() >= k and (x.label == 0).sum() >= k]
    G = len(genes)
    dl = np.array([auc(y, a) - auc(y, b) for _, y, a, b in genes])
    bt = np.empty((NB, G))
    for j, (_, y, a, b) in enumerate(genes):
        ip, i0 = (np.where(y == 1)[0], np.where(y == 0)[0])
        for i in range(NB):
            s = np.concatenate([rng.choice(ip, len(ip)), rng.choice(i0, len(i0))])
            bt[i, j] = auc(y[s], a[s]) - auc(y[s], b[s])
    two = np.array([bt[i, rng.integers(0, G, G)].mean() for i in range(NB)])
    v = bt.var(axis=0, ddof=1)
    v = np.maximum(v, v[v > 0].min())
    w = 1 / v
    fe = (w * dl).sum() / w.sum()
    Q = (w * (dl - fe) ** 2).sum()
    tau2 = max(0, (Q - (G - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (v + tau2)
    re = (ws * dl).sum() / ws.sum()
    se = np.sqrt((ws * (dl - re) ** 2).sum() / ((G - 1) * ws.sum()))
    tq = tdist.ppf(0.975, G - 1)
    return dict(genes=G, favours_first=f'{(dl > 0).sum()}/{G}', median_delta=round(np.median(dl), 3), mean_delta=round(dl.mean(), 3), two_stage_CI=f'[{np.percentile(two, 2.5):+.3f}, {np.percentile(two, 97.5):+.3f}]', wilcoxon_P=round(wilcoxon(dl).pvalue, 4), min_possible_P=round(2 / 2 ** G, 5), RE_delta=round(re, 3), RE_CI=f'[{re - tq * se:+.3f}, {re + tq * se:+.3f}]', RE_P=round(2 * tdist.sf(abs(re / se), G - 1), 4), I2=round(max(0, (Q - (G - 1)) / Q) * 100) if Q > 0 else 0, gene_list=' '.join((g for g, *_ in genes)))
m = pd.read_csv(B / 'results/master_scores.csv', low_memory=False)
sh = m[m.in_shared_all.astype(str).str.lower().isin(['true', '1', '1.0'])]
rng = np.random.default_rng(2026)
rows = []
for an, ac, bn, bc in PAIRS:
    for setting, base, k in [('shared subset', sh, 10), ('pairwise coverage', m, 10), ('pairwise coverage', m, 5)]:
        d = base[base[ac].notna() & base[bc].notna()]
        rows.append(dict(pair=f'{an} vs {bn}', setting=setting, min_per_class=k, **compare(d, ac, bc, k, rng)))
T = pd.DataFrame(rows)
T.to_csv(B / 'revision/R2C5/gene_level_sensitivity.csv', index=False)
pd.set_option('display.width', 250)
print(T.drop(columns='gene_list').to_string(index=False))
