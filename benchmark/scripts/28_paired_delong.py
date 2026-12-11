#!/usr/bin/env python3
"""28 paired delong"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from scipy import stats

def compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2

def fastDeLong(predictions_sorted_transposed, label_1_count):
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]
    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = compute_midrank(positive_examples[r, :])
        ty[r, :] = compute_midrank(negative_examples[r, :])
        tz[r, :] = compute_midrank(predictions_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return (aucs, delongcov)

def delong_roc_test(y_true, score1, score2):
    order = np.argsort(-y_true)
    label_1_count = int(y_true.sum())
    preds_sorted = np.vstack([score1[order], score2[order]])
    aucs, delongcov = fastDeLong(preds_sorted, label_1_count)
    l = np.array([[1, -1]])
    z = np.dot(l, aucs) / np.sqrt(np.dot(np.dot(l, delongcov), l.T))
    p = 2 * (1 - stats.norm.cdf(abs(z[0, 0])))
    return (aucs[0], aucs[1], p)
df = pd.read_csv('../results/all_methods_merged.csv')
methods = [('AlphaMissense', 'am_score', 1), ('SaProt', 'llr_saprot', -1), ('REVEL', 'revel', 1), ('ESM-2 650M', 'llr_esm2_650M', -1), ('CADD', 'cadd_phred', 1), ('SIFT', 'sift', 1), ('PolyPhen-2', 'polyphen2', 1), ('ESM-2 150M', 'llr_esm2_150M', -1), ('ESM-1v', 'llr_esm1v', -1), ('EVE', 'eve', 1)]
cols = [c for _, c, _ in methods]
shared = df.dropna(subset=cols).copy()
print(f'Full-shared n = {len(shared)} (P={shared['label'].sum()}, B={(shared['label'] == 0).sum()})')
y = shared['label'].values.astype(int)
scores = {name: sign * shared[col].values for name, col, sign in methods}
names = [m[0] for m in methods]
print(f'\n{'=' * 78}')
print(f'PAIRED DeLong TEST p-values (lower = more significant difference)')
print(f'{'=' * 78}')
print(f'{'Method A vs B':<30s}{'AUC A':>8s}{'AUC B':>8s}{'  diff':>8s}{'  DeLong p':>12s}')
key_pairs = [('SaProt', 'REVEL'), ('SaProt', 'ESM-2 650M'), ('AlphaMissense', 'SaProt'), ('AlphaMissense', 'REVEL'), ('ESM-2 650M', 'REVEL'), ('ESM-2 650M', 'CADD'), ('ESM-2 650M', 'SIFT'), ('ESM-2 650M', 'ESM-2 150M'), ('SaProt', 'CADD'), ('REVEL', 'CADD')]
results = []
for a, b in key_pairs:
    auc_a, auc_b, p = delong_roc_test(y, scores[a], scores[b])
    diff = auc_a - auc_b
    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
    print(f'  {a + ' vs ' + b:<28s}{auc_a:>8.4f}{auc_b:>8.4f}{diff:>+8.4f}{p:>12.2e} {sig}')
    results.append({'method_a': a, 'method_b': b, 'auc_a': auc_a, 'auc_b': auc_b, 'diff': diff, 'delong_p': p})
pd.DataFrame(results).to_csv('../results/paired_delong_tests.csv', index=False)
print(f'\nSaved: ../results/paired_delong_tests.csv')
print(f'\nLegend: * p<0.05, ** p<0.01, *** p<0.001, ns = not significant')
