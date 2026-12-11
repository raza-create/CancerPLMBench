#!/usr/bin/env python3
"""12c per gene auc"""
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from pathlib import Path
MIN_PER_CLASS = 20
N_BOOTSTRAP = 1000

def bootstrap_auc(y_true, y_score, n=N_BOOTSTRAP, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n_samples = len(y_true)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, n_samples, n_samples)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    aucs = np.array(aucs)
    return (aucs.mean(), np.percentile(aucs, 2.5), np.percentile(aucs, 97.5))

def main():
    df = pd.read_csv('../results/llr_esm2_650M.csv')
    score = -df['llr_esm2_650M']
    rows = []
    underpowered = []
    for gene, sub in df.groupby('target_gene'):
        n_p = int(sub['label'].sum())
        n_b = int((sub['label'] == 0).sum())
        s = -sub['llr_esm2_650M']
        if n_p < MIN_PER_CLASS or n_b < MIN_PER_CLASS:
            underpowered.append({'gene': gene, 'n_pathogenic': n_p, 'n_benign': n_b})
            continue
        auc = roc_auc_score(sub['label'], s)
        mean_auc, lo, hi = bootstrap_auc(sub['label'].values, s.values)
        rows.append({'gene': gene, 'n_pathogenic': n_p, 'n_benign': n_b, 'auc': auc, 'auc_ci_lo': lo, 'auc_ci_hi': hi})
    results = pd.DataFrame(rows).sort_values('auc', ascending=False)
    under = pd.DataFrame(underpowered)
    overall_auc = roc_auc_score(df['label'], score)
    mean_o, lo_o, hi_o = bootstrap_auc(df['label'].values, score.values)
    print(f'OVERALL (n={len(df)}, P={df.label.sum()}, B={(df.label == 0).sum()})')
    print(f'  ROC-AUC: {overall_auc:.4f}  95%CI [{lo_o:.4f}, {hi_o:.4f}]\n')
    print(f'PER-GENE AUC (>={MIN_PER_CLASS} per class, n={len(results)} genes)')
    print(f'{'Gene':10s} {'P':>4s} {'B':>4s} {'AUC':>6s}  95% CI')
    for _, r in results.iterrows():
        print(f'{r['gene']:10s} {r['n_pathogenic']:4d} {r['n_benign']:4d} {r['auc']:.4f}  [{r['auc_ci_lo']:.3f}, {r['auc_ci_hi']:.3f}]')
    print(f'\nUNDERPOWERED (<{MIN_PER_CLASS} per class, n={len(under)} genes)')
    print(under.to_string(index=False) if len(under) else '  (none)')
    results.to_csv('../results/per_gene_auc_650M.csv', index=False)
    under.to_csv('../results/per_gene_underpowered_650M.csv', index=False)
    print('\nSaved: per_gene_auc_650M.csv, per_gene_underpowered_650M.csv')
if __name__ == '__main__':
    main()
