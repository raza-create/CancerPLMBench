#!/usr/bin/env python3
"""27 final benchmark all methods"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score
N_BOOT = 1000
SEED = 42

def bootstrap(y, score, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    rocs, prs = ([], [])
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        rocs.append(roc_auc_score(y[idx], score[idx]))
        prs.append(average_precision_score(y[idx], score[idx]))
    return (np.mean(rocs), np.percentile(rocs, 2.5), np.percentile(rocs, 97.5), np.mean(prs), np.percentile(prs, 2.5), np.percentile(prs, 97.5))

def main():
    res_dir = Path('../results')
    bench = pd.read_csv(res_dir / 'benchmark_5methods.csv')
    baselines = pd.read_csv(res_dir / 'baselines_dbnsfp.csv')
    merged = bench.merge(baselines[['target_gene', 'variant_id', 'sift', 'polyphen2', 'revel', 'eve', 'cadd_phred']], on=['target_gene', 'variant_id'], how='inner')
    print(f'Variants in bench+baselines merge: {len(merged)}')
    methods = {'AlphaMissense': ('am_score', 1), 'REVEL': ('revel', 1), 'SaProt': ('llr_saprot', -1), 'ESM-2 650M': ('llr_esm2_650M', -1), 'CADD': ('cadd_phred', 1), 'SIFT': ('sift', 1), 'PolyPhen-2': ('polyphen2', 1), 'EVE': ('eve', 1), 'ESM-2 150M': ('llr_esm2_150M', -1), 'ESM-1v': ('llr_esm1v', -1)}
    cols = [c for c, _ in methods.values()]
    full_shared = merged.dropna(subset=cols).copy()
    print(f'\nFull-shared subset (all 10 methods scored): n={len(full_shared)}')
    print(f'  P={full_shared['label'].sum()}, B={(full_shared['label'] == 0).sum()}')
    print(f'\n{'=' * 75}')
    print(f'FULL SHARED SUBSET (n={len(full_shared)}, fair comparison across all methods)')
    print(f'{'=' * 75}')
    print(f'{'Method':<16s}{'ROC-AUC':>22s}{'PR-AUC':>22s}')
    rows_a = []
    y = full_shared['label'].values
    for name, (col, sign) in methods.items():
        scores = (sign * full_shared[col]).values
        roc, rl, rh, pr, pl, ph = bootstrap(y, scores)
        print(f'  {name:<14s} {roc:.4f} [{rl:.3f},{rh:.3f}]  {pr:.4f} [{pl:.3f},{ph:.3f}]')
        rows_a.append({'method': name, 'subset': 'full_shared', 'n': len(full_shared), 'roc_auc': roc, 'roc_lo': rl, 'roc_hi': rh, 'pr_auc': pr, 'pr_lo': pl, 'pr_hi': ph})
    print(f'\n{'=' * 75}')
    print(f'PER-METHOD NATIVE COVERAGE (each method evaluated on its own variants)')
    print(f'{'=' * 75}')
    print(f'{'Method':<16s}{'n':>6s}{'ROC-AUC':>22s}{'PR-AUC':>22s}')
    rows_b = []
    for name, (col, sign) in methods.items():
        sub = merged.dropna(subset=[col])
        if len(sub) < 50:
            continue
        scores = (sign * sub[col]).values
        y_sub = sub['label'].values
        roc, rl, rh, pr, pl, ph = bootstrap(y_sub, scores)
        print(f'  {name:<14s} {len(sub):>6d}  {roc:.4f} [{rl:.3f},{rh:.3f}]  {pr:.4f} [{pl:.3f},{ph:.3f}]')
        rows_b.append({'method': name, 'subset': 'native', 'n': len(sub), 'roc_auc': roc, 'roc_lo': rl, 'roc_hi': rh, 'pr_auc': pr, 'pr_lo': pl, 'pr_hi': ph})
    pd.DataFrame(rows_a + rows_b).to_csv(res_dir / 'final_benchmark_10methods.csv', index=False)
    merged.to_csv(res_dir / 'all_methods_merged.csv', index=False)
    print(f'\nOutputs:')
    print(f'  {res_dir / 'final_benchmark_10methods.csv'}')
    print(f'  {res_dir / 'all_methods_merged.csv'}')
if __name__ == '__main__':
    main()
