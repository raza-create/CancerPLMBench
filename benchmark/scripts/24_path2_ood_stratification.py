#!/usr/bin/env python3
"""24 path2 ood stratification"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy import stats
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
    output_dir = Path('../results')
    df = pd.read_csv(output_dir / 'benchmark_5methods.csv')
    print(f'Loaded {len(df)} variants with all method scores')
    print(f'  P: {df['label'].sum()}, B: {(df['label'] == 0).sum()}\n')
    all_clinvar = pd.read_csv('../data/clinvar/all_genes_clinvar_variants.csv')
    total_per_gene = all_clinvar.groupby('target_gene').size().to_dict()
    gene_strata = {}
    for gene in df['target_gene'].unique():
        n = total_per_gene.get(gene, 0)
        if n >= 150:
            gene_strata[gene] = 'HIGH'
        elif n >= 50:
            gene_strata[gene] = 'MED'
        else:
            gene_strata[gene] = 'LOW'
    df['stratum'] = df['target_gene'].map(gene_strata)
    print('STRATIFICATION:')
    for stratum in ['HIGH', 'MED', 'LOW']:
        genes = [g for g, s in gene_strata.items() if s == stratum]
        n_var = len(df[df['stratum'] == stratum])
        print(f'\n  {stratum} stratum ({len(genes)} genes, {n_var} variants):')
        for g in sorted(genes):
            n_total = total_per_gene.get(g, 0)
            sub = df[df['target_gene'] == g]
            print(f'    {g:10s} (ClinVar={n_total:5d}, benchmark P={sub['label'].sum()}, B={(sub['label'] == 0).sum()})')
    methods = {'AlphaMissense': df['am_score'].values, 'ESM-2 650M': -df['llr_esm2_650M'].values, 'SaProt': -df['llr_saprot'].values}
    print(f'\n{'=' * 85}')
    print('PER-STRATUM AUC (ROC and PR), with 95% CI')
    print(f'{'=' * 85}')
    print(f'{'Stratum':<10s}{'Method':<18s}{'n':>6s}  {'ROC-AUC':>16s}  {'PR-AUC':>16s}')
    stratum_results = []
    for stratum in ['HIGH', 'MED', 'LOW']:
        sub = df[df['stratum'] == stratum]
        if len(sub) < 30:
            continue
        y = sub['label'].values
        n_p = sub['label'].sum()
        n_b = (sub['label'] == 0).sum()
        print(f'\n  {stratum} (P={n_p}, B={n_b}):')
        for mname, _ in methods.items():
            scores = methods[mname][df['stratum'] == stratum].values if isinstance(methods[mname], pd.Series) else None
            if mname == 'AlphaMissense':
                scores = sub['am_score'].values
            elif mname == 'ESM-2 650M':
                scores = -sub['llr_esm2_650M'].values
            elif mname == 'SaProt':
                scores = -sub['llr_saprot'].values
            roc, roc_lo, roc_hi, pr, pr_lo, pr_hi = bootstrap(y, scores)
            print(f'    {mname:<18s}{len(sub):>6d}  {roc:.3f} [{roc_lo:.3f},{roc_hi:.3f}]  {pr:.3f} [{pr_lo:.3f},{pr_hi:.3f}]')
            stratum_results.append({'stratum': stratum, 'method': mname, 'n': len(sub), 'roc_auc': roc, 'roc_lo': roc_lo, 'roc_hi': roc_hi, 'pr_auc': pr, 'pr_lo': pr_lo, 'pr_hi': pr_hi})
    sr_df = pd.DataFrame(stratum_results)
    sr_df.to_csv(output_dir / 'path2_stratum_results.csv', index=False)
    print(f'\n{'=' * 85}')
    print('PER-GENE DELTA (pLM - AlphaMissense), genes with >=20 P and >=20 B')
    print(f'{'=' * 85}')
    print(f'{'Gene':10s}{'Stratum':<10s}{'AM ROC':>10s}{'650M ROC':>10s}{'Δ 650M-AM':>11s}{'SaProt ROC':>12s}{'Δ SaP-AM':>10s}')
    per_gene = []
    for gene, sub in df.groupby('target_gene'):
        n_p = sub['label'].sum()
        n_b = (sub['label'] == 0).sum()
        if n_p < 20 or n_b < 20:
            continue
        y = sub['label'].values
        am = sub['am_score'].values
        e650 = -sub['llr_esm2_650M'].values
        sap = -sub['llr_saprot'].values
        roc_am = roc_auc_score(y, am)
        roc_650 = roc_auc_score(y, e650)
        roc_sap = roc_auc_score(y, sap)
        d650 = roc_650 - roc_am
        dsap = roc_sap - roc_am
        per_gene.append({'gene': gene, 'stratum': gene_strata[gene], 'n_p': n_p, 'n_b': n_b, 'roc_am': roc_am, 'roc_650': roc_650, 'roc_sap': roc_sap, 'delta_650_vs_am': d650, 'delta_sap_vs_am': dsap})
        print(f'{gene:10s}{gene_strata[gene]:<10s}{roc_am:>10.3f}{roc_650:>10.3f}{d650:>+11.3f}{roc_sap:>12.3f}{dsap:>+10.3f}')
    pg_df = pd.DataFrame(per_gene)
    pg_df.to_csv(output_dir / 'path2_per_gene_delta.csv', index=False)
    print(f'\n{'=' * 85}')
    print('HYPOTHESIS TEST: Does the pLM-AM gap depend on data availability?')
    print(f'{'=' * 85}')
    for col, name in [('delta_650_vs_am', 'ESM-2 650M − AM'), ('delta_sap_vs_am', 'SaProt − AM')]:
        print(f'\n  {name}:')
        for stratum in ['HIGH', 'MED', 'LOW']:
            sub = pg_df[pg_df['stratum'] == stratum]
            if len(sub) > 0:
                print(f'    {stratum} (n={len(sub)} genes): mean Δ = {sub[col].mean():+.4f}, median = {sub[col].median():+.4f}')
        high = pg_df[pg_df['stratum'] == 'HIGH'][col].values
        low_med = pg_df[pg_df['stratum'].isin(['MED', 'LOW'])][col].values
        if len(high) >= 2 and len(low_med) >= 2:
            stat, pval = stats.mannwhitneyu(low_med, high, alternative='greater')
            print(f'    Mann-Whitney (low-data > high-data delta): p = {pval:.4f}')
    print(f'\nOutputs:')
    print(f'  ../results/path2_stratum_results.csv')
    print(f'  ../results/path2_per_gene_delta.csv')
if __name__ == '__main__':
    main()
