#!/usr/bin/env python3
"""25 path2 temporal ood"""
import gzip
import re
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy import stats
AM_CUTOFF = pd.Timestamp('2023-09-01')
N_BOOT = 1000

def parse_p(s):
    if not isinstance(s, str):
        return None
    m = re.search('p\\.([A-Z][a-z]{2})(\\d+)([A-Z][a-z]{2})', s)
    if not m:
        return None
    aa = {'Ala': 'A', 'Arg': 'R', 'Asn': 'N', 'Asp': 'D', 'Cys': 'C', 'Gln': 'Q', 'Glu': 'E', 'Gly': 'G', 'His': 'H', 'Ile': 'I', 'Leu': 'L', 'Lys': 'K', 'Met': 'M', 'Phe': 'F', 'Pro': 'P', 'Ser': 'S', 'Thr': 'T', 'Trp': 'W', 'Tyr': 'Y', 'Val': 'V', 'Ter': '*'}
    wt = aa.get(m.group(1))
    mut = aa.get(m.group(3))
    if wt is None or mut is None or mut == '*':
        return None
    return (wt, int(m.group(2)), mut)

def bootstrap_auc(y, score, n=N_BOOT, seed=42):
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], score[idx]))
    a = np.array(aucs)
    return (a.mean(), np.percentile(a, 2.5), np.percentile(a, 97.5))

def main():
    print('Loading ClinVar with dates...')
    target_genes = set(pd.read_csv('../data/cancer_genes_curated.csv')['gene_symbol'].str.upper())
    rows = []
    for chunk in pd.read_csv('../data/clinvar/variant_summary.txt.gz', sep='\t', compression='gzip', chunksize=100000, low_memory=False, dtype=str, on_bad_lines='skip'):
        chunk = chunk[chunk['Assembly'] == 'GRCh38']
        chunk['gene_upper'] = chunk['GeneSymbol'].astype(str).str.upper()
        chunk = chunk[chunk['gene_upper'].apply(lambda x: any((g in str(x).split(';') for g in target_genes)))]
        if len(chunk) > 0:
            rows.append(chunk[['gene_upper', 'Name', 'ClinicalSignificance', 'LastEvaluated']])
    df = pd.concat(rows, ignore_index=True)
    df['parsed'] = df['Name'].apply(parse_p)
    df = df[df['parsed'].notna()]
    df['wt_aa'] = df['parsed'].apply(lambda x: x[0])
    df['position'] = df['parsed'].apply(lambda x: x[1])
    df['mut_aa'] = df['parsed'].apply(lambda x: x[2])
    df['variant_id'] = df['wt_aa'] + df['position'].astype(str) + df['mut_aa']

    def cls(s):
        if not isinstance(s, str):
            return None
        s = s.lower()
        if 'pathogenic' in s and 'conflicting' not in s and ('likely' not in s):
            return 1
        if 'likely pathogenic' in s and 'conflicting' not in s:
            return 1
        if 'benign' in s and 'conflicting' not in s and ('likely' not in s):
            return 0
        if 'likely benign' in s and 'conflicting' not in s:
            return 0
        return None
    df['label'] = df['ClinicalSignificance'].apply(cls)
    df = df[df['label'].notna()]
    df['label'] = df['label'].astype(int)
    df['date'] = pd.to_datetime(df['LastEvaluated'], errors='coerce')
    df = df[df['date'].notna()]

    def find_gene(s):
        for g in str(s).split(';'):
            if g in target_genes:
                return g
        return None
    df['target_gene'] = df['gene_upper'].apply(find_gene)
    df = df[df['target_gene'].notna()]
    df['post_AM'] = df['date'] > AM_CUTOFF
    df = df.drop_duplicates(subset=['target_gene', 'variant_id', 'label'])
    print(f'Total labeled: {len(df)} (pre-AM={(~df.post_AM).sum()}, post-AM={df.post_AM.sum()})')
    print('\nMerging with method scores...')
    bench = pd.read_csv('../results/benchmark_5methods.csv')
    merged = df.merge(bench[['target_gene', 'variant_id', 'am_score', 'llr_esm2_650M', 'llr_esm2_150M', 'llr_esm1v', 'llr_saprot']], on=['target_gene', 'variant_id'], how='inner')
    print(f'Scored variants matched: {len(merged)}')
    pre = merged[~merged.post_AM]
    post = merged[merged.post_AM]
    print(f'  Pre-AM:  {len(pre)} (P={(pre['label'] == 1).sum()}, B={(pre['label'] == 0).sum()})')
    print(f'  Post-AM: {len(post)} (P={(post['label'] == 1).sum()}, B={(post['label'] == 0).sum()})')
    print(f'\n{'=' * 85}')
    print('OOD COMPARISON: pre-AM (in training era) vs post-AM (held out)')
    print(f'{'=' * 85}')
    print(f'{'Stratum':<10s}{'Method':<18s}{'n':>6s}  {'ROC-AUC':>22s}')
    results = []
    methods = [('AlphaMissense', 'am_score', 1), ('ESM-2 650M', 'llr_esm2_650M', -1), ('SaProt', 'llr_saprot', -1), ('ESM-2 150M', 'llr_esm2_150M', -1), ('ESM-1v', 'llr_esm1v', -1)]
    for stratum_name, mask in [('PRE-AM', ~merged.post_AM), ('POST-AM', merged.post_AM)]:
        sub = merged[mask]
        if len(sub) < 30:
            continue
        y = sub['label'].values
        n_p = int(sub['label'].sum())
        n_b = int((sub['label'] == 0).sum())
        print(f'\n  {stratum_name} (P={n_p}, B={n_b}):')
        for name, col, sign in methods:
            scores = (sign * sub[col]).values
            auc, lo, hi = bootstrap_auc(y, scores)
            print(f'    {name:<18s}{len(sub):>6d}  {auc:.4f} [{lo:.4f}, {hi:.4f}]')
            results.append({'stratum': stratum_name, 'method': name, 'n': len(sub), 'auc': auc, 'ci_lo': lo, 'ci_hi': hi})
    pd.DataFrame(results).to_csv('../results/path2_temporal_ood.csv', index=False)
    print(f'\n{'=' * 85}')
    print('PER-GENE DELTA on POST-AM variants (truly held out from AM)')
    print(f'{'=' * 85}')
    post = merged[merged.post_AM]
    print(f'{'Gene':10s}{'n_P':>5s}{'n_B':>5s}{'AM':>9s}{'650M':>9s}{'Δ vs AM':>10s}{'SaProt':>9s}{'Δ vs AM':>10s}')
    gene_rows = []
    for gene, sub in post.groupby('target_gene'):
        n_p = sub['label'].sum()
        n_b = (sub['label'] == 0).sum()
        if n_p < 10 or n_b < 10:
            continue
        y = sub['label'].values
        am = sub['am_score'].values
        e650 = -sub['llr_esm2_650M'].values
        sap = -sub['llr_saprot'].values
        r_am = roc_auc_score(y, am)
        r_650 = roc_auc_score(y, e650)
        r_sap = roc_auc_score(y, sap)
        d650 = r_650 - r_am
        dsap = r_sap - r_am
        print(f'{gene:10s}{n_p:>5d}{n_b:>5d}{r_am:>9.3f}{r_650:>9.3f}{d650:>+10.3f}{r_sap:>9.3f}{dsap:>+10.3f}')
        gene_rows.append({'gene': gene, 'n_p': n_p, 'n_b': n_b, 'auc_am': r_am, 'auc_650': r_650, 'auc_sap': r_sap, 'delta_650': d650, 'delta_sap': dsap})
    gene_df = pd.DataFrame(gene_rows)
    gene_df.to_csv('../results/path2_temporal_ood_per_gene.csv', index=False)
    if len(gene_df) > 0:
        print(f'\n  Mean Δ (ESM-2 650M − AM) on POST-AM: {gene_df['delta_650'].mean():+.4f}')
        print(f'  Mean Δ (SaProt − AM)     on POST-AM: {gene_df['delta_sap'].mean():+.4f}')
        pre = merged[~merged.post_AM]
        pre_deltas = []
        for gene in gene_df['gene']:
            sg = pre[pre.target_gene == gene]
            if sg['label'].sum() < 10 or (sg['label'] == 0).sum() < 10:
                continue
            y = sg['label'].values
            d650 = roc_auc_score(y, -sg['llr_esm2_650M'].values) - roc_auc_score(y, sg['am_score'].values)
            dsap = roc_auc_score(y, -sg['llr_saprot'].values) - roc_auc_score(y, sg['am_score'].values)
            pre_deltas.append({'gene': gene, 'delta_650_pre': d650, 'delta_sap_pre': dsap})
        if pre_deltas:
            pre_df = pd.DataFrame(pre_deltas)
            print(f'\n  Mean Δ (ESM-2 650M − AM) on PRE-AM:  {pre_df['delta_650_pre'].mean():+.4f}')
            print(f'  Mean Δ (SaProt − AM)     on PRE-AM:  {pre_df['delta_sap_pre'].mean():+.4f}')
            print(f'\n  KEY QUESTION: did pLM-AM gap CHANGE from pre-AM to post-AM?')
            merged_deltas = gene_df.merge(pre_df, on='gene')
            if len(merged_deltas) >= 3:
                stat, pval = stats.wilcoxon(merged_deltas['delta_650'], merged_deltas['delta_650_pre'])
                print(f'  Paired Wilcoxon (ESM-2 650M delta change): p = {pval:.4f}')
                stat, pval = stats.wilcoxon(merged_deltas['delta_sap'], merged_deltas['delta_sap_pre'])
                print(f'  Paired Wilcoxon (SaProt delta change):     p = {pval:.4f}')
if __name__ == '__main__':
    main()
