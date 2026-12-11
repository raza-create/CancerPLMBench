#!/usr/bin/env python3
"""17 benchmark alphamissense"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score
from tqdm import tqdm

def bootstrap_auc(y, score, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], score[idx]))
    a = np.array(aucs)
    return (a.mean(), np.percentile(a, 2.5), np.percentile(a, 97.5))

def load_am_scores(am_dir, uniprot_id):
    f = am_dir / f'{uniprot_id}_AM.csv'
    if not f.exists():
        return None
    try:
        df = pd.read_csv(f)
        return df
    except Exception:
        return None

def main():
    data_dir = Path('../data')
    output_dir = Path('../results')
    m4 = pd.read_csv(output_dir / 'llr_all_4models_shared.csv')
    seq_meta = pd.read_csv(data_dir / 'sequence_metadata.csv')
    gene_to_uniprot = dict(zip(seq_meta['gene_symbol'], seq_meta['human_uniprot']))
    am_dir = data_dir / 'alphamissense_scores'
    print('Looking up AlphaMissense scores for variants...')
    am_scores = []
    am_class = []
    am_cache = {}
    for _, row in tqdm(m4.iterrows(), total=len(m4)):
        gene = row['target_gene']
        variant = row['variant_id']
        uniprot = gene_to_uniprot.get(gene)
        if not uniprot:
            am_scores.append(np.nan)
            am_class.append(None)
            continue
        if uniprot not in am_cache:
            am_cache[uniprot] = load_am_scores(am_dir, uniprot)
        am_df = am_cache[uniprot]
        if am_df is None:
            am_scores.append(np.nan)
            am_class.append(None)
            continue
        hit = am_df[am_df['protein_variant'] == variant]
        if len(hit) == 0:
            am_scores.append(np.nan)
            am_class.append(None)
            continue
        am_scores.append(hit.iloc[0]['am_pathogenicity'])
        am_class.append(hit.iloc[0]['am_class'])
    m4['am_score'] = am_scores
    m4['am_class'] = am_class
    m5 = m4[m4['am_score'].notna()].copy()
    print(f'\nVariants with AM scores: {len(m5)} / {len(m4)}')
    print(f'  Pathogenic: {m5['label'].sum()}, Benign: {(m5['label'] == 0).sum()}\n')
    if len(m5) == 0:
        print('No AM scores found. Check file format.')
        return
    y = m5['label'].values
    print(f'{'Method':18s} {'ROC-AUC':>8s}  {'95% CI':>16s}  {'PR-AUC':>8s}')
    methods = [('ESM-2 150M', -m5['llr_esm2_150M'].values), ('ESM-2 650M', -m5['llr_esm2_650M'].values), ('ESM-1v', -m5['llr_esm1v'].values), ('SaProt', -m5['llr_saprot'].values), ('AlphaMissense', m5['am_score'].values)]
    for name, scores in methods:
        auc = roc_auc_score(y, scores)
        mean_a, lo, hi = bootstrap_auc(y, scores)
        pr = average_precision_score(y, scores)
        print(f'{name:18s} {auc:8.4f}  [{lo:.3f}, {hi:.3f}]  {pr:8.4f}')
    m5.to_csv(output_dir / 'benchmark_5methods.csv', index=False)
    print(f'\nSaved: ../results/benchmark_5methods.csv')
if __name__ == '__main__':
    main()
