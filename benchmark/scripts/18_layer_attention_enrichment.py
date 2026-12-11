#!/usr/bin/env python3
"""18 layer attention enrichment"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from tqdm import tqdm

def load_attention_for_protein(model_dir, protein_id):
    f = model_dir / f'{protein_id}.npz'
    if not f.exists():
        return None
    data = np.load(f)
    return data['attention_per_layer']

def compute_layer_enrichment(model_name, model_dir, variants_df):
    print(f'\nProcessing {model_name}...')
    n_layers = None
    layer_pathogenic_attn = {}
    layer_benign_attn = {}
    skipped_genes = set()
    for gene, sub in tqdm(variants_df.groupby('target_gene'), desc=model_name):
        protein_id = f'{gene}_human'
        att = load_attention_for_protein(model_dir, protein_id)
        if att is None:
            skipped_genes.add(gene)
            continue
        if n_layers is None:
            n_layers = att.shape[0]
            for L in range(n_layers):
                layer_pathogenic_attn[L] = []
                layer_benign_attn[L] = []
        L_seq = att.shape[1]
        for _, v in sub.iterrows():
            pos = int(v['position'])
            if pos < 1 or pos > L_seq:
                continue
            for layer in range(n_layers):
                a = float(att[layer, pos - 1])
                if v['label'] == 1:
                    layer_pathogenic_attn[layer].append(a)
                else:
                    layer_benign_attn[layer].append(a)
    rows = []
    for layer in range(n_layers):
        p_vals = np.array(layer_pathogenic_attn[layer])
        b_vals = np.array(layer_benign_attn[layer])
        if len(p_vals) < 5 or len(b_vals) < 5:
            continue
        mean_p = p_vals.mean()
        mean_b = b_vals.mean()
        enrichment = mean_p / mean_b if mean_b > 0 else np.nan
        t, pval = stats.mannwhitneyu(p_vals, b_vals, alternative='greater')
        rows.append({'model': model_name, 'layer': layer, 'n_pathogenic': len(p_vals), 'n_benign': len(b_vals), 'mean_attn_pathogenic': mean_p, 'mean_attn_benign': mean_b, 'enrichment_ratio': enrichment, 'pvalue': pval, 'log10_pvalue': -np.log10(pval) if pval > 0 else 300})
    if skipped_genes:
        print(f'  Skipped genes (no attention data): {len(skipped_genes)}')
    return pd.DataFrame(rows)

def main():
    output_dir = Path('../results')
    variants = pd.read_csv(output_dir / 'llr_all_4models_shared.csv')
    print(f'Analyzing {len(variants)} variants across genes...')
    print(f'  Pathogenic: {variants['label'].sum()}')
    print(f'  Benign:     {(variants['label'] == 0).sum()}\n')
    results = []
    df = compute_layer_enrichment('ESM-2_150M', output_dir / 'esm2_150M_compact', variants)
    results.append(df)
    df = compute_layer_enrichment('ESM-2_650M', output_dir / 'esm2_650M_compact', variants)
    results.append(df)
    df = compute_layer_enrichment('SaProt', output_dir / 'saprot_compact', variants)
    results.append(df)
    df = compute_layer_enrichment('ProtT5', output_dir / 'prott5_compact', variants)
    results.append(df)
    all_results = pd.concat(results, ignore_index=True)
    out = output_dir / 'layer_attention_enrichment.csv'
    all_results.to_csv(out, index=False)
    print('\n' + '=' * 70)
    print('TOP 5 LAYERS PER MODEL (highest enrichment at pathogenic sites)')
    print('=' * 70)
    for model in all_results['model'].unique():
        sub = all_results[all_results['model'] == model].nlargest(5, 'enrichment_ratio')
        print(f'\n{model}:')
        for _, r in sub.iterrows():
            sig = '***' if r['pvalue'] < 0.001 else '**' if r['pvalue'] < 0.01 else '*' if r['pvalue'] < 0.05 else ''
            print(f'  Layer {int(r['layer']):2d}: enrichment={r['enrichment_ratio']:.3f}, p={r['pvalue']:.2e} {sig}')
    print(f'\n{'Model':15s} {'Best Layer':>10s} {'Max Enrichment':>16s}')
    for model in all_results['model'].unique():
        sub = all_results[all_results['model'] == model]
        best = sub.loc[sub['enrichment_ratio'].idxmax()]
        print(f'{model:15s} {int(best['layer']):>10d} {best['enrichment_ratio']:>16.3f}')
    print(f'\nOutput: {out}')
if __name__ == '__main__':
    main()
