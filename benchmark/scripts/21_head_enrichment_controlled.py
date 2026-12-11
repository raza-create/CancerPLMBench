#!/usr/bin/env python3
"""21 head enrichment controlled"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from tqdm import tqdm
N_RANDOM = 5
SEED = 42

def main():
    output_dir = Path('../results')
    variants = pd.read_csv(output_dir / 'llr_all_4models_shared.csv')
    models = {'ESM-2_150M': (output_dir / 'esm2_150M_compact', 30, 20), 'ESM-2_650M': (output_dir / 'esm2_650M_compact', 33, 20), 'SaProt': (output_dir / 'saprot_compact', 33, 20), 'ProtT5': (output_dir / 'prott5_compact', 24, 32)}
    rng = np.random.default_rng(SEED)
    all_rows = []
    for model_name, (model_dir, n_layers, n_heads) in models.items():
        print(f'\n{model_name}: {n_layers}L x {n_heads}H = {n_layers * n_heads} heads')
        p_attn = [[[] for _ in range(n_heads)] for _ in range(n_layers)]
        r_attn = [[[] for _ in range(n_heads)] for _ in range(n_layers)]
        for gene, sub in tqdm(variants.groupby('target_gene'), desc=model_name):
            f = model_dir / f'{gene}_human.npz'
            if not f.exists():
                continue
            att = np.load(f)['attention_per_head']
            L_seq = att.shape[2]
            labeled = set(sub['position'].astype(int).tolist())
            available = [p for p in range(1, L_seq + 1) if p not in labeled]
            if not available:
                continue
            path_sub = sub[sub['label'] == 1]
            for _, v in path_sub.iterrows():
                pos = int(v['position'])
                if pos < 1 or pos > L_seq:
                    continue
                n_s = min(N_RANDOM, len(available))
                rps = rng.choice(available, size=n_s, replace=False)
                for L in range(n_layers):
                    for H in range(n_heads):
                        p_attn[L][H].append(float(att[L, H, pos - 1]))
                        for rp in rps:
                            r_attn[L][H].append(float(att[L, H, rp - 1]))
        for L in range(n_layers):
            for H in range(n_heads):
                p = np.array(p_attn[L][H])
                r = np.array(r_attn[L][H])
                if len(p) < 10 or len(r) < 10:
                    continue
                mp, mr = (p.mean(), r.mean())
                enr = mp / mr if mr > 0 else np.nan
                _, pval = stats.mannwhitneyu(p, r, alternative='greater')
                all_rows.append({'model': model_name, 'layer': L, 'head': H, 'mean_p': mp, 'mean_r': mr, 'enrich_p_vs_r': enr, 'pvalue': pval, 'n_p': len(p), 'n_r': len(r)})
    df = pd.DataFrame(all_rows)
    df.to_csv(output_dir / 'head_enrichment_controlled.csv', index=False)
    print('\n' + '=' * 75)
    print("TOP 10 'CANCER HEADS' PER MODEL (pathogenic vs random, Bonferroni-significant)")
    print('=' * 75)
    for model in df['model'].unique():
        sub = df[df['model'] == model].copy()
        bonf = 0.05 / len(sub)
        sig = sub[sub['pvalue'] < bonf]
        top = sig.nlargest(10, 'enrich_p_vs_r')
        print(f'\n{model} (Bonferroni p<{bonf:.2e}, {len(sig)}/{len(sub)} sig heads):')
        for _, r in top.iterrows():
            print(f'  L{int(r['layer']):2d} H{int(r['head']):2d}: enrich={r['enrich_p_vs_r']:.3f}, p={r['pvalue']:.1e}')
    print('\nSummary: number of significant cancer-attending heads per model')
    for model in df['model'].unique():
        sub = df[df['model'] == model]
        bonf = 0.05 / len(sub)
        sig_count = (sub['pvalue'] < bonf).sum()
        print(f'  {model:12s}: {sig_count}/{len(sub)} heads ({100 * sig_count / len(sub):.1f}%)')
    print(f'\nOutput: ../results/head_enrichment_controlled.csv')
if __name__ == '__main__':
    main()
