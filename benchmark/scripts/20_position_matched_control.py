#!/usr/bin/env python3
"""20 position matched control"""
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
    models = {'ESM-2_150M': output_dir / 'esm2_150M_compact', 'ESM-2_650M': output_dir / 'esm2_650M_compact', 'SaProt': output_dir / 'saprot_compact', 'ProtT5': output_dir / 'prott5_compact'}
    rng = np.random.default_rng(SEED)
    all_rows = []
    for model_name, model_dir in models.items():
        print(f'\n{model_name}...')
        sample_f = list(model_dir.glob('TP53_human.npz'))[0]
        n_layers = np.load(sample_f)['attention_per_layer'].shape[0]
        p_attn = [[] for _ in range(n_layers)]
        b_attn = [[] for _ in range(n_layers)]
        r_attn = [[] for _ in range(n_layers)]
        for gene, sub in tqdm(variants.groupby('target_gene'), desc=model_name):
            f = model_dir / f'{gene}_human.npz'
            if not f.exists():
                continue
            att = np.load(f)['attention_per_layer']
            L_seq = att.shape[1]
            labeled_positions = set(sub['position'].astype(int).tolist())
            available = [p for p in range(1, L_seq + 1) if p not in labeled_positions]
            if len(available) == 0:
                continue
            for _, v in sub.iterrows():
                pos = int(v['position'])
                if pos < 1 or pos > L_seq:
                    continue
                n_sample = min(N_RANDOM, len(available))
                random_positions = rng.choice(available, size=n_sample, replace=False)
                for L in range(n_layers):
                    a = float(att[L, pos - 1])
                    if v['label'] == 1:
                        p_attn[L].append(a)
                    else:
                        b_attn[L].append(a)
                    for rp in random_positions:
                        r_attn[L].append(float(att[L, rp - 1]))
        for L in range(n_layers):
            p = np.array(p_attn[L])
            b = np.array(b_attn[L])
            r = np.array(r_attn[L])
            if len(p) < 10 or len(r) < 10:
                continue
            _, p_vs_r = stats.mannwhitneyu(p, r, alternative='greater')
            _, p_vs_b = stats.mannwhitneyu(p, b, alternative='greater') if len(b) > 10 else (0, 1.0)
            all_rows.append({'model': model_name, 'layer': L, 'mean_p': p.mean(), 'mean_b': b.mean() if len(b) > 0 else np.nan, 'mean_r': r.mean(), 'enrich_p_vs_r': p.mean() / r.mean() if r.mean() > 0 else np.nan, 'enrich_p_vs_b': p.mean() / b.mean() if len(b) > 0 and b.mean() > 0 else np.nan, 'pval_p_vs_r': p_vs_r, 'pval_p_vs_b': p_vs_b, 'n_p': len(p), 'n_b': len(b), 'n_r': len(r)})
    df = pd.DataFrame(all_rows)
    df.to_csv(output_dir / 'layer_enrichment_with_control.csv', index=False)
    print('\n' + '=' * 75)
    print('LAYER ENRICHMENT: pathogenic vs RANDOM-MATCHED control')
    print('=' * 75)
    print(f'{'Model':12s} {'Layer':>5s} {'P/R':>6s} {'P/B':>6s} {'p(P>R)':>10s} {'p(P>B)':>10s}')
    for model in df['model'].unique():
        sub = df[df['model'] == model].copy()
        bonf = 0.05 / len(sub)
        top = sub.nlargest(3, 'enrich_p_vs_r')
        for _, r in top.iterrows():
            sig_r = '***' if r['pval_p_vs_r'] < bonf else 'ns' if r['pval_p_vs_r'] > 0.05 else '*'
            sig_b = '***' if r['pval_p_vs_b'] < bonf else 'ns' if r['pval_p_vs_b'] > 0.05 else '*'
            print(f'  {model:10s} {int(r['layer']):>5d} {r['enrich_p_vs_r']:>6.3f} {r['enrich_p_vs_b']:>6.3f} {r['pval_p_vs_r']:>10.2e}{sig_r:>3s} {r['pval_p_vs_b']:>10.2e}{sig_b:>3s}')
    print('\nInterpretation:')
    print('  P/R > 1.2 with p<<Bonferroni: cancer-specific attention signal (REAL)')
    print('  P/R ~ 1.0:                    attention to functional regions generally (NOT specific)')
    print('  P/B > 1 but P/R ~ 1:          benign variants happen to be in low-attention regions')
    print(f'\nOutput: ../results/layer_enrichment_with_control.csv')
if __name__ == '__main__':
    main()
