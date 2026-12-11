#!/usr/bin/env python3
"""23 head enrichment conservation matched"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from tqdm import tqdm
N_CONTROL = 5
CONS_BANDWIDTH = 0.5
SEED = 42

def find_conservation_matched(cons_array, target_pos, target_cons, n, exclude_set, bandwidth):
    candidates = []
    L = len(cons_array)
    for p in range(L):
        pos = p + 1
        if pos in exclude_set:
            continue
        if np.isnan(cons_array[p]):
            continue
        if abs(cons_array[p] - target_cons) <= bandwidth:
            candidates.append(pos)
    return candidates

def main():
    output_dir = Path('../results')
    variants = pd.read_csv(output_dir / 'llr_all_4models_shared.csv')
    cons_dir = output_dir / 'conservation_proxy'
    print('Loading conservation data...')
    cons_map = {}
    for f in cons_dir.glob('*.npy'):
        gene = f.stem.replace('_human', '')
        cons_map[gene] = np.load(f)
    print(f'Loaded conservation for {len(cons_map)} genes')
    variants = variants[variants['target_gene'].isin(cons_map)].copy()
    print(f'Variants in usable genes: {len(variants)} (P={variants['label'].sum()}, B={(variants['label'] == 0).sum()})')
    models = {'ESM-2_150M': (output_dir / 'esm2_150M_compact', 30, 20), 'ESM-2_650M': (output_dir / 'esm2_650M_compact', 33, 20), 'SaProt': (output_dir / 'saprot_compact', 33, 20), 'ProtT5': (output_dir / 'prott5_compact', 24, 32)}
    rng = np.random.default_rng(SEED)
    all_rows = []
    print('\nFinding conservation-matched controls per pathogenic variant...')
    matched_controls = {}
    matched_failures = 0
    matched_success = 0
    for gene, sub in tqdm(variants.groupby('target_gene')):
        cons = cons_map[gene]
        labeled_pos = set(sub['position'].astype(int).tolist())
        path_sub = sub[sub['label'] == 1]
        for _, v in path_sub.iterrows():
            pos = int(v['position'])
            if pos < 1 or pos > len(cons):
                continue
            target_cons = cons[pos - 1]
            if np.isnan(target_cons):
                matched_failures += 1
                continue
            candidates = find_conservation_matched(cons, pos, target_cons, N_CONTROL, labeled_pos, CONS_BANDWIDTH)
            if len(candidates) < N_CONTROL:
                for bw in [1.0, 1.5, 2.0]:
                    candidates = find_conservation_matched(cons, pos, target_cons, N_CONTROL, labeled_pos, bw)
                    if len(candidates) >= N_CONTROL:
                        break
            if len(candidates) >= 1:
                n_sample = min(N_CONTROL, len(candidates))
                chosen = rng.choice(candidates, size=n_sample, replace=False)
                matched_controls[gene, pos] = list(chosen)
                matched_success += 1
            else:
                matched_failures += 1
    print(f'  Matched: {matched_success} pathogenic variants')
    print(f'  Failed:  {matched_failures}')
    for model_name, (model_dir, n_layers, n_heads) in models.items():
        print(f'\n{model_name}: {n_layers}L x {n_heads}H')
        p_attn = [[[] for _ in range(n_heads)] for _ in range(n_layers)]
        c_attn = [[[] for _ in range(n_heads)] for _ in range(n_layers)]
        for gene, sub in tqdm(variants.groupby('target_gene'), desc=model_name):
            f = model_dir / f'{gene}_human.npz'
            if not f.exists():
                continue
            att = np.load(f)['attention_per_head']
            L_seq = att.shape[2]
            path_sub = sub[sub['label'] == 1]
            for _, v in path_sub.iterrows():
                pos = int(v['position'])
                if pos < 1 or pos > L_seq:
                    continue
                key = (gene, pos)
                if key not in matched_controls:
                    continue
                for L in range(n_layers):
                    for H in range(n_heads):
                        p_attn[L][H].append(float(att[L, H, pos - 1]))
                        for cp in matched_controls[key]:
                            if cp <= L_seq:
                                c_attn[L][H].append(float(att[L, H, cp - 1]))
        for L in range(n_layers):
            for H in range(n_heads):
                p = np.array(p_attn[L][H])
                c = np.array(c_attn[L][H])
                if len(p) < 10 or len(c) < 10:
                    continue
                mp, mc = (p.mean(), c.mean())
                enr = mp / mc if mc > 0 else np.nan
                _, pval = stats.mannwhitneyu(p, c, alternative='greater')
                all_rows.append({'model': model_name, 'layer': L, 'head': H, 'mean_p': mp, 'mean_control': mc, 'enrich_p_vs_matched': enr, 'pvalue': pval, 'n_p': len(p), 'n_c': len(c)})
    df = pd.DataFrame(all_rows)
    df.to_csv(output_dir / 'head_enrichment_conservation_matched.csv', index=False)
    print('\n' + '=' * 75)
    print('HEADS THAT SURVIVE CONSERVATION-MATCHED CONTROL')
    print('=' * 75)
    for model in df['model'].unique():
        sub = df[df['model'] == model].copy()
        bonf = 0.05 / len(sub)
        sig = sub[sub['pvalue'] < bonf]
        top = sig.nlargest(10, 'enrich_p_vs_matched')
        print(f'\n{model} (Bonferroni p<{bonf:.2e}, {len(sig)}/{len(sub)} sig heads)')
        if len(top) > 0:
            print(f'{'  Top heads':40s} {'enrich':>7s} {'p-value':>10s}')
            for _, r in top.iterrows():
                print(f'  L{int(r['layer']):2d} H{int(r['head']):2d}                              {r['enrich_p_vs_matched']:7.3f} {r['pvalue']:10.1e}')
    print('\n' + '=' * 75)
    print('FRACTION OF HEADS THAT SURVIVE CONTROL (drop from ~80% means good)')
    print('=' * 75)
    for model in df['model'].unique():
        sub = df[df['model'] == model]
        bonf = 0.05 / len(sub)
        sig_count = (sub['pvalue'] < bonf).sum()
        meaningful = ((sub['pvalue'] < bonf) & (sub['enrich_p_vs_matched'] > 1.2)).sum()
        print(f'  {model:12s}: {sig_count}/{len(sub)} sig ({100 * sig_count / len(sub):.0f}%) | {meaningful}/{len(sub)} with enrich>1.2 ({100 * meaningful / len(sub):.0f}%)')
    print(f'\nOutput: ../results/head_enrichment_conservation_matched.csv')
if __name__ == '__main__':
    main()
