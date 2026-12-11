#!/usr/bin/env python3
"""30 attention protein level"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from tqdm import tqdm
N_CONTROL = 5
CONS_BANDWIDTH = 0.5
SEED = 42

def find_conservation_matched(cons_array, target_cons, exclude_set, bandwidth):
    candidates = []
    for p in range(len(cons_array)):
        pos = p + 1
        if pos in exclude_set or np.isnan(cons_array[p]):
            continue
        if abs(cons_array[p] - target_cons) <= bandwidth:
            candidates.append(pos)
    return candidates

def main():
    output_dir = Path('../results')
    variants = pd.read_csv(output_dir / 'llr_all_4models_shared.csv')
    cons_dir = output_dir / 'conservation_proxy'
    cons_map = {}
    for f in cons_dir.glob('*.npy'):
        gene = f.stem.replace('_human', '')
        cons_map[gene] = np.load(f)
    variants = variants[variants['target_gene'].isin(cons_map)].copy()
    models = {'ESM-2_150M': (output_dir / 'esm2_150M_compact', 30), 'ESM-2_650M': (output_dir / 'esm2_650M_compact', 33), 'SaProt': (output_dir / 'saprot_compact', 33), 'ProtT5': (output_dir / 'prott5_compact', 24)}
    rng = np.random.default_rng(SEED)
    matched_controls = {}
    for gene, sub in variants.groupby('target_gene'):
        cons = cons_map[gene]
        labeled_pos = set(sub['position'].astype(int).tolist())
        path_sub = sub[sub['label'] == 1]
        for _, v in path_sub.iterrows():
            pos = int(v['position'])
            if pos < 1 or pos > len(cons):
                continue
            target_cons = cons[pos - 1]
            if np.isnan(target_cons):
                continue
            for bw in [CONS_BANDWIDTH, 1.0, 1.5, 2.0]:
                candidates = find_conservation_matched(cons, target_cons, labeled_pos, bw)
                if len(candidates) >= 1:
                    n_s = min(N_CONTROL, len(candidates))
                    matched_controls[gene, pos] = list(rng.choice(candidates, size=n_s, replace=False))
                    break
    all_rows = []
    for model_name, (model_dir, n_layers) in models.items():
        print(f'\n{model_name}: protein-level analysis...')
        protein_summaries = [[] for _ in range(n_layers)]
        for gene, sub in variants.groupby('target_gene'):
            f = model_dir / f'{gene}_human.npz'
            if not f.exists():
                continue
            att = np.load(f)['attention_per_layer']
            L_seq = att.shape[1]
            path_sub = sub[sub['label'] == 1]
            for L in range(n_layers):
                path_vals = []
                ctrl_vals = []
                for _, v in path_sub.iterrows():
                    pos = int(v['position'])
                    if pos < 1 or pos > L_seq:
                        continue
                    key = (gene, pos)
                    if key not in matched_controls:
                        continue
                    path_vals.append(float(att[L, pos - 1]))
                    for cp in matched_controls[key]:
                        if cp <= L_seq:
                            ctrl_vals.append(float(att[L, cp - 1]))
                if len(path_vals) >= 3 and len(ctrl_vals) >= 3:
                    protein_summaries[L].append({'gene': gene, 'mean_path': np.mean(path_vals), 'mean_ctrl': np.mean(ctrl_vals), 'n_path': len(path_vals), 'n_ctrl': len(ctrl_vals)})
        for L in range(n_layers):
            summaries = protein_summaries[L]
            if len(summaries) < 5:
                continue
            mp = np.array([s['mean_path'] for s in summaries])
            mc = np.array([s['mean_ctrl'] for s in summaries])
            diffs = mp - mc
            try:
                stat, pval = stats.wilcoxon(mp, mc, alternative='greater')
            except ValueError:
                pval = 1.0
            ratios = mp / mc
            ratios = ratios[~np.isnan(ratios) & (mc > 0)]
            median_ratio = np.median(ratios) if len(ratios) > 0 else np.nan
            all_rows.append({'model': model_name, 'layer': L, 'n_proteins': len(summaries), 'median_enrichment_ratio': median_ratio, 'mean_diff': diffs.mean(), 'wilcoxon_p': pval})
    df = pd.DataFrame(all_rows)
    df.to_csv(output_dir / 'attention_protein_level.csv', index=False)
    print('\n' + '=' * 78)
    print('PROTEIN-LEVEL ATTENTION ANALYSIS (cluster-aware)')
    print('=' * 78)
    for model in df['model'].unique():
        sub = df[df['model'] == model].copy()
        n_tests = len(sub)
        bonf = 0.05 / n_tests
        sig = sub[sub['wilcoxon_p'] < bonf]
        print(f'\n{model} ({n_tests} layers, Bonferroni p < {bonf:.4f}):')
        print(f'  {sig.shape[0]} / {n_tests} layers significant after correction')
        top3 = sub.nlargest(3, 'median_enrichment_ratio')
        print(f'  Top 3 layers by median enrichment:')
        for _, r in top3.iterrows():
            sig_mark = '***' if r['wilcoxon_p'] < 0.001 else '**' if r['wilcoxon_p'] < 0.01 else '*' if r['wilcoxon_p'] < 0.05 else 'ns'
            survives = ' [Bonf-sig]' if r['wilcoxon_p'] < bonf else ''
            print(f'    Layer {int(r['layer']):2d}: median ratio = {r['median_enrichment_ratio']:.3f}, n={int(r['n_proteins'])} proteins, Wilcoxon p={r['wilcoxon_p']:.3e} {sig_mark}{survives}')
    print(f'\nOutput: {output_dir / 'attention_protein_level.csv'}')
if __name__ == '__main__':
    main()
