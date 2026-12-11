#!/usr/bin/env python3
"""29 full delong matrix"""
import sys
sys.path.insert(0, '.')
exec(open('28_paired_delong.py').read().split('if __name__')[0])
import pandas as pd
import numpy as np
from itertools import combinations
df = pd.read_csv('../results/all_methods_merged.csv')
methods = [('AlphaMissense', 'am_score', 1), ('SaProt', 'llr_saprot', -1), ('REVEL', 'revel', 1), ('ESM-2 650M', 'llr_esm2_650M', -1), ('CADD', 'cadd_phred', 1), ('SIFT', 'sift', 1), ('PolyPhen-2', 'polyphen2', 1), ('ESM-2 150M', 'llr_esm2_150M', -1), ('ESM-1v', 'llr_esm1v', -1), ('EVE', 'eve', 1)]
cols = [c for _, c, _ in methods]
shared = df.dropna(subset=cols).copy()
y = shared['label'].values.astype(int)
scores = {name: sign * shared[col].values for name, col, sign in methods}
names = [m[0] for m in methods]
n_methods = len(names)
rows = []
diff_mat = pd.DataFrame(np.zeros((n_methods, n_methods)), index=names, columns=names)
p_mat = pd.DataFrame(np.ones((n_methods, n_methods)), index=names, columns=names)
print(f'Full DeLong matrix on n={len(shared)} shared variants')
print(f'{'A vs B':<35s}{'AUC A':>8s}{'AUC B':>8s}{'  diff':>8s}{'  DeLong p':>14s}')
for a, b in combinations(names, 2):
    auc_a, auc_b, p = delong_roc_test(y, scores[a], scores[b])
    diff = auc_a - auc_b
    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
    print(f'  {a + ' vs ' + b:<33s}{auc_a:>8.4f}{auc_b:>8.4f}{diff:>+8.4f}{p:>14.2e} {sig}')
    rows.append({'method_a': a, 'method_b': b, 'auc_a': auc_a, 'auc_b': auc_b, 'diff_a_minus_b': diff, 'delong_p': p})
    diff_mat.loc[a, b] = diff
    diff_mat.loc[b, a] = -diff
    p_mat.loc[a, b] = p
    p_mat.loc[b, a] = p
long_df = pd.DataFrame(rows)
long_df.to_csv('../results/paired_delong_all_pairs.csv', index=False)
diff_mat.to_csv('../results/delong_diff_matrix.csv')
p_mat.to_csv('../results/delong_pvalue_matrix.csv')
bonf = 0.05 / 45
n_sig = (long_df['delong_p'] < bonf).sum()
print(f'\nTotal pairs: {len(long_df)}')
print(f'Bonferroni threshold (alpha=0.05/45): {bonf:.4e}')
print(f'Bonferroni-significant pairs: {n_sig}/{len(long_df)}')

def fmt_p(p):
    if p == 0 or p < 1e-300:
        return '$<10^{-16}$'
    if p < 0.001:
        return f'${p:.1e}$'.replace('e-0', 'e-').replace('e-', '\\times 10^{-') + '}'
    if p < 0.01:
        return f'${p:.3f}$'
    return f'${p:.3f}$'

def fmt_p_simple(p):
    if p == 0 or p < 1e-300:
        return '$<10^{-16}$'
    if p < 0.0001:
        mantissa, exp = f'{p:.1e}'.split('e')
        return f'${mantissa}\\times10^{{{int(exp)}}}$'
    return f'${p:.3f}$'

def sig_marker(p):
    if p < 0.001:
        return '***'
    elif p < 0.01:
        return '**'
    elif p < 0.05:
        return '*'
    return 'ns'
auc_order = {n: roc_auc_score(y, scores[n]) for n in names}
long_df['auc_a_val'] = long_df['method_a'].map(auc_order)
long_df['auc_b_val'] = long_df['method_b'].map(auc_order)

def order_pair(row):
    if row['auc_a_val'] < row['auc_b_val']:
        return pd.Series({'method_a': row['method_b'], 'method_b': row['method_a'], 'auc_a': row['auc_b'], 'auc_b': row['auc_a'], 'diff_a_minus_b': -row['diff_a_minus_b'], 'delong_p': row['delong_p']})
    return pd.Series({'method_a': row['method_a'], 'method_b': row['method_b'], 'auc_a': row['auc_a'], 'auc_b': row['auc_b'], 'diff_a_minus_b': row['diff_a_minus_b'], 'delong_p': row['delong_p']})
sorted_df = long_df.apply(order_pair, axis=1).sort_values(['method_a', 'delong_p'], key=lambda c: c.map(auc_order) if c.name == 'method_a' else c, ascending=[False, True])
with open('../results/supplementary_table_S3.tex', 'w') as f:
    f.write('\\begin{table}[h]\n\\centering\n\\caption{\\textbf{Supplementary Table S3.} Full pairwise paired DeLong tests for all 45 method pairs on the fully shared CancerPLMBench subset ($n=2{,}080$). Method A is the higher-AUC method of each pair. $\\Delta$AUC = AUC(A) $-$ AUC(B). Two-sided $p$-values. Bonferroni-corrected threshold: $\\alpha = 0.05/45 = 1.11\\times10^{-3}$. Significance: *** $p<0.001$; ** $p<0.01$; * $p<0.05$; ns = not significant.}\n\\label{tab:delong_full}\n\\small\n\\begin{tabular}{llrrrl}\n\\toprule\nMethod A & Method B & AUC A & AUC B & $\\Delta$AUC & DeLong $p$ \\\\\n\\midrule\n')
    for _, r in sorted_df.iterrows():
        sig = sig_marker(r['delong_p'])
        f.write(f'{r['method_a']} & {r['method_b']} & {r['auc_a']:.4f} & {r['auc_b']:.4f} & ${r['diff_a_minus_b']:+.4f}$ & {fmt_p_simple(r['delong_p'])} {sig} \\\\\n')
    f.write('\\bottomrule\n\\end{tabular}\n\\end{table}\n')
print(f'\nOutputs:')
print(f'  ../results/paired_delong_all_pairs.csv')
print(f'  ../results/delong_diff_matrix.csv')
print(f'  ../results/delong_pvalue_matrix.csv')
print(f'  ../results/supplementary_table_S3.tex')
