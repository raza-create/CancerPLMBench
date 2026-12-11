#!/usr/bin/env python3
"""Generate Figure 2 for CancerPLMBench manuscript (polished version)."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from pathlib import Path
RESULTS_DIR = Path('/home/raza/p53_family_analysis/benchmark/results')
OUTPUT_DIR = Path('/home/raza/p53_family_analysis/manuscript/figures')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
COLOR_AM = '#B22222'
COLOR_SAPROT = '#1B9E77'
COLOR_REVEL = '#1F4E79'
COLOR_ESM650 = '#5B9BD5'
COLOR_ESM150 = '#A5C5E5'
COLOR_ESM1V = '#7B9DC4'
COLOR_CLASSICAL = '#888888'
COLOR_PROTT5 = '#8B6BB1'
METHOD_COLORS = {'AlphaMissense': COLOR_AM, 'SaProt': COLOR_SAPROT, 'REVEL': COLOR_REVEL, 'ESM-2 650M': COLOR_ESM650, 'ESM-2 150M': COLOR_ESM150, 'ESM-1v': COLOR_ESM1V, 'CADD': COLOR_CLASSICAL, 'SIFT': COLOR_CLASSICAL, 'PolyPhen-2': COLOR_CLASSICAL, 'EVE': COLOR_CLASSICAL, 'ProtT5': COLOR_PROTT5}
TIER1_BG = '#FFE4E1'
TIER2_BG = '#E0F2F0'
TIER3_BG = '#F0F0F0'

def compute_panelA_data(seed=42, n_boot=1000):
    np.random.seed(seed)
    df = pd.read_csv(RESULTS_DIR / 'all_methods_merged.csv')
    methods = {'AlphaMissense': ('am_score', 1), 'SaProt': ('llr_saprot', -1), 'REVEL': ('revel', 1), 'ESM-2 650M': ('llr_esm2_650M', -1), 'CADD': ('cadd_phred', 1), 'SIFT': ('sift', 1), 'PolyPhen-2': ('polyphen2', 1), 'ESM-2 150M': ('llr_esm2_150M', -1), 'ESM-1v': ('llr_esm1v', -1), 'EVE': ('eve', 1)}
    score_cols = [m[0] for m in methods.values()]
    mask = df[score_cols].notna().all(axis=1)
    shared = df[mask].copy()
    results = []
    for name, (col, sign) in methods.items():
        s = sign * shared[col].values
        y = shared['label'].values
        auc_point = roc_auc_score(y, s)
        idx = np.arange(len(y))
        aucs = []
        for _ in range(n_boot):
            b = np.random.choice(idx, size=len(idx), replace=True)
            if len(np.unique(y[b])) < 2:
                continue
            aucs.append(roc_auc_score(y[b], s[b]))
        ci = np.percentile(aucs, [2.5, 97.5])
        results.append({'method': name, 'auc': auc_point, 'ci_lo': ci[0], 'ci_hi': ci[1]})
    return (pd.DataFrame(results), len(shared), int((shared['label'] == 1).sum()), int((shared['label'] == 0).sum()))

def draw_panelA(ax, df_a, n_total, n_p, n_b):
    tier1 = ['AlphaMissense']
    tier2 = ['SaProt', 'REVEL', 'ESM-2 650M']
    tier3 = ['CADD', 'SIFT', 'PolyPhen-2', 'ESM-2 150M', 'ESM-1v', 'EVE']
    df_a = df_a.set_index('method').loc[tier1 + tier2 + tier3].reset_index()
    n_methods = len(df_a)
    y_pos = np.arange(n_methods)[::-1]
    ax.axhspan(y_pos[0] - 0.5, y_pos[0] + 0.5, facecolor=TIER1_BG, alpha=0.6, zorder=0)
    ax.axhspan(y_pos[3] - 0.5, y_pos[1] + 0.5, facecolor=TIER2_BG, alpha=0.6, zorder=0)
    ax.axhspan(y_pos[-1] - 0.5, y_pos[4] + 0.5, facecolor=TIER3_BG, alpha=0.5, zorder=0)
    for i, (_, row) in enumerate(df_a.iterrows()):
        m = row['method']
        color = METHOD_COLORS[m]
        ax.errorbar(row['auc'], y_pos[i], xerr=[[row['auc'] - row['ci_lo']], [row['ci_hi'] - row['auc']]], fmt='o', color=color, markersize=8, capsize=4, capthick=1.2, elinewidth=1.5, zorder=3)
        ax.text(1.005, y_pos[i], f'{row['auc']:.3f} [{row['ci_lo']:.3f}-{row['ci_hi']:.3f}]', fontsize=9, va='center', ha='left')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_a['method'], fontsize=10)
    ax.set_xlim(0.78, 1.06)
    ax.set_xticks([0.8, 0.85, 0.9, 0.95, 1.0])
    ax.set_xlabel('ROC-AUC (95% bootstrap CI)', fontsize=10)
    ax.set_title(f'Benchmark performance: 10 methods on fully-shared subset\n(n = {n_total} variants; {n_p} pathogenic, {n_b} benign)', fontsize=11, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.text(1.055, y_pos[0], 'Tier 1', fontsize=8, fontweight='bold', va='center', ha='left', color='#8B0000', transform=ax.get_yaxis_transform())
    ax.text(1.055, np.mean(y_pos[1:4]), 'Tier 2', fontsize=8, fontweight='bold', va='center', ha='left', color='#0F5D4D', transform=ax.get_yaxis_transform())
    ax.text(1.055, np.mean(y_pos[4:]), 'Tier 3', fontsize=8, fontweight='bold', va='center', ha='left', color='#555555', transform=ax.get_yaxis_transform())

def draw_panelB(ax):
    df = pd.read_csv(RESULTS_DIR / 'path2_temporal_ood.csv')
    methods = ['AlphaMissense', 'SaProt', 'ESM-2 650M', 'ESM-2 150M', 'ESM-1v']
    x = np.arange(len(methods))
    width = 0.35
    pre_aucs, pre_los, pre_his = ([], [], [])
    post_aucs, post_los, post_his = ([], [], [])
    for m in methods:
        r_pre = df[(df['method'] == m) & (df['stratum'] == 'PRE-AM')].iloc[0]
        r_post = df[(df['method'] == m) & (df['stratum'] == 'POST-AM')].iloc[0]
        pre_aucs.append(r_pre['auc'])
        pre_los.append(r_pre['auc'] - r_pre['ci_lo'])
        pre_his.append(r_pre['ci_hi'] - r_pre['auc'])
        post_aucs.append(r_post['auc'])
        post_los.append(r_post['auc'] - r_post['ci_lo'])
        post_his.append(r_post['ci_hi'] - r_post['auc'])
    colors = [METHOD_COLORS[m] for m in methods]
    ax.bar(x - width / 2, pre_aucs, width, yerr=[pre_los, pre_his], color=colors, alpha=0.55, capsize=3, edgecolor='black', linewidth=0.5, error_kw={'linewidth': 1.0})
    ax.bar(x + width / 2, post_aucs, width, yerr=[post_los, post_his], color=colors, alpha=1.0, capsize=3, edgecolor='black', linewidth=0.5, error_kw={'linewidth': 1.0})
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=9, rotation=15, ha='right')
    ax.set_ylim(0.78, 1.0)
    ax.set_ylabel('ROC-AUC', fontsize=10)
    ax.set_title('Performance stability: variants stratified by\nClinVar LastEvaluated date relative to Sep 2023', fontsize=11, fontweight='bold')
    legend_pre = plt.Rectangle((0, 0), 1, 1, facecolor='#BBBBBB', alpha=0.55, edgecolor='black', linewidth=0.5)
    legend_post = plt.Rectangle((0, 0), 1, 1, facecolor='#666666', alpha=1.0, edgecolor='black', linewidth=0.5)
    ax.legend([legend_pre, legend_post], ['Pre-AM (n=967, lighter)', 'Post-AM (n=1,748, darker)'], loc='lower right', fontsize=8, frameon=True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.annotate('AM Delta = +0.001\n(essentially unchanged)', xy=(0, 0.985), xytext=(0.7, 0.965), fontsize=8, color=COLOR_AM, ha='left', arrowprops=dict(arrowstyle='->', color=COLOR_AM, lw=0.8))
    ax.text(0.5, -0.3, 'Per-gene Wilcoxon: ESM-2 650M p=1.00; SaProt p=0.50 (no significant change)', transform=ax.transAxes, fontsize=7.5, style='italic', color='#555555', ha='center')

def draw_panelC(ax):
    df = pd.read_csv(RESULTS_DIR / 'path2_temporal_ood_per_gene.csv')
    qual = df[(df['n_p'] >= 20) & (df['n_b'] >= 20)].copy()
    qual = qual.sort_values('n_p', ascending=False).reset_index(drop=True)
    methods = ['AlphaMissense', 'ESM-2 650M', 'SaProt']
    col_map = {'AlphaMissense': 'auc_am', 'ESM-2 650M': 'auc_650', 'SaProt': 'auc_sap'}
    data = np.array([[qual.iloc[i][col_map[m]] for m in methods] for i in range(len(qual))])
    im = ax.imshow(data, cmap='YlOrRd', aspect='auto', vmin=0.75, vmax=1.0)
    for i in range(len(qual)):
        for j in range(len(methods)):
            val = data[i, j]
            color = 'white' if val > 0.92 else 'black'
            ax.text(j, i, f'{val:.3f}', ha='center', va='center', fontsize=9, color=color, fontweight='bold')
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, fontsize=9)
    ax.set_yticks(range(len(qual)))
    ax.set_yticklabels([f'{r['gene']}\n(nP={int(r['n_p'])}, nB={int(r['n_b'])})' for _, r in qual.iterrows()], fontsize=8.5)
    ax.set_title(f'Per-gene ROC-AUC on post-AM variants\n(n = {len(qual)} genes with >=20 P and >=20 B)', fontsize=11, fontweight='bold')
    cbar = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
    cbar.set_label('ROC-AUC', fontsize=9)
    cbar.ax.tick_params(labelsize=8)

def draw_panelD(parent_ax, fig):
    df = pd.read_csv(RESULTS_DIR / 'attention_protein_level.csv')
    models_info = [('ESM-2_150M', 'ESM-2 150M', COLOR_ESM150, 30, 9), ('ESM-2_650M', 'ESM-2 650M', COLOR_ESM650, 33, 10), ('SaProt', 'SaProt', COLOR_SAPROT, 33, 17), ('ProtT5', 'ProtT5', COLOR_PROTT5, 24, 7)]
    parent_ax.axis('off')
    bbox = parent_ax.get_position()
    gap_x = 0.025
    gap_y = 0.06
    sub_w = (bbox.width - gap_x) / 2
    sub_h = (bbox.height - gap_y - 0.04) / 2
    parent_ax.text(0.5, 1.05, 'Layer-resolved attention enrichment at pathogenic sites\n(n = 18 proteins, conservation-matched controls)', transform=parent_ax.transAxes, fontsize=11, fontweight='bold', ha='center', va='top')
    positions = [(bbox.x0, bbox.y0 + sub_h + gap_y, sub_w, sub_h), (bbox.x0 + sub_w + gap_x, bbox.y0 + sub_h + gap_y, sub_w, sub_h), (bbox.x0, bbox.y0, sub_w, sub_h), (bbox.x0 + sub_w + gap_x, bbox.y0, sub_w, sub_h)]
    for (model_key, label, color, n_layers, n_sig), pos in zip(models_info, positions):
        ax = fig.add_axes(pos)
        sub = df[df['model'] == model_key].sort_values('layer').copy()
        bonf = 0.05 / n_layers
        sub['sig'] = sub['wilcoxon_p'] < bonf
        ax.plot(sub['layer'], sub['median_enrichment_ratio'], color=color, lw=1.2, alpha=0.6, zorder=2)
        sig_pts = sub[sub['sig']]
        nonsig_pts = sub[~sub['sig']]
        ax.scatter(sig_pts['layer'], sig_pts['median_enrichment_ratio'], color=color, s=35, zorder=3, edgecolors='black', linewidth=0.5)
        ax.scatter(nonsig_pts['layer'], nonsig_pts['median_enrichment_ratio'], facecolor='white', edgecolors=color, s=30, zorder=3, linewidth=1.2)
        top = sub.nsmallest(1, 'wilcoxon_p').iloc[0]
        ax.annotate(f'L{int(top['layer'])}', xy=(top['layer'], top['median_enrichment_ratio']), xytext=(top['layer'], top['median_enrichment_ratio'] + 0.12), fontsize=8, color='red', fontweight='bold', ha='center', arrowprops=dict(arrowstyle='-', color='red', lw=0.6))
        ax.scatter([top['layer']], [top['median_enrichment_ratio']], marker='*', s=120, color='red', zorder=5, edgecolors='black', linewidth=0.4)
        ax.axhline(1.0, ls='--', color='gray', lw=0.7, alpha=0.6, zorder=1)
        ax.set_xlim(-1, n_layers + 1)
        ax.set_ylim(0.95, 1.85)
        ax.set_xlabel('Layer index', fontsize=8.5)
        ax.set_ylabel('Median enrichment ratio', fontsize=8.5)
        ax.set_title(f'{label}  ({n_sig}/{n_layers} Bonferroni-sig)', fontsize=9, fontweight='bold')
        ax.tick_params(labelsize=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

def main():
    print('Generating Figure 2...')
    df_a, n_total, n_p, n_b = compute_panelA_data()
    print(f'  Panel A: n={n_total} variants ({n_p} P, {n_b} B)')
    fig = plt.figure(figsize=(15, 11))
    ax_a = fig.add_axes([0.06, 0.55, 0.4, 0.38])
    draw_panelA(ax_a, df_a, n_total, n_p, n_b)
    ax_b = fig.add_axes([0.55, 0.55, 0.41, 0.38])
    draw_panelB(ax_b)
    ax_c = fig.add_axes([0.06, 0.07, 0.4, 0.38])
    draw_panelC(ax_c)
    ax_d_parent = fig.add_axes([0.55, 0.07, 0.41, 0.38])
    draw_panelD(ax_d_parent, fig)
    fig.text(0.02, 0.94, 'A', fontsize=18, fontweight='bold')
    fig.text(0.51, 0.94, 'B', fontsize=18, fontweight='bold')
    fig.text(0.02, 0.46, 'C', fontsize=18, fontweight='bold')
    fig.text(0.51, 0.46, 'D', fontsize=18, fontweight='bold')
    pdf_path = OUTPUT_DIR / 'Figure2_results.pdf'
    png_path = OUTPUT_DIR / 'Figure2_results.png'
    plt.savefig(pdf_path, format='pdf', bbox_inches='tight')
    plt.savefig(png_path, format='png', dpi=600, bbox_inches='tight')
    print(f'  Saved: {pdf_path}')
    print(f'  Saved: {png_path}')
    plt.close()
if __name__ == '__main__':
    main()
