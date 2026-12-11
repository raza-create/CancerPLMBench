#!/usr/bin/env python3
"""Figure 3: Per-gene ROC-AUC heatmap (10 methods x 24 genes)"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.metrics import roc_auc_score
DATA_PATH = '/home/raza/p53_family_analysis/benchmark/results/all_methods_merged.csv'
OUT_DIR = '/home/raza/p53_family_analysis/manuscript/figures'
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PNG = os.path.join(OUT_DIR, 'Figure3_heatmap.png')
OUT_PDF = os.path.join(OUT_DIR, 'Figure3_heatmap.pdf')
METHODS = [('AlphaMissense', 'am_score', 'as_is'), ('SaProt', 'llr_saprot', 'negate'), ('REVEL', 'revel', 'as_is'), ('ESM-2 650M', 'llr_esm2_650M', 'negate'), ('CADD', 'cadd_phred', 'as_is'), ('SIFT', 'sift', 'as_is'), ('PolyPhen-2', 'polyphen2', 'as_is'), ('ESM-2 150M', 'llr_esm2_150M', 'negate'), ('ESM-1v', 'llr_esm1v', 'negate'), ('EVE', 'eve', 'as_is')]
GENE_ORDER = ['BRCA2', 'BRCA1', 'NF1', 'TSC2', 'TP53', 'PTEN', 'ATM', 'VHL', 'BRAF', 'RET', 'TSC1', 'APC', 'TP63', 'ALK', 'RB1', 'MET', 'WT1', 'EGFR', 'STK11', 'KIT', 'CDKN2A', 'HRAS', 'ERBB2', 'MYCN']
IMBALANCED_GENES = {'PTEN', 'NF1', 'BRCA2', 'VHL', 'BRAF', 'TP63', 'ALK', 'MET', 'WT1'}
TIERS = {'AlphaMissense': 1, 'SaProt': 2, 'REVEL': 2, 'ESM-2 650M': 2, 'CADD': 3, 'SIFT': 3, 'PolyPhen-2': 3, 'ESM-2 150M': 3, 'ESM-1v': 3, 'EVE': 3}
print('Loading data...')
df = pd.read_csv(DATA_PATH)
print('Total variants: ' + str(len(df)))
missing = [c for _, c, _ in METHODS if c not in df.columns]
if missing:
    print('WARNING missing columns: ' + str(missing))
auc_matrix = np.full((len(GENE_ORDER), len(METHODS)), np.nan)
sample_sizes = {}
for i, gene in enumerate(GENE_ORDER):
    gene_df = df[df['target_gene'] == gene]
    nP = int((gene_df['label'] == 1).sum())
    nB = int((gene_df['label'] == 0).sum())
    sample_sizes[gene] = (nP, nB)
    for j, (display_name, col, direction) in enumerate(METHODS):
        if col not in gene_df.columns:
            continue
        valid = gene_df[[col, 'label']].dropna()
        if len(valid) < 10 or valid['label'].nunique() < 2:
            continue
        scores = valid[col].values.astype(float)
        if direction == 'negate':
            scores = -scores
        try:
            auc = roc_auc_score(valid['label'].values, scores)
            auc_matrix[i, j] = auc
        except Exception as e:
            print('Skip ' + gene + ' ' + display_name + ': ' + str(e))
fig, ax = plt.subplots(figsize=(13, 11))
cmap = plt.get_cmap('RdBu_r')
norm = mcolors.TwoSlopeNorm(vmin=0.5, vcenter=0.85, vmax=1.0)
im = ax.imshow(auc_matrix, cmap=cmap, norm=norm, aspect='auto')
for i in range(len(GENE_ORDER)):
    for j in range(len(METHODS)):
        v = auc_matrix[i, j]
        if np.isnan(v):
            ax.text(j, i, '-', ha='center', va='center', color='gray', fontsize=9)
            continue
        text_color = 'white' if v >= 0.95 or v < 0.7 else 'black'
        weight = 'bold' if v >= 0.95 else 'normal'
        style = 'italic' if v < 0.8 else 'normal'
        ax.text(j, i, '{:.2f}'.format(v), ha='center', va='center', color=text_color, fontsize=9, fontweight=weight, fontstyle=style)
gene_labels = [g + ' *' if g in IMBALANCED_GENES else g for g in GENE_ORDER]
ax.set_yticks(np.arange(len(GENE_ORDER)))
ax.set_yticklabels(gene_labels, fontsize=10)
method_labels = [m[0] for m in METHODS]
ax.set_xticks(np.arange(len(METHODS)))
ax.set_xticklabels(method_labels, rotation=45, ha='right', fontsize=10)
tier_colors = {1: '#B22222', 2: '#1B9E77', 3: '#888888'}
tier_y = -0.9
for j, m in enumerate(method_labels):
    rect = plt.Rectangle((j - 0.5, tier_y), 1, 0.4, color=tier_colors[TIERS[m]], clip_on=False)
    ax.add_patch(rect)
ax.text(-0.7, tier_y + 0.2, 'Tier:', ha='right', va='center', fontsize=9)
for i, gene in enumerate(GENE_ORDER):
    nP, nB = sample_sizes[gene]
    ax.text(len(METHODS) + 0.3, i, '{}/{}'.format(nP, nB), ha='left', va='center', fontsize=8)
ax.text(len(METHODS) + 0.3, -0.9, 'nP/nB', ha='left', va='center', fontsize=8, fontweight='bold')
cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.13)
cbar.set_label('ROC-AUC', fontsize=10)
cbar.ax.tick_params(labelsize=9)
ax.set_title('Per-gene ROC-AUC across 10 variant predictors on CancerPLMBench', fontsize=12, fontweight='bold', pad=20)
footnote = 'Asterisk denotes genes with class imbalance > 4:1. Tier 1 (red): AlphaMissense. Tier 2 (teal): SaProt, REVEL, ESM-2 650M (statistically indistinguishable). Tier 3 (gray): CADD, SIFT, PolyPhen-2, ESM-2 150M, ESM-1v, EVE.'
fig.text(0.5, 0.01, footnote, ha='center', fontsize=8, style='italic')
plt.tight_layout(rect=[0, 0.04, 1, 0.97])
plt.savefig(OUT_PNG, dpi=600, bbox_inches='tight')
plt.savefig(OUT_PDF, bbox_inches='tight')
print('Saved PNG: ' + OUT_PNG)
print('Saved PDF: ' + OUT_PDF)
