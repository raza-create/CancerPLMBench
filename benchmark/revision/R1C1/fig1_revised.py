#!/usr/bin/env python3
"""Figure 1 (revised): study design, redrawn so all text fits its boxes."""
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path
B = Path.home() / 'p53_family_analysis/benchmark'
m = pd.read_csv(B / 'results/master_scores.csv', low_memory=False)
shared = m.in_shared_all.astype(str).str.lower().isin(['true', '1', '1.0'])
plm_am = m[['s_esm2_650m', 's_esm2_150m', 's_esm1v', 's_saprot', 's_alphamissense']].notna().all(axis=1)
views = [('Full benchmark', len(m), m.target_gene.nunique(), '#1a4480'), ('PLMs +\nAlphaMissense', int(plm_am.sum()), m.loc[plm_am, 'target_gene'].nunique(), '#2c6fbb'), ('All ten methods', int(shared.sum()), m.loc[shared, 'target_gene'].nunique(), '#c0392b')]
plt.rcParams.update({'font.size': 9})
fig = plt.figure(figsize=(13.5, 5.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.1, 1.15], wspace=0.2)

def box(ax, x, y, w, h, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.25', fc=fc, ec=ec, lw=1.6))
ax = fig.add_subplot(gs[0])
ax.axis('off')
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
steps = [('40 curated cancer genes', None, '#dbe8f5', '#1a4480'), ('73,258 raw ClinVar missense variants', None, '#dbe8f5', '#1a4480'), ('4,351 labelled variants, 24 genes', 'P/LP vs B/LB; ≥10 of each class per gene', '#dbe8f5', '#1a4480'), ('Sequence-integrity check', 'WT1 isoform corrected; 35 variants removed', '#f9dcd9', '#c0392b'), (f'{len(m):,} verified variants, {m.target_gene.nunique()} genes', 'scores matched by GRCh38 coordinate', '#f9dcd9', '#c0392b')]
H, GAP, top = (1.4, 0.5, 9.3)
for i, (t, sub, fc, ec) in enumerate(steps):
    y = top - H - i * (H + GAP)
    box(ax, 0.3, y, 9.4, H, fc, ec)
    if sub:
        ax.text(5, y + H * 0.65, t, ha='center', va='center', fontsize=9.5, fontweight='bold')
        ax.text(5, y + H * 0.28, sub, ha='center', va='center', fontsize=8, style='italic')
    else:
        ax.text(5, y + H / 2, t, ha='center', va='center', fontsize=9.5, fontweight='bold')
    if i < len(steps) - 1:
        ax.annotate('', xy=(5, y - GAP + 0.05), xytext=(5, y - 0.05), arrowprops=dict(arrowstyle='-|>', color='#555', lw=1.4))
ax.set_title('A   Benchmark construction', loc='left', fontweight='bold', fontsize=11)
ax = fig.add_subplot(gs[1])
ax.axis('off')
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
choices = [('Which variants\nare retained', 'shared subset\nvs\nnative coverage'), ('Which comparators\nare included', '10 methods\nvs\n34 methods'), ('Unit of\nanalysis', 'variant-level\nvs\ngene-clustered')]
H, GAP, top = (2.6, 0.6, 9.3)
for i, (l, r) in enumerate(choices):
    y = top - H - i * (H + GAP)
    box(ax, 0.3, y, 9.4, H, 'white', '#444')
    ax.plot([5.2, 5.2], [y + 0.35, y + H - 0.35], color='#bbbbbb', lw=1)
    ax.text(2.75, y + H / 2, l, ha='center', va='center', fontsize=9.5, fontweight='bold', linespacing=1.3)
    ax.text(7.45, y + H / 2, r, ha='center', va='center', fontsize=9, style='italic', linespacing=1.3)
ax.set_title('B   Design choices varied', loc='left', fontweight='bold', fontsize=11)
ax = fig.add_subplot(gs[2])
ys = [2, 1, 0]
for yv, (lab, n, ng, col) in zip(ys, views):
    ax.barh(yv, n, color=col, height=0.62)
    ax.text(n - 70, yv, f'{n:,}\n({ng} genes)', ha='right', va='center', color='white', fontweight='bold', fontsize=9.5)
ax.set_yticks(ys)
ax.set_yticklabels([v[0] for v in views], fontsize=9.5)
ax.set_ylim(-0.6, 2.6)
ax.set_xlim(0, len(m) * 1.05)
ax.set_xlabel('Variants evaluated')
ax.spines[['top', 'right']].set_visible(False)
ax.tick_params(axis='y', length=0)
ax.set_title('C   Evaluation views', loc='left', fontweight='bold', fontsize=11)
out = B / 'figures/Fig1_study_design_revised'
fig.savefig(f'{out}.png', dpi=300, bbox_inches='tight')
fig.savefig(f'{out}.pdf', bbox_inches='tight')
print('saved', f'{out}.png and .pdf')
for lab, n, ng, _ in views:
    print(f'  {lab.replace(chr(10), ' '):22s} {n:5,d} variants, {ng} genes')
