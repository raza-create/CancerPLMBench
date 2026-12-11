#!/usr/bin/env python3
"""fig2 revised"""
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr
from pathlib import Path
B = Path.home() / 'p53_family_analysis/benchmark'
m = pd.read_csv(B / 'results/master_scores.csv', low_memory=False)
M = {'AlphaMissense': 's_alphamissense', 'SaProt': 's_saprot', 'REVEL': 's_revel', 'ESM-2 650M': 's_esm2_650m', 'CADD': 's_cadd', 'SIFT': 's_sift', 'PolyPhen-2': 's_polyphen2', 'ESM-2 150M': 's_esm2_150m', 'ESM-1v': 's_esm1v', 'EVE': 's_eve'}
m['ret'] = m.in_shared_all.astype(str).str.lower().isin(['true', '1', '1.0'])
L = m.groupby('target_gene').protein_length.first()
genes = L.sort_values(ascending=False).index.tolist()
cov = m.groupby('target_gene')[list(M.values())].apply(lambda d: d.notna().mean() * 100).loc[genes]
cov.columns = list(M)
ret = m.groupby('target_gene').ret.mean().mul(100)
CAP = 2700
BLUE, ORANGE, RED = ('#2c6fbb', '#e08214', '#c0392b')
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig = plt.figure(figsize=(13, 11.5))
gs = fig.add_gridspec(2, 1, height_ratios=[1.5, 1], hspace=0.28)
top = gs[0].subgridspec(1, 4, width_ratios=[3.2, 0.1, 0.55, 1.7], wspace=0.05)
bot = gs[1].subgridspec(1, 3, width_ratios=[1.75, 1, 1], wspace=0.4)
axA = fig.add_subplot(top[0])
cax = fig.add_subplot(top[1])
im = axA.imshow(cov.values, cmap='RdYlGn', vmin=0, vmax=100, aspect='auto')
axA.set_xticks(range(len(M)))
axA.set_xticklabels(list(M), rotation=45, ha='left', rotation_mode='anchor')
axA.xaxis.tick_top()
axA.set_yticks(range(len(genes)))
axA.set_yticklabels([f'{g} ({int(L[g])})' for g in genes])
for i, g in enumerate(genes):
    for j, c in enumerate(M):
        v = cov.loc[g, c]
        axA.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=7, color='white' if v > 85 or v < 15 else 'black')
    if L[g] > CAP:
        axA.add_patch(Rectangle((-0.5, i - 0.5), len(M), 1, fill=False, lw=1.6, ec='black'))
axA.tick_params(length=0)
for s in axA.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, cax=cax)
cb.set_label('Variants scored (%)')
axA.set_title('A   Per-gene score coverage (boxed rows: > 2,700 aa)', loc='left', fontweight='bold', pad=72)
axB = fig.add_subplot(top[3])
r = ret[L.index]
inside = L <= CAP
axB.scatter(L[inside], r[inside], s=36, color=BLUE, edgecolor='white', lw=0.6, zorder=3, label='Full-length AlphaFold model')
axB.scatter(L[~inside], r[~inside], s=46, facecolor='white', edgecolor=RED, lw=1.8, zorder=3, label='> 2,700 aa (fragments only)')
axB.axvline(CAP, ls='--', color='grey', lw=1)
rho, p = spearmanr(L.values, r.values)
axB.text(0.03, 0.6, f'ρ = {rho:.2f}, P = {p:.3f} (24 genes)', transform=axB.transAxes, ha='left', va='top', fontsize=8)
axB.set_xlabel('Protein length (aa)')
axB.set_ylabel('Retained in ten-method subset (%)')
axB.set_ylim(-5, 105)
axB.legend(loc='upper left', bbox_to_anchor=(0.0, 0.53), frameon=False, fontsize=7.5)
axB.set_title('B   Retention vs length', loc='left', fontweight='bold', pad=72)
axC = fig.add_subplot(bot[0])
q = pd.qcut(m.protein_length, 5)
qr = m.groupby(q, observed=True).ret.mean().mul(100)
qn = m.groupby(q, observed=True).size()

def rng(iv):
    lo, hi = (int(m.protein_length[q == iv].min()), int(m.protein_length[q == iv].max()))
    return f'{lo}' if lo == hi else f'{lo}–\n{hi}'
lab = [f'{rng(iv)}\n(n={qn[iv]:,})' for iv in qr.index]
axC.bar(range(5), qr.values, color=BLUE, width=0.7)
for i, v in enumerate(qr.values):
    axC.text(i, v + 1.5, f'{v:.1f}%', ha='center', fontsize=8)
axC.set_xticks(range(5))
axC.set_xticklabels(lab, fontsize=8)
axC.set_ylim(0, 100)
axC.set_xlabel('Protein-length quintile (aa)')
axC.set_ylabel('Variants retained (%)')
axC.set_title('C   Retention by length quintile', loc='left', fontweight='bold')
rv, ev = (m[m.ret], m[~m.ret])
axD1 = fig.add_subplot(bot[1])
axD2 = fig.add_subplot(bot[2])
for ax, vals, yl, fmt in [(axD1, [100 * rv.label.mean(), 100 * ev.label.mean()], 'Pathogenic (%)', '{:.1f}'), (axD2, [rv.protein_length.median(), ev.protein_length.median()], 'Median protein length (aa)', '{:,.0f}')]:
    ax.bar([0, 1], vals, color=[BLUE, ORANGE], width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.02, fmt.format(v), ha='center', fontsize=8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f'Retained\n(n={len(rv):,})', f'Excluded\n(n={len(ev):,})'])
    ax.set_ylabel(yl)
    ax.set_ylim(0, max(vals) * 1.15)
axD1.set_title('D   Retained and excluded variants differ', loc='left', fontweight='bold')
out = B / 'figures/Fig2_coverage_bias_revised'
fig.savefig(f'{out}.png', dpi=300, bbox_inches='tight')
fig.savefig(f'{out}.pdf', bbox_inches='tight')
print('saved', f'{out}.png', 'and .pdf')
print(f'check: rho={rho:.2f} P={p:.3f} | quintiles', [round(x, 1) for x in qr.values], f'| pathogenic {100 * rv.label.mean():.1f} vs {100 * ev.label.mean():.1f}', f'| median length {rv.protein_length.median():.0f} vs {ev.protein_length.median():.0f}')
