#!/usr/bin/env python3
"""fig3 revised"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
from pathlib import Path
B = Path.home() / 'p53_family_analysis/benchmark'
full = pd.read_csv(B / 'results/master_scores.csv', low_memory=False)
M = {'AlphaMissense': 's_alphamissense', 'SaProt': 's_saprot', 'REVEL': 's_revel', 'ESM-2 650M': 's_esm2_650m', 'CADD': 's_cadd', 'SIFT': 's_sift', 'PolyPhen-2': 's_polyphen2', 'ESM-2 150M': 's_esm2_150m', 'ESM-1v': 's_esm1v', 'EVE': 's_eve'}
m = full[full.in_shared_all.astype(str).str.lower().isin(['true', '1', '1.0'])].reset_index(drop=True)
y = m.label.values.astype(int)
g = m.target_gene.values

def auc(yv, s):
    n1 = yv.sum()
    n0 = len(yv) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[yv == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
rng = np.random.default_rng(1213)
NB = 1000
genes = np.unique(g)
ix = {k: np.where(g == k)[0] for k in genes}
vboot = [rng.integers(0, len(y), len(y)) for _ in range(NB)]
gboot = [np.concatenate([ix[k] for k in rng.choice(genes, len(genes), replace=True)]) for _ in range(NB)]
mg = [k for k in genes if y[ix[k]].sum() >= 10 and len(ix[k]) - y[ix[k]].sum() >= 10]
rows = []
for nm, c in M.items():
    s = m[c].values.astype(float)
    va = np.array([auc(y[i], s[i]) for i in vboot])
    ga = np.array([auc(y[i], s[i]) for i in gboot])
    vlo, vhi = np.nanpercentile(va, [2.5, 97.5])
    glo, ghi = np.nanpercentile(ga, [2.5, 97.5])
    a = auc(y, s)
    macro = np.mean([auc(y[ix[k]], s[ix[k]]) for k in mg])
    rows.append(dict(method=nm, auc=a, pr_auc=average_precision_score(y, s), v_lo=vlo, v_hi=vhi, g_lo=glo, g_hi=ghi, v_w=vhi - vlo, g_w=ghi - glo, ratio=(ghi - glo) / (vhi - vlo), macro=macro, macro_minus_micro=macro - a))
T = pd.DataFrame(rows).sort_values('auc', ascending=False).reset_index(drop=True)
T.to_csv(B / 'revision/R1C1/table3_intervals_consistent.csv', index=False)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig = plt.figure(figsize=(13, 11))
gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.3)
DARK, LIGHT, ORANGE, BLUE = ('#1f3f7a', '#bcd6ee', '#e08214', '#2c6fbb')
ax = fig.add_subplot(gs[0, 0])
yy = np.arange(len(T))[::-1]
for k, r in T.iterrows():
    ax.plot([r.v_lo, r.v_hi], [yy[k]] * 2, color=LIGHT, lw=8, solid_capstyle='butt', zorder=1)
    ax.plot([r.g_lo, r.g_hi], [yy[k]] * 2, color=DARK, lw=2.2, zorder=2)
    ax.plot(r.auc, yy[k], 'o', color='black', ms=6, zorder=3)
ax.set_yticks(yy)
ax.set_yticklabels(T.method)
ax.set_xlim(min(T.g_lo.min(), T.v_lo.min()) - 0.02, 1.0)
ax.set_xlabel('ROC-AUC')
ax.plot([], [], 'o', color='black', label='Point estimate')
ax.plot([], [], color=LIGHT, lw=8, label='Variant-level 95% CI')
ax.plot([], [], color=DARK, lw=2.2, label='Gene-clustered 95% CI')
ax.legend(loc='upper left', frameon=False, fontsize=8)
ax.set_title(f'A   Gene-clustered intervals are {T.ratio.min():.1f}–{T.ratio.max():.1f}× wider', loc='left', fontweight='bold')
R = pd.read_csv(B / 'results/step11_ranking.csv').sort_values('rank')
NICE = {'AlphaMissense (API)': 'AlphaMissense', 'phactboost': 'PHACTboost', 'metarnn': 'MetaRNN', 'vest4': 'VEST4', 'clinpred': 'ClinPred', 'varity_r': 'VARITY-R', 'gmvp': 'gMVP', 'varity_er': 'VARITY-ER', 'bayesdel_add_af': 'BayesDel-AF', 'bayesdel_no_af': 'BayesDel-noAF', 'primateai': 'PrimateAI', 'mvp': 'MVP', 'deogen2': 'DEOGEN2', 'esm1b': 'ESM-1b', 'mutpred': 'MutPred', 'm_cap': 'M-CAP', 'sift4g': 'SIFT4G', 'provean': 'PROVEAN', 'mpc': 'MPC', 'metalr': 'MetaLR', 'mutationassessor': 'MutationAssessor', 'mutformer': 'MutFormer', 'list_s2': 'LIST-S2', 'metasvm': 'MetaSVM', 'fathmm': 'FATHMM'}
R['name'] = R.method.map(lambda x: NICE.get(x, x))
PLM = {'SaProt', 'ESM-2 650M', 'ESM-2 150M', 'ESM-1v', 'ESM-1b'}
R['plm'] = R.name.isin(PLM)
best = int(R[R.plm]['rank'].min())
suf = lambda n: f'{n}{('th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th'))}'
ax = fig.add_subplot(gs[0, 1])
x = np.arange(len(R))
ax.bar(x, R.auc, color=[BLUE if p else ORANGE for p in R.plm], width=0.8)
ax.set_xticks(x)
ax.set_xticklabels(R.name, rotation=90, fontsize=6.5)
for t, p in zip(ax.get_xticklabels(), R.plm):
    if p:
        t.set_color(BLUE)
        t.set_fontweight('bold')
ax.set_ylim(0.75, 1.0)
ax.set_ylabel('ROC-AUC')
ax.set_xlim(-0.8, len(R) - 0.2)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=ORANGE, label='Other predictors'), Patch(color=BLUE, label='Protein language model')], loc='upper right', frameon=False, fontsize=8)
ax.set_title(f'B   Best PLM ranks {suf(best)} of {len(R)}', loc='left', fontweight='bold')
d = pd.Series({k: auc(y[ix[k]], m.s_saprot.values[ix[k]]) - auc(y[ix[k]], m.s_esm2_650m.values[ix[k]]) for k in mg}).sort_values()
pooled = auc(y, m.s_saprot.values) - auc(y, m.s_esm2_650m.values)
ax = fig.add_subplot(gs[1, 0])
ax.barh(range(len(d)), d.values, color=[ORANGE if v > 0 else BLUE for v in d.values], height=0.7)
ax.set_yticks(range(len(d)))
ax.set_yticklabels(d.index)
ax.axvline(0, color='black', lw=0.8)
ax.axvline(pooled, color='#c0392b', ls='--', lw=1.4)
ax.text(pooled, len(d) - 0.35, f'  pooled {pooled:+.3f}', color='#c0392b', fontsize=8, va='bottom')
ax.xaxis.set_major_locator(MaxNLocator(6))
ax.set_xlabel('ΔROC-AUC (SaProt − ESM-2 650M)')
ax.set_ylim(-0.6, len(d) + 0.4)
ax.set_title(f'C   SaProt higher in {(d > 0).sum()} of {len(d)} genes', loc='left', fontweight='bold')
ax = fig.add_subplot(gs[1, 1])
ax.plot([0.75, 1.0], [0.75, 1.0], ls='--', color='grey', lw=1)
ax.scatter(T.auc, T.macro, color=ORANGE, s=40, zorder=3)
OFF = {'AlphaMissense': (6, -11, 'left'), 'REVEL': (-6, 5, 'right'), 'SaProt': (6, 2, 'left'), 'ESM-2 650M': (6, -11, 'left'), 'CADD': (6, 2, 'left'), 'SIFT': (6, 2, 'left'), 'PolyPhen-2': (6, -4, 'left'), 'EVE': (6, 2, 'left'), 'ESM-2 150M': (6, -4, 'left'), 'ESM-1v': (6, 2, 'left')}
for _, r in T.iterrows():
    dx, dy, ha = OFF.get(r.method, (6, 2, 'left'))
    ax.annotate(r.method, (r.auc, r.macro), xytext=(dx, dy), textcoords='offset points', ha=ha, fontsize=8)
ax.set_xlim(0.77, 1.0)
ax.set_ylim(0.77, 1.0)
ax.set_xlabel('Micro-AUC (variants pooled)')
ax.set_ylabel(f'Macro-AUC (mean over {len(mg)} genes)')
ax.set_title('D   Pooling favours methods differently', loc='left', fontweight='bold')
out = B / 'figures/Fig3_gene_aware_revised'
fig.savefig(f'{out}.png', dpi=300, bbox_inches='tight')
fig.savefig(f'{out}.pdf', bbox_inches='tight')
print('saved', f'{out}.png and .pdf\n')
print(T.round(4).to_string(index=False))
print(f'\nfold wider: {T.ratio.min():.1f}-{T.ratio.max():.1f}x (median {T.ratio.median():.1f}x) | gene CI width {T.g_w.min():.3f}-{T.g_w.max():.3f} | macro genes: {len(mg)} {mg}')
print(f'SaProt-ESM2: pooled {pooled:+.4f} | higher in {(d > 0).sum()}/{len(d)} | median per-gene {d.median():+.4f}')
DUP = {'alphamissense', 'eve', 'sift', 'polyphen2_hdiv', 'revel'}
s34 = list(M.values()) + [c for c in full.columns if c.startswith('s_new_') and c[6:] not in DUP and (not any((x in c for x in ['gerp', 'phylop', 'phastcons', 'siphy'])))]
f34 = full[s34].notna().all(axis=1)
print(f'34-method intersection: {int(f34.sum())} variants, {full.loc[f34, 'target_gene'].nunique()} genes ({len(s34)} columns)')
