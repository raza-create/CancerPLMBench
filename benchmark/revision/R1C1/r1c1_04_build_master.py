#!/usr/bin/env python3
"""Rebuild the score table from coordinate-keyed scores"""
import json, re, numpy as np, pandas as pd
from pathlib import Path
B = Path.home() / 'p53_family_analysis/benchmark'
OUT = B / 'revision/R1C1'
m0 = pd.read_csv(B / 'results/master_scores.csv', low_memory=False)
m = m0.copy()
uid = m.target_gene + ':' + m.variant_id.astype(str)
V = pd.read_csv(OUT / 'scores_rescored_grch38.csv').set_index('variant_id')
assert uid.is_unique and set(uid) == set(V.index), 'variant keys differ'
g = lambda s: uid.map(s)
cache = json.loads((OUT / 'myvariant_hg38_dbnsfp_cache.json').read_text())
F4 = ('alphamissense', 'cadd', 'revel', 'eve')
ex = next((d for d in cache.values() if d and all((k in d for k in F4))), next((d for d in cache.values() if d)))
for k in F4:
    v = ex.get(k)
    print(f'dbNSFP field {k!r}:', sorted(v) if isinstance(v, dict) else type(v).__name__)

def flat(o, p=''):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flat(v, f'{p}.{k}' if p else k)
    elif isinstance(o, list):
        for v in o:
            yield from flat(v, p)
    else:
        yield (p, o)

def nums(v):
    if v is None or isinstance(v, bool):
        return []
    if isinstance(v, (int, float)):
        return [float(v)]
    return [float(t) for t in str(v).split(';') if re.fullmatch('-?\\d+(\\.\\d+)?([eE][-+]?\\d+)?', t.strip())]
RAWP = {'am_raw': 'alphamissense.score', 'cadd_phred': 'cadd.phred', 'revel_raw': 'revel.score', 'eve_raw': 'eve.score'}
rows = []
for q, d in cache.items():
    r = {'hgvs': q}
    for path, v in flat(d) if d else []:
        for key, want in RAWP.items():
            if path == want:
                for x in nums(v):
                    r[key] = max(r.get(key, -np.inf), x)
    rows.append(r)
RW = pd.DataFrame(rows)
for key in RAWP:
    print(f'  raw {key:10s} found for {(int(RW[key].notna().sum()) if key in RW else 0)} SNV IDs')
c = pd.read_csv(OUT / 'variant_coords_grch38.csv', dtype={'Chromosome': str})
c = c[c.is_snv].copy()
c['hgvs'] = 'chr' + c.Chromosome.str.replace('^chr', '', regex=True) + ':g.' + c.PositionVCF.astype(int).astype(str) + c.ReferenceAlleleVCF + '>' + c.AlternateAlleleVCF
R = c[['variant_id', 'hgvs']].merge(RW, on='hgvs', how='left').groupby('variant_id')[[k for k in RAWP if k in RW]].max().reindex(V.index)

def setcols(cols, s):
    for col in cols:
        m[col] = s.values
setcols(['raw_sift', 's_sift'], g(V['sift']))
setcols(['raw_polyphen2', 's_polyphen2', 'polyphen2'], g(V['polyphen2_hdiv']))
setcols(['raw_revel', 's_revel'], g(V['revel']))
setcols(['raw_eve', 's_eve'], g(V['eve']))
if 'cadd_phred' in R and R.cadd_phred.notna().any():
    cadd, csrc = (g(R.cadd_phred), 'dbNSFP 4.8a cadd.phred')
elif 'cadd_phred' in V:
    cadd, csrc = (g(V.cadd_phred), 'dbNSFP 4.8a cadd.phred (rescore table)')
else:
    cadd, csrc = (g(V['cadd']), 'dbNSFP 4.8a CADD raw rankscore (NO phred available)')
setcols(['raw_cadd', 's_cadd', 'cadd_phred'], cadd)
print('CADD column:', csrc)
am = g(V['am_official'])
setcols(['raw_alphamissense', 's_alphamissense', 'am_pathogenicity'], am)
cls = np.select([am < 0.34, am > 0.564, am.notna()], ['likely_benign', 'likely_pathogenic', 'ambiguous'], default='')
m['am_class'] = pd.Series(cls).replace('', np.nan).values
amo = g(R['am_raw'])
both = am.notna() & amo.notna()
extra = amo.notna() & am.isna()
print(f'AlphaMissense dbNSFP raw vs official canonical file: n={int(both.sum())}, identical={np.isclose(am[both], amo[both], atol=0.0001).mean():.3f}; dbNSFP-only {int(extra.sum())} {m.target_gene[extra].value_counts().to_dict()}')
done = []
for col in [x for x in m.columns if x.startswith('s_new_')]:
    k = col[len('s_new_'):]
    if k in V.columns:
        m[col] = g(V[k]).values
        done.append(k)
print(f'34-panel s_new_ columns replaced: {len(done)} | unchanged (controls):', [x for x in m.columns if x.startswith('s_new_') and x[6:] not in done])
m.loc[m.target_gene == 'WT1', 'protein_length'] = 522
sc = ['s_alphamissense', 's_saprot', 's_revel', 's_esm2_650m', 's_cadd', 's_sift', 's_polyphen2', 's_esm2_150m', 's_esm1v', 's_eve']
pl = ['s_esm2_650m', 's_esm2_150m', 's_esm1v', 's_saprot']
stored = m0.in_shared_all.astype(str).str.lower().isin(['true', '1', '1.0'])
flag0 = m0[sc].notna().all(axis=1)
print(f'rule replicates original in_shared_all: {bool((flag0 == stored).all())} ({int(flag0.sum())} vs {int(stored.sum())})')
m['n_methods_scored'] = m[sc].notna().sum(axis=1)
m['in_shared_all'] = m[sc].notna().all(axis=1)
m['in_shared_plm_am'] = m[pl + ['s_alphamissense']].notna().all(axis=1)
print('\ncoverage per 10-panel column (old -> new):')
print(pd.DataFrame({'old': m0[sc].notna().sum(), 'new': m[sc].notna().sum()}).T.to_string())
DUP = {'alphamissense', 'eve', 'sift', 'polyphen2_hdiv', 'revel'}
CAND = {'A: 29 dbNSFP + CADD + 4 pLM': [f's_new_{k}' for k in done] + ['s_cadd', 's_esm2_650m', 's_esm2_150m', 's_esm1v', 's_saprot'], 'B: 10-panel + 24 other dbNSFP': sc + [f's_new_{k}' for k in done if k not in DUP]}
hit = None
for nm, cols in CAND.items():
    f = m0[cols].notna().all(axis=1)
    res = (int(f.sum()), m0.loc[f, 'target_gene'].nunique())
    print(f'{nm}: {len(cols)} cols -> old intersection {res[0]} variants, {res[1]} genes (paper: 1299 / 14)')
    if res == (1299, 14) and hit is None:
        hit = nm
s34 = CAND[hit] if hit else CAND['A: 29 dbNSFP + CADD + 4 pLM']
print('34-method definition used:', hit or 'A (WARNING: neither reproduces the paper)')
print(f'\n34-method column set: {len(s34)} columns')
for lab, d in [('old', m0), ('new', m)]:
    f10 = d[sc].notna().all(axis=1)
    f34 = d[s34].notna().all(axis=1)
    print(f'{lab}: 10-method {int(f10.sum())} ({100 * f10.mean():.1f}%), {d.loc[f10, 'target_gene'].nunique()} genes | 34-method {int(f34.sum())}, {d.loc[f34, 'target_gene'].nunique()} genes | pLM+AM {int(d[pl + ['s_alphamissense']].notna().all(axis=1).sum())}')
m.to_csv(OUT / 'master_scores_corrected.csv', index=False)
print('\nWROTE', OUT / 'master_scores_corrected.csv', m.shape)
