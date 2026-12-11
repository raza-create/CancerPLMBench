#!/usr/bin/env python3
"""step18 disorder clean"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
RNG = np.random.default_rng(20260808)
EVOL = {'SaProt', 'ESM-2 650M', 'ESM-2 150M', 'ESM-1v', 'esm1b', 'EVE', 'SIFT', 'sift4g', 'provean', 'mutationassessor', 'fathmm'}
TRAINED = {'AlphaMissense', 'REVEL', 'CADD', 'PolyPhen-2', 'metarnn', 'phactboost', 'clinpred', 'varity_r', 'varity_er', 'bayesdel_add_af', 'bayesdel_no_af', 'vest4', 'gmvp', 'mvp', 'm_cap', 'metalr', 'metasvm', 'mutformer', 'primateai', 'deogen2', 'mutpred', 'mpc', 'list_s2'}
POSLEVEL = {'phastcons_100way_vertebrate', 'phastcons_470way_mammalian', 'phylop_100way_vertebrate', 'phylop_470way_mammalian', 'phylop_17way_primate', 'gerp_91_mammals', 'siphy_29way_logodds', 'gerppp_rs'}
DUP = {'alphamissense', 'revel', 'eve', 'sift', 'polyphen2_hdiv'}

class Tee:

    def __init__(self, p):
        self.f = open(p, 'w', encoding='utf-8')

    def __call__(self, *a):
        s = ' '.join((str(x) for x in a))
        print(s, flush=True)
        self.f.write(s + '\n')

    def close(self):
        self.f.close()

def auc(y, s):
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    ok = ~np.isnan(s)
    y, s = (y[ok], s[ok])
    return roc_auc_score(y, s) if len(np.unique(y)) > 1 else np.nan

def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    adj = np.empty(n)
    prev = 1.0
    for r, i in enumerate(o[::-1]):
        prev = min(prev, p[i] * n / (n - r))
        adj[i] = prev
    return adj

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/home/raza/p53_family_analysis')
    ap.add_argument('--iters', type=int, default=800)
    a = ap.parse_args()
    root = Path(a.root).resolve()
    od = root / 'benchmark' / 'results'
    log = Tee(od / 'STEP18_disorder_clean_report.txt')
    log('=' * 78)
    log('STEP 18 - DISORDER ANALYSIS, DE-DUPLICATED')
    log('=' * 78)
    m = pd.read_csv(od / 'master_scores.csv')
    if 'analysis_ok' in m.columns:
        m = m[m.analysis_ok == True].copy()
    log(f'\nmaster: {len(m)} variants, {m.target_gene.nunique()} genes')
    F = pd.read_csv(od / 'step06_residue_features.csv')
    log(f'residue features: {len(F)} rows')
    before = len(F)
    F = F.drop_duplicates(subset=['target_gene', 'position'], keep='first')
    log(f'after de-duplication: {len(F)} ({before - len(F)} removed)')
    F = F[F.target_gene != 'WT1']
    log('WT1 excluded (AlphaFold model is the 449-aa isoform)')
    d = m.merge(F[['target_gene', 'position', 'plddt', 'rsa', 'pdb_aa']], on=['target_gene', 'position'], how='inner')
    assert len(d) <= len(m), f'MERGE EXPANDED to {len(d)}'
    log(f'merged: {len(d)} rows (no expansion)')
    d = d[d.pdb_aa == d.wt_aa].copy()
    log(f'after wild-type verification: {len(d)} variants, {d.target_gene.nunique()} genes')
    d['order'] = pd.cut(d.plddt, [0, 70, 90, 100], labels=['disordered', 'flexible', 'ordered'])
    d['burial'] = pd.cut(d.rsa, [-0.01, 0.25, 0.5, 10], labels=['buried', 'intermediate', 'exposed'])
    d.to_csv(od / 'step18_structural_clean.csv', index=False)
    log('\n[1] DISTRIBUTION BY STRUCTURAL CONTEXT')
    for col in ['order', 'burial']:
        log(f'\n  {col}:')
        sub = d.dropna(subset=[col])
        for k, g in sub.groupby(col, observed=True):
            log(f'    {str(k):<14} n={len(g):<5} P={int(g.label.sum()):<5} B={int((g.label == 0).sum()):<5} {100 * g.label.mean():.1f}% pathogenic')
        ct = pd.crosstab(sub[col], sub.label)
        chi2, p, _, _ = stats.chi2_contingency(ct)
        log(f'    chi-square P {('< 0.001' if p < 0.001 else f'= {p:.3g}')}')
    log('\n[2] MATCHED DESIGN')
    pairs = []
    for g, gd in d.groupby('target_gene'):
        for lab in [0, 1]:
            o = gd[(gd.order == 'ordered') & (gd.label == lab)]
            u = gd[(gd.order == 'disordered') & (gd.label == lab)]
            n = min(len(o), len(u))
            if n >= 3:
                pairs.append((g, lab, n, o, u))
    log(f'    gene-class sets: {len(pairs)}   total pairs: {sum((p[2] for p in pairs))}')
    log(f'    genes contributing: {len(set((p[0] for p in pairs)))}')
    if len(pairs) < 6:
        log('    too few sets')
        log.close()
        return
    log('\n[3] ACCURACY LOSS PER METHOD')
    OWN = {'s_alphamissense': 'AlphaMissense', 's_saprot': 'SaProt', 's_esm2_650m': 'ESM-2 650M', 's_esm2_150m': 'ESM-2 150M', 's_esm1v': 'ESM-1v', 's_revel': 'REVEL', 's_cadd': 'CADD', 's_sift': 'SIFT', 's_polyphen2': 'PolyPhen-2', 's_eve': 'EVE'}
    NEW = {c: c.replace('s_new_', '') for c in d.columns if c.startswith('s_new_') and c.replace('s_new_', '') not in DUP | POSLEVEL}
    ALL = {**OWN, **NEW}
    log(f'    {'method':<24}{'family':<15}{'loss':>9}{'CI_lo':>9}{'CI_hi':>9}{'P':>9}')
    rows = []
    for c, nm in ALL.items():
        if c not in d.columns or d[c].notna().sum() < 300:
            continue
        fam = 'evolutionary' if nm in EVOL else 'trained' if nm in TRAINED else None
        if fam is None:
            continue
        v = []
        for _ in range(a.iters):
            O = pd.concat([o.sample(n, random_state=int(RNG.integers(1000000000.0))) for _, _, n, o, _ in pairs])
            U = pd.concat([u.sample(n, random_state=int(RNG.integers(1000000000.0))) for _, _, n, _, u in pairs])
            ao = auc(O.label.values, O[c].values)
            au = auc(U.label.values, U[c].values)
            if not (np.isnan(ao) or np.isnan(au)):
                v.append(ao - au)
        if len(v) < 100:
            continue
        v = np.array(v)
        lo, hi = np.percentile(v, [2.5, 97.5])
        p = max(2 * min((v <= 0).mean(), (v >= 0).mean()), 1 / len(v))
        log(f'    {nm:<24}{fam:<15}{v.mean():>+9.4f}{lo:>+9.4f}{hi:>+9.4f}{p:>9.4f}')
        rows.append(dict(method=nm, family=fam, loss=v.mean(), lo=lo, hi=hi, p=p))
    R = pd.DataFrame(rows)
    R['bh_q'] = bh(R.p.values)
    R['sig'] = R.bh_q < 0.05
    R = R.sort_values('loss', ascending=False)
    R.to_csv(od / 'step18_disorder_by_method.csv', index=False)
    log(f'\n    {int(R.sig.sum())}/{len(R)} significant after Benjamini-Hochberg')
    log('\n[4] FAMILY COMPARISON')
    for f_, g in R.groupby('family'):
        log(f'    {f_:<15} n={len(g):<3} median {g.loss.median():+.4f}   [{g.loss.min():+.4f}, {g.loss.max():+.4f}]')
    ev = R[R.family == 'evolutionary'].loss
    tr = R[R.family == 'trained'].loss
    if len(ev) >= 4 and len(tr) >= 4:
        _, p = stats.mannwhitneyu(ev, tr, alternative='greater')
        log(f'\n    Mann-Whitney (evolutionary > trained): P = {p:.4f}')
        obs = ev.median() - tr.median()
        allv = np.concatenate([ev.values, tr.values])
        nE = len(ev)
        perm = []
        for _ in range(20000):
            s = RNG.permutation(allv)
            perm.append(np.median(s[:nE]) - np.median(s[nE:]))
        pp = (np.sum(np.array(perm) >= obs) + 1) / 20001
        log(f'    permutation (20,000 draws): observed {obs:+.4f}, P = {pp:.4f}')
        log(f'\n    => {('HOLDS' if p < 0.05 else 'DOES NOT HOLD')} after de-duplication')
    log('\n[5] EXCEPTIONS')
    log(f'    evolutionary with no loss: {R[(R.family == 'evolutionary') & (R.loss < 0.03)].method.tolist()}')
    log(f'    trained with large loss:   {R[(R.family == 'trained') & (R.loss > 0.06)].method.tolist()}')
    log('\nWROTE: step18_structural_clean.csv, step18_disorder_by_method.csv')
    log.close()
if __name__ == '__main__':
    main()
