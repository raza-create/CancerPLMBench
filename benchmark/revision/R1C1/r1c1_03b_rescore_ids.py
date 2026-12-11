#!/usr/bin/env python3
"""Per-variant dbNSFP 4.8a scores through MyVariant.info (cross-check)"""
import io, re, json, time, subprocess, numpy as np, pandas as pd, requests
from pathlib import Path
from scipy.stats import spearmanr
B = Path.home() / 'p53_family_analysis/benchmark'
OUT = B / 'revision/R1C1'
DB5 = Path.home() / 'VariantBenchPy/data/dbnsfp/dbNSFP5.3.1a_grch38.gz'
AMF = Path.home() / 'VariantBenchPy/data/AlphaMissense_hg38.tsv.gz'
sh = lambda c: subprocess.run(c, shell=True, executable='/bin/bash', capture_output=True, text=True).stdout
norm = lambda s: re.sub('[^a-z0-9]', '', s.lower())
K4 = ['c', 'pos', 'ref', 'alt']
coords = pd.read_csv(OUT / 'variant_coords_grch38.csv', dtype={'Chromosome': str})
snv = coords[coords.is_snv].copy()
snv['c'] = snv.Chromosome.str.replace('^chr', '', regex=True)
snv['pos'] = snv.PositionVCF.astype(int)
snv = snv.rename(columns={'ReferenceAlleleVCF': 'ref', 'AlternateAlleleVCF': 'alt'})
snv['hgvs'] = 'chr' + snv.c + ':g.' + snv.pos.astype(str) + snv.ref + '>' + snv.alt
status = pd.read_csv(OUT / 'variant_coord_status.csv')
m = pd.read_csv(B / 'results/master_scores.csv', low_memory=False)
m['variant_id'] = m.target_gene + ':' + m.variant_id.astype(str)
assert m.variant_id.is_unique and status.variant_id.is_unique, 'key not unique'
cp_ = OUT / 'myvariant_hg38_dbnsfp_cache.json'
cache = json.loads(cp_.read_text()) if cp_.exists() else {}
todo = sorted(set(snv.hgvs) - set(cache))
print(f'SNV IDs: {snv.hgvs.nunique()} | cached: {len(cache)} | to fetch: {len(todo)}')
for i in range(0, len(todo), 500):
    batch = todo[i:i + 500]
    for t in range(5):
        try:
            r = requests.post('https://myvariant.info/v1/variant', params={'assembly': 'hg38'}, data={'ids': ','.join(batch), 'fields': 'dbnsfp'}, timeout=180)
            if r.status_code == 200:
                break
        except Exception as e:
            print('  retry', t + 1, e)
        time.sleep(5 * (t + 1))
    else:
        raise SystemExit(f'MyVariant failed at batch {i}; rerun to resume from cache')
    got = {}
    for h in r.json():
        q = h.get('query')
        if h.get('notfound'):
            got.setdefault(q, None)
        else:
            got[q] = h.get('dbnsfp') or {}
    lost = set(batch) - set(got)
    if lost:
        raise SystemExit(f'{len(lost)} IDs missing from response; rerun to resume')
    cache.update(got)
    cp_.write_text(json.dumps(cache))
    print(f'  fetched {min(i + 500, len(todo))}/{len(todo)}')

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
rows = []
for q, d in cache.items():
    rec = {'hgvs': q, 'in_dbnsfp': bool(d)}
    for path, v in flat(d) if d else []:
        if 'rankscore' in path or path.lower() == 'cadd.phred':
            for x in nums(v):
                rec[path] = max(rec.get(path, -np.inf), x)
    rows.append(rec)
F = pd.DataFrame(rows)
print('SNV IDs with a dbNSFP 4.8a record:', int(F.in_dbnsfp.sum()), '/', len(F))
WANT = {'alphamissense': 'alphamissenserankscore', 'bayesdel_add_af': 'bayesdeladdafrankscore', 'bayesdel_no_af': 'bayesdelnoafrankscore', 'clinpred': 'clinpredrankscore', 'deogen2': 'deogen2rankscore', 'esm1b': 'esm1brankscore', 'eve': 'everankscore', 'fathmm': 'fathmmconvertedrankscore', 'gmvp': 'gmvprankscore', 'list_s2': 'lists2rankscore', 'm_cap': 'mcaprankscore', 'metalr': 'metalrrankscore', 'metarnn': 'metarnnrankscore', 'metasvm': 'metasvmrankscore', 'mpc': 'mpcrankscore', 'mutationassessor': 'mutationassessorrankscore', 'mutformer': 'mutformerrankscore', 'mutpred': 'mutpredrankscore', 'mvp': 'mvprankscore', 'phactboost': 'phactboostrankscore', 'polyphen2_hdiv': 'polyphen2hdivrankscore', 'primateai': 'primateairankscore', 'provean': 'proveanconvertedrankscore', 'revel': 'revelrankscore', 'sift': 'siftconvertedrankscore', 'sift4g': 'sift4gconvertedrankscore', 'varity_er': 'varityerrankscore', 'varity_r': 'varityrrankscore', 'vest4': 'vest4rankscore', 'cadd': 'caddrawrankscore'}
ALT = {'esm1b': ['esm1bconvertedrankscore']}
NP = {norm(p): p for p in F.columns if p not in ('hgvs', 'in_dbnsfp')}
colmap = {}
for k, v in WANT.items():
    hit = next((NP[x] for x in [v] + ALT.get(k, []) if x in NP), None)
    if hit:
        colmap[k] = hit
    else:
        print(f'  NOT IN dbNSFP 4.8a record: {k:16s} candidates:', [p for n, p in NP.items() if n.startswith(v[:5])][:4])
print(f'predictors mapped: {len(colmap)}/{len(WANT)}')
if 'caddphred' in NP:
    F['cadd_phred'] = F[NP['caddphred']]
F = F.rename(columns={v: k for k, v in colmap.items()})
P = list(colmap) + (['cadd_phred'] if 'cadd_phred' in F else [])
S = snv.merge(F[['hgvs', 'in_dbnsfp'] + P], on='hgvs', how='left')
cadd_src = 'dbNSFP 4.8a (MyVariant)'
if 'cadd' not in P and 'cadd_phred' not in P:
    hdr = sh(f"zcat '{DB5}' | head -1").rstrip('\n').split('\t')
    H = {norm(c): c for c in hdr}
    pref = 'chr' if sh(f"tabix -l '{DB5}' | head -1").startswith('chr') else ''
    reg = snv[['c', 'pos']].drop_duplicates().sort_values(['c', 'pos'])
    regf = OUT / 'regions_dbnsfp.tsv'
    regf.write_text('\n'.join(pref + reg.c + '\t' + reg.pos.astype(str)) + '\n')
    cc = H.get('caddphred') or H['caddrawrankscore']
    D5 = pd.read_csv(io.StringIO(sh(f"tabix -R '{regf}' '{DB5}'")), sep='\t', header=None, names=hdr, usecols=hdr[:4] + [cc], dtype=str)
    D5 = D5.rename(columns=dict(zip(hdr[:4], K4)))
    D5['c'] = D5.c.str.replace('^chr', '', regex=True)
    D5['pos'] = D5.pos.astype(int)
    D5['cadd_phred'] = pd.to_numeric(D5[cc].str.split(';').str[0], errors='coerce')
    S = S.merge(D5.groupby(K4, as_index=False).cadd_phred.max(), on=K4, how='left')
    P.append('cadd_phred')
    cadd_src = f'local dbNSFP 5.3.1a ({cc})'
print('CADD source:', cadd_src)
keys = OUT / 'am_keys.tsv'
k = snv[K4].drop_duplicates()
keys.write_text('\n'.join('chr' + k.c + '\t' + k.pos.astype(str) + '\t' + k.ref + '\t' + k.alt) + '\n')
am_raw = sh(f"awk -F'\\t' 'NR==FNR{{K[$1 FS $2 FS $3 FS $4];next}} ($1 FS $2 FS $3 FS $4) in K' '{keys}' <(zcat '{AMF}')")
amc = ['c', 'pos', 'ref', 'alt', 'genome', 'uniprot', 'tx', 'pv', 'am_official', 'am_class']
AM = pd.read_csv(io.StringIO(am_raw), sep='\t', header=None, names=amc) if am_raw.strip() else pd.DataFrame(columns=amc)
AM['c'] = AM.c.astype(str).str.replace('^chr', '', regex=True)
S = S.merge(AM[K4 + ['am_official', 'pv']], on=K4, how='left')
S['in_dbnsfp'] = S.in_dbnsfp.eq(True)
bad = S.pv.notna() & ((S.pv.str[0] != S.wt_aa) | (S.pv.str[-1] != S.mut_aa))
print('AlphaMissense rows with a different amino-acid change (set missing):', int(bad.sum()))
S.loc[bad, 'am_official'] = np.nan
PRED = P + ['am_official']
V = S.groupby('variant_id').agg({**{p: 'max' for p in PRED}, 'in_dbnsfp': 'any'}).reset_index()
V = status[['variant_id', 'target_gene', 'label', 'coord_status', 'n_snv']].merge(V, on='variant_id', how='left')
V['in_dbnsfp'] = V.in_dbnsfp.eq(True)
V.to_csv(OUT / 'scores_rescored_grch38.csv', index=False)
OLD = ['raw_sift', 'raw_polyphen2', 'raw_revel', 'raw_cadd', 'raw_eve', 'raw_alphamissense', 'raw_saprot', 'raw_esm2_650m', 'raw_esm2_150m', 'raw_esm1v', 'in_shared_all', 'protein_length'] + [f's_new_{k}' for k in colmap if k != 'cadd' and f's_new_{k}' in m]
X = V.merge(m[['variant_id'] + OLD], on='variant_id', how='left')
assert len(X) == len(m)
caddn = 'cadd_phred' if 'cadd_phred' in X else 'cadd'
SPEC = [('SIFT', '10', 'raw_sift', 'sift'), ('PolyPhen-2', '10', 'raw_polyphen2', 'polyphen2_hdiv'), ('REVEL', '10', 'raw_revel', 'revel'), ('CADD', '10', 'raw_cadd', caddn), ('EVE', '10', 'raw_eve', 'eve'), ('AlphaMissense', '10', 'raw_alphamissense', 'am_official')] + [(k, '34', f's_new_{k}', k) for k in colmap if k != 'cadd']
CATS = ['scored_both', 'recovered_retrieval_failure', 'native_unavailable', 'non_snv', 'snv_not_in_source', 'old_only']
long, summ = ([], [])
for name, panel, oc, nc in SPEC:
    if oc not in X or nc not in X:
        print('skip', name)
        continue
    o, n = (X[oc].notna(), X[nc].notna())
    src = X.in_dbnsfp if nc != 'am_official' else pd.Series(True, index=X.index)
    cat = pd.Series(np.select([o & n, ~o & n, o & ~n, X.coord_status.ne('snv'), ~src], ['scored_both', 'recovered_retrieval_failure', 'old_only', 'non_snv', 'snv_not_in_source'], 'native_unavailable'), index=X.index)
    ct = pd.crosstab(X.target_gene, cat).reindex(columns=CATS, fill_value=0)
    ct.insert(0, 'method', name)
    ct.insert(1, 'panel', panel)
    long.append(ct.reset_index())
    both = o & n
    rho = spearmanr(X.loc[both, oc], X.loc[both, nc]).statistic if both.sum() > 10 else np.nan
    summ.append(dict(method=name, panel=panel, old=int(o.sum()), new=int(n.sum()), recovered=int((cat == CATS[1]).sum()), native=int((cat == CATS[2]).sum()), non_snv=int((cat == CATS[3]).sum()), not_in_src=int((cat == CATS[4]).sum()), old_only=int((cat == CATS[5]).sum()), rho_old_new=round(rho, 3)))
L = pd.concat(long)
L.to_csv(OUT / 'missingness_by_gene_method.csv', index=False)
print('\n=== MISSINGNESS SUMMARY (n = 4316 per method) ===')
print(pd.DataFrame(summ).to_string(index=False))
TEN = {'AM': 'am_official', 'SaProt': 'raw_saprot', 'REVEL': 'revel', 'E650': 'raw_esm2_650m', 'CADD': caddn, 'SIFT': 'sift', 'PPH2': 'polyphen2_hdiv', 'E150': 'raw_esm2_150m', 'ESM1v': 'raw_esm1v', 'EVE': 'eve'}
miss = [k for k, v in TEN.items() if v not in X]
if miss:
    print('\nWARNING: not available, left out of the intersection:', miss)
TEN = {k: v for k, v in TEN.items() if v in X}
X['old10'] = X.in_shared_all.astype(str).str.lower().isin(['true', '1', '1.0'])
X['new10'] = X[list(TEN.values())].notna().all(axis=1)
cov = X.groupby('target_gene')[list(TEN.values())].apply(lambda d: d.notna().mean().mul(100).round(0)).astype(int)
cov.columns = list(TEN)
g = X.groupby('target_gene').agg(n=('variant_id', 'size'), len=('protein_length', 'first'))
g['old%'] = X.groupby('target_gene').old10.mean().mul(100).round(1)
g['new%'] = X.groupby('target_gene').new10.mean().mul(100).round(1)
print('\n=== 10-METHOD SHARED SUBSET PER GENE (coverage % per method) ===')
print(g.join(cov).sort_values('len', ascending=False).to_string())
print(f'\nold: {int(X.old10.sum())}/{len(X)} ({100 * X.old10.mean():.1f}%), {X[X.old10].target_gene.nunique()} genes | new: {int(X.new10.sum())}/{len(X)} ({100 * X.new10.mean():.1f}%), {X[X.new10].target_gene.nunique()} genes')
oo = L[L.old_only > 0][['method', 'target_gene', 'old_only']].sort_values('old_only', ascending=False)
print('\nold_only (scored before, not now):')
print(oo.head(12).to_string(index=False))
