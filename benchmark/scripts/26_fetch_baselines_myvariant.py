#!/usr/bin/env python3
"""26 fetch baselines myvariant"""
import requests
import pandas as pd
from pathlib import Path
from Bio import SeqIO
from tqdm import tqdm
import time

def fetch_gene_variants(gene_symbol, max_size=10000):
    url = 'https://myvariant.info/v1/query'
    fields = ['dbnsfp.aa.ref', 'dbnsfp.aa.alt', 'dbnsfp.aa.pos', 'dbnsfp.genename', 'dbnsfp.sift.converted_rankscore', 'dbnsfp.polyphen2.hdiv.rankscore', 'dbnsfp.revel.rankscore', 'dbnsfp.eve.rankscore', 'cadd.phred', 'cadd.consscore', '_id']
    params = {'q': f'dbnsfp.genename:{gene_symbol}', 'fields': ','.join(fields), 'size': 1000, 'from': 0}
    all_hits = []
    while True:
        for attempt in range(3):
            try:
                r = requests.get(url, params=params, timeout=30)
                if r.status_code == 200:
                    data = r.json()
                    break
                time.sleep(1)
            except Exception:
                time.sleep(2)
        else:
            return all_hits
        hits = data.get('hits', [])
        all_hits.extend(hits)
        total = data.get('total', 0)
        if len(all_hits) >= total or len(hits) == 0:
            break
        params['from'] = len(all_hits)
        if len(all_hits) >= max_size:
            break
        time.sleep(0.2)
    return all_hits

def parse_aa_arrays(aa_obj):
    if not aa_obj:
        return []
    if isinstance(aa_obj, dict):
        aa_list = [aa_obj]
    elif isinstance(aa_obj, list):
        aa_list = [x for x in aa_obj if isinstance(x, dict)]
    else:
        return []
    triples = []
    for aa in aa_list:
        ref = aa.get('ref')
        alt = aa.get('alt')
        pos = aa.get('pos')
        if ref is None or alt is None or pos is None:
            continue
        if not isinstance(pos, list):
            pos = [pos]
        for p in pos:
            if p is not None:
                try:
                    triples.append((ref, int(p), alt))
                except (ValueError, TypeError):
                    pass
    return triples

def extract_scores(hit):
    dbn = hit.get('dbnsfp', {}) or {}
    cadd = hit.get('cadd', {}) or {}

    def safe_get(d, path):
        for k in path.split('.'):
            if isinstance(d, dict):
                d = d.get(k)
            else:
                return None
        return d

    def to_float(x):
        if x is None:
            return None
        if isinstance(x, list):
            x = [v for v in x if v is not None]
            if not x:
                return None
            try:
                return float(max(x))
            except:
                return None
        try:
            return float(x)
        except:
            return None
    return {'sift': to_float(safe_get(dbn, 'sift.converted_rankscore')), 'polyphen2': to_float(safe_get(dbn, 'polyphen2.hdiv.rankscore')), 'revel': to_float(safe_get(dbn, 'revel.rankscore')), 'eve': to_float(safe_get(dbn, 'eve.rankscore')), 'cadd_phred': to_float(cadd.get('phred'))}

def main():
    data_dir = Path('../data')
    output_dir = Path('../results')
    variants = pd.read_csv(data_dir / 'clinvar' / 'benchmark_variants.csv')
    genes = sorted(variants['target_gene'].unique())
    print(f'Fetching baselines for {len(genes)} genes, {len(variants)} variants')
    all_scores = []
    for gene in tqdm(genes):
        try:
            hits = fetch_gene_variants(gene)
        except Exception as e:
            print(f'\n  {gene} failed: {e}')
            continue
        gene_lookup = {}
        for hit in hits:
            aa = hit.get('dbnsfp', {}).get('aa', {})
            triples = parse_aa_arrays(aa)
            scores = extract_scores(hit)
            for ref, pos, alt in triples:
                key = (pos, ref, alt)
                if key not in gene_lookup:
                    gene_lookup[key] = scores
                else:
                    for k in scores:
                        if gene_lookup[key].get(k) is None and scores.get(k) is not None:
                            gene_lookup[key][k] = scores[k]
        sub = variants[variants['target_gene'] == gene]
        for _, v in sub.iterrows():
            key = (int(v['position']), v['wt_aa'], v['mut_aa'])
            sc = gene_lookup.get(key, {})
            all_scores.append({'target_gene': gene, 'variant_id': v['variant_id'], 'position': v['position'], 'wt_aa': v['wt_aa'], 'mut_aa': v['mut_aa'], 'label': v['label'], 'sift': sc.get('sift'), 'polyphen2': sc.get('polyphen2'), 'revel': sc.get('revel'), 'eve': sc.get('eve'), 'cadd_phred': sc.get('cadd_phred')})
        time.sleep(0.3)
    df = pd.DataFrame(all_scores)
    out = output_dir / 'baselines_dbnsfp.csv'
    df.to_csv(out, index=False)
    print(f'\n{'=' * 60}')
    print(f'Saved {len(df)} variants to {out}')
    print(f'\nCoverage per method (fraction non-null):')
    for col in ['sift', 'polyphen2', 'revel', 'eve', 'cadd_phred']:
        cov = df[col].notna().sum()
        print(f'  {col:12s}: {cov}/{len(df)} ({100 * cov / len(df):.1f}%)')
    from sklearn.metrics import roc_auc_score
    print(f'\nQuick ROC-AUC (variants where score available):')
    for col in ['sift', 'polyphen2', 'revel', 'eve', 'cadd_phred']:
        sub = df[df[col].notna()]
        if len(sub) > 30 and sub['label'].nunique() > 1:
            auc = roc_auc_score(sub['label'], sub[col])
            print(f'  {col:12s}: n={len(sub):5d}, AUC={auc:.4f}')
if __name__ == '__main__':
    main()
