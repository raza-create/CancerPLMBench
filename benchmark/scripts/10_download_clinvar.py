#!/usr/bin/env python3
"""10 download clinvar"""
import requests
import pandas as pd
from pathlib import Path
import gzip
import shutil
from tqdm import tqdm
import re

def download_clinvar(output_dir):
    url = 'https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz'
    output_file = output_dir / 'variant_summary.txt.gz'
    if output_file.exists() and output_file.stat().st_size > 100000000:
        print(f'Using cached file: {output_file}')
        return output_file
    print(f'Downloading ClinVar variant summary...')
    print(f'URL: {url}')
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    total = int(response.headers.get('content-length', 0))
    with open(output_file, 'wb') as f:
        with tqdm(total=total, unit='B', unit_scale=True, desc='ClinVar') as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))
    return output_file

def parse_protein_change(hgvs_p):
    if not isinstance(hgvs_p, str) or not hgvs_p:
        return None
    match = re.search('p\\.([A-Z][a-z]{2})(\\d+)([A-Z][a-z]{2})', hgvs_p)
    if not match:
        return None
    aa_map = {'Ala': 'A', 'Arg': 'R', 'Asn': 'N', 'Asp': 'D', 'Cys': 'C', 'Gln': 'Q', 'Glu': 'E', 'Gly': 'G', 'His': 'H', 'Ile': 'I', 'Leu': 'L', 'Lys': 'K', 'Met': 'M', 'Phe': 'F', 'Pro': 'P', 'Ser': 'S', 'Thr': 'T', 'Trp': 'W', 'Tyr': 'Y', 'Val': 'V', 'Ter': '*'}
    wt = aa_map.get(match.group(1))
    pos = int(match.group(2))
    mut = aa_map.get(match.group(3))
    if wt is None or mut is None or mut == '*':
        return None
    return (pos, wt, mut)

def classify_significance(sig_str):
    if not isinstance(sig_str, str):
        return 'other'
    s = sig_str.lower()
    if 'pathogenic' in s and 'likely' not in s and ('conflicting' not in s):
        return 'pathogenic'
    elif 'likely pathogenic' in s and 'conflicting' not in s:
        return 'likely_pathogenic'
    elif 'benign' in s and 'likely' not in s and ('conflicting' not in s):
        return 'benign'
    elif 'likely benign' in s and 'conflicting' not in s:
        return 'likely_benign'
    elif 'uncertain' in s:
        return 'vus'
    elif 'conflicting' in s:
        return 'conflicting'
    else:
        return 'other'

def main():
    data_dir = Path('../data')
    clinvar_dir = data_dir / 'clinvar'
    clinvar_dir.mkdir(parents=True, exist_ok=True)
    genes_df = pd.read_csv(data_dir / 'cancer_genes_curated.csv')
    target_genes = set(genes_df['gene_symbol'].str.upper().tolist())
    print(f'Target genes: {len(target_genes)}')
    clinvar_file = download_clinvar(clinvar_dir)
    print('\nParsing ClinVar (chunked, may take 2-3 minutes)...')
    relevant_cols = ['#AlleleID', 'Type', 'Name', 'GeneSymbol', 'ClinicalSignificance', 'ReviewStatus', 'PhenotypeList', 'Assembly']
    chunks_processed = 0
    matching_rows = []
    with gzip.open(clinvar_file, 'rt') as f:
        header = f.readline().strip().split('\t')
        print(f'ClinVar columns: {len(header)}')
    for chunk in tqdm(pd.read_csv(clinvar_file, sep='\t', compression='gzip', chunksize=100000, low_memory=False, dtype=str, on_bad_lines='skip'), desc='Reading chunks'):
        chunks_processed += 1
        chunk['gene_upper'] = chunk['GeneSymbol'].astype(str).str.upper()
        chunk_filtered = chunk[chunk['gene_upper'].apply(lambda x: any((g in x.split(';') for g in target_genes)))]
        if len(chunk_filtered) > 0:
            matching_rows.append(chunk_filtered)
    if not matching_rows:
        print('No matching variants found!')
        return
    df = pd.concat(matching_rows, ignore_index=True)
    print(f'\nFound {len(df)} ClinVar entries for our genes')
    df_grch38 = df[df['Assembly'] == 'GRCh38'].copy()
    print(f'After GRCh38 filter: {len(df_grch38)}')
    print('\nParsing protein changes...')
    df_grch38['parsed'] = df_grch38['Name'].apply(parse_protein_change)
    df_missense = df_grch38[df_grch38['parsed'].notna()].copy()
    print(f'Missense variants: {len(df_missense)}')
    df_missense['position'] = df_missense['parsed'].apply(lambda x: x[0])
    df_missense['wt_aa'] = df_missense['parsed'].apply(lambda x: x[1])
    df_missense['mut_aa'] = df_missense['parsed'].apply(lambda x: x[2])
    df_missense['variant_id'] = df_missense.apply(lambda r: f'{r['wt_aa']}{r['position']}{r['mut_aa']}', axis=1)
    df_missense['classification'] = df_missense['ClinicalSignificance'].apply(classify_significance)

    def extract_target_gene(gene_str):
        if not isinstance(gene_str, str):
            return None
        for g in gene_str.split(';'):
            if g.upper() in target_genes:
                return g.upper()
        return None
    df_missense['target_gene'] = df_missense['GeneSymbol'].apply(extract_target_gene)
    df_missense = df_missense[df_missense['target_gene'].notna()]
    output_df = df_missense[['target_gene', 'variant_id', 'position', 'wt_aa', 'mut_aa', 'classification', 'ClinicalSignificance', 'ReviewStatus', 'PhenotypeList']].drop_duplicates(subset=['target_gene', 'variant_id', 'classification'])
    output_file = clinvar_dir / 'all_genes_clinvar_variants.csv'
    output_df.to_csv(output_file, index=False)
    print(f'\n{'=' * 60}')
    print(f'ClinVar Processing Complete')
    print(f'{'=' * 60}')
    print(f'Total missense variants: {len(output_df)}')
    print(f'\nBy classification:')
    print(output_df['classification'].value_counts())
    print(f'\nBy gene (top 10):')
    print(output_df['target_gene'].value_counts().head(10))
    print(f'\nPathogenic vs Benign per gene (for genes with both):')
    pivot = output_df.pivot_table(index='target_gene', columns='classification', values='variant_id', aggfunc='count', fill_value=0)
    if 'pathogenic' in pivot.columns and 'benign' in pivot.columns:
        usable = pivot[(pivot.get('pathogenic', 0) > 0) & (pivot.get('benign', 0) + pivot.get('likely_benign', 0) > 0)]
        print(f'\nGenes with both P/LP and B/LB variants: {len(usable)}')
        print(usable.head(20))
    print(f'\nOutput: {output_file}')
if __name__ == '__main__':
    main()
