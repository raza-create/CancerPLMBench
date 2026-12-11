#!/usr/bin/env python3
"""02 fetch sequences"""
import requests
import pandas as pd
from pathlib import Path
import time
from Bio import SeqIO
from io import StringIO

def fetch_uniprot_sequence(uniprot_id, max_retries=3):
    url = f'https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta'
    for attempt in range(max_retries):
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                return response.text
            elif response.status_code == 404:
                print(f'  ⚠ Not found: {uniprot_id}')
                return None
            else:
                print(f'  ⚠ HTTP {response.status_code} for {uniprot_id}')
                time.sleep(1)
        except Exception as e:
            print(f'  ⚠ Error (attempt {attempt + 1}): {e}')
            time.sleep(2)
    return None

def find_ortholog(human_uniprot, species_name, gene_symbol):
    species_map = {'mouse': '10090', 'zebrafish': '7955'}
    if species_name not in species_map:
        return None
    tax_id = species_map[species_name]
    search_url = 'https://rest.uniprot.org/uniprotkb/search'
    query = f'(gene:{gene_symbol}) AND (organism_id:{tax_id}) AND (reviewed:true)'
    params = {'query': query, 'format': 'json', 'size': 1}
    try:
        response = requests.get(search_url, params=params, timeout=10)
        if response.status_code == 200:
            data = response.json()
            if data.get('results'):
                return data['results'][0]['primaryAccession']
    except:
        pass
    return None

def main():
    data_dir = Path('../data')
    output_dir = data_dir / 'sequences'
    output_dir.mkdir(parents=True, exist_ok=True)
    gene_file = data_dir / 'cancer_genes_curated.csv'
    df = pd.read_csv(gene_file)
    print('=' * 70)
    print(f'Fetching sequences for {len(df)} cancer genes')
    print('=' * 70)
    results = []
    for idx, row in df.iterrows():
        gene = row['gene_symbol']
        uniprot = row['uniprot_id']
        print(f'\n[{idx + 1}/{len(df)}] {gene} ({uniprot})')
        print('  Fetching human...')
        human_seq = fetch_uniprot_sequence(uniprot)
        if human_seq:
            human_file = output_dir / f'{gene}_{uniprot}_human.fasta'
            with open(human_file, 'w') as f:
                f.write(human_seq)
            seq_record = list(SeqIO.parse(StringIO(human_seq), 'fasta'))[0]
            human_length = len(seq_record.seq)
            result = {'gene_symbol': gene, 'human_uniprot': uniprot, 'human_length': human_length, 'human_file': str(human_file.name)}
            print('  Searching mouse ortholog...')
            mouse_id = find_ortholog(uniprot, 'mouse', gene)
            if mouse_id:
                print(f'    Found: {mouse_id}')
                mouse_seq = fetch_uniprot_sequence(mouse_id)
                if mouse_seq:
                    mouse_file = output_dir / f'{gene}_{mouse_id}_mouse.fasta'
                    with open(mouse_file, 'w') as f:
                        f.write(mouse_seq)
                    seq_record = list(SeqIO.parse(StringIO(mouse_seq), 'fasta'))[0]
                    result['mouse_uniprot'] = mouse_id
                    result['mouse_length'] = len(seq_record.seq)
                    result['mouse_file'] = str(mouse_file.name)
                time.sleep(0.3)
            print('  Searching zebrafish ortholog...')
            zfish_id = find_ortholog(uniprot, 'zebrafish', gene)
            if zfish_id:
                print(f'    Found: {zfish_id}')
                zfish_seq = fetch_uniprot_sequence(zfish_id)
                if zfish_seq:
                    zfish_file = output_dir / f'{gene}_{zfish_id}_zebrafish.fasta'
                    with open(zfish_file, 'w') as f:
                        f.write(zfish_seq)
                    seq_record = list(SeqIO.parse(StringIO(zfish_seq), 'fasta'))[0]
                    result['zebrafish_uniprot'] = zfish_id
                    result['zebrafish_length'] = len(seq_record.seq)
                    result['zebrafish_file'] = str(zfish_file.name)
                time.sleep(0.3)
            results.append(result)
            time.sleep(0.5)
        else:
            print(f'  ✗ Failed to fetch {gene}')
    results_df = pd.DataFrame(results)
    metadata_file = data_dir / 'sequence_metadata.csv'
    results_df.to_csv(metadata_file, index=False)
    print('\n' + '=' * 70)
    print('SUMMARY')
    print('=' * 70)
    print(f'Total genes: {len(df)}')
    print(f'Successfully fetched: {len(results)}')
    print(f'  With human: {len(results)}')
    print(f'  With mouse: {results_df['mouse_uniprot'].notna().sum()}')
    print(f'  With zebrafish: {results_df['zebrafish_uniprot'].notna().sum()}')
    print(f'\n✓ Sequences saved to: {output_dir}')
    print(f'✓ Metadata saved to: {metadata_file}')
if __name__ == '__main__':
    main()
