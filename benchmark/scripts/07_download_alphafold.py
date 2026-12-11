#!/usr/bin/env python3
"""07 download alphafold"""
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import time

def get_alphafold_urls(uniprot_id, max_retries=3):
    api_url = f'https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}'
    for attempt in range(max_retries):
        try:
            response = requests.get(api_url, timeout=20)
            if response.status_code == 200:
                data = response.json()
                if data and len(data) > 0:
                    entry = data[0]
                    return {'pdbUrl': entry.get('pdbUrl'), 'amUrl': entry.get('amAnnotationsUrl')}
            elif response.status_code == 404:
                return None
            time.sleep(1)
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(2)
    return None

def download_file(url, output_path, max_retries=3):
    if output_path.exists() and output_path.stat().st_size > 500:
        return 'cached'
    for attempt in range(max_retries):
        try:
            response = requests.get(url, timeout=30)
            if response.status_code == 200:
                with open(output_path, 'wb') as f:
                    f.write(response.content)
                return 'downloaded'
            time.sleep(1)
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(2)
    return 'failed'

def main():
    data_dir = Path('../data')
    struct_dir = data_dir / 'structures_alphafold'
    am_dir = data_dir / 'alphamissense_scores'
    struct_dir.mkdir(parents=True, exist_ok=True)
    am_dir.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(data_dir / 'sequence_metadata.csv')
    download_list = []
    for idx, row in metadata.iterrows():
        gene = row['gene_symbol']
        for species in ['human', 'mouse', 'zebrafish']:
            uniprot_col = f'{species}_uniprot'
            if pd.notna(row.get(uniprot_col)):
                download_list.append((f'{gene}_{species}', row[uniprot_col], species))
    print(f'Downloading AlphaFold v6 structures for {len(download_list)} proteins...')
    print('(Also downloading AlphaMissense scores for human proteins)\n')
    results = {'pdb_downloaded': 0, 'pdb_cached': 0, 'pdb_failed': 0, 'am_downloaded': 0, 'am_cached': 0, 'am_failed': 0}
    failed_list = []
    for protein_id, uniprot_id, species in tqdm(download_list):
        urls = get_alphafold_urls(uniprot_id)
        if urls is None:
            results['pdb_failed'] += 1
            failed_list.append((protein_id, uniprot_id, 'no API response'))
            continue
        if urls.get('pdbUrl'):
            pdb_path = struct_dir / f'AF-{uniprot_id}.pdb'
            status = download_file(urls['pdbUrl'], pdb_path)
            if status == 'downloaded':
                results['pdb_downloaded'] += 1
            elif status == 'cached':
                results['pdb_cached'] += 1
            else:
                results['pdb_failed'] += 1
                failed_list.append((protein_id, uniprot_id, f'pdb {status}'))
        if species == 'human' and urls.get('amUrl'):
            am_path = am_dir / f'{uniprot_id}_AM.csv'
            status = download_file(urls['amUrl'], am_path)
            if status == 'downloaded':
                results['am_downloaded'] += 1
            elif status == 'cached':
                results['am_cached'] += 1
            else:
                results['am_failed'] += 1
        time.sleep(0.1)
    print(f'\n{'=' * 60}')
    print(f'Download Complete')
    print(f'{'=' * 60}')
    print(f'PDB Structures:')
    print(f'  Downloaded: {results['pdb_downloaded']}')
    print(f'  Cached:     {results['pdb_cached']}')
    print(f'  Failed:     {results['pdb_failed']}')
    print(f'  Total:      {results['pdb_downloaded'] + results['pdb_cached']}/{len(download_list)}')
    print(f'\nAlphaMissense Scores (human):')
    print(f'  Downloaded: {results['am_downloaded']}')
    print(f'  Cached:     {results['am_cached']}')
    print(f'  Failed:     {results['am_failed']}')
    if failed_list:
        print(f'\nFailed proteins:')
        for pid, uid, reason in failed_list[:10]:
            print(f'  {pid} ({uid}): {reason}')
        if len(failed_list) > 10:
            print(f'  ... and {len(failed_list) - 10} more')
    import subprocess
    pdb_size = subprocess.check_output(['du', '-sh', str(struct_dir)]).decode().split()[0]
    am_size = subprocess.check_output(['du', '-sh', str(am_dir)]).decode().split()[0]
    print(f'\nPDB structures: {pdb_size}')
    print(f'AM scores:      {am_size}')
if __name__ == '__main__':
    main()
