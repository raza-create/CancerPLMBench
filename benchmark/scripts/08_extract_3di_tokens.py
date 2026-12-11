#!/usr/bin/env python3
"""08 extract 3di tokens"""
import subprocess
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import shutil
import tempfile

def pdb_to_3di(pdb_file, foldseek_path='foldseek'):
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        db_path = tmpdir / 'db'
        result = subprocess.run([foldseek_path, 'createdb', str(pdb_file), str(db_path)], capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f'createdb failed: {result.stderr[:200]}')
        aa_file = tmpdir / 'aa.fasta'
        result = subprocess.run([foldseek_path, 'lndb', f'{db_path}_h', f'{db_path}_ss_h'], capture_output=True, text=True)
        aa_result = subprocess.run([foldseek_path, 'convert2fasta', str(db_path), str(aa_file)], capture_output=True, text=True)
        if aa_result.returncode != 0:
            raise RuntimeError(f'AA convert2fasta failed: {aa_result.stderr[:200]}')
        ss_file = tmpdir / 'ss.fasta'
        ss_result = subprocess.run([foldseek_path, 'convert2fasta', f'{db_path}_ss', str(ss_file)], capture_output=True, text=True)
        if ss_result.returncode != 0:
            raise RuntimeError(f'3Di convert2fasta failed: {ss_result.stderr[:200]}')
        with open(aa_file) as f:
            lines = f.read().strip().split('\n')
            aa_seq = ''.join([l for l in lines if not l.startswith('>')])
        with open(ss_file) as f:
            lines = f.read().strip().split('\n')
            ss_seq = ''.join([l for l in lines if not l.startswith('>')])
        return (aa_seq, ss_seq)

def main():
    data_dir = Path('../data')
    struct_dir = data_dir / 'structures_alphafold'
    output_dir = data_dir / '3di_tokens'
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(data_dir / 'sequence_metadata.csv')
    proteins_to_process = []
    for idx, row in metadata.iterrows():
        gene = row['gene_symbol']
        for species in ['human', 'mouse', 'zebrafish']:
            uniprot_col = f'{species}_uniprot'
            if pd.notna(row.get(uniprot_col)):
                uniprot = row[uniprot_col]
                pdb_path = struct_dir / f'AF-{uniprot}.pdb'
                if pdb_path.exists():
                    proteins_to_process.append((f'{gene}_{species}', uniprot, pdb_path))
    print(f'Converting {len(proteins_to_process)} PDB structures to 3Di tokens...')
    success = 0
    failed = []
    results = {}
    for protein_id, uniprot, pdb_path in tqdm(proteins_to_process):
        try:
            aa_seq, ss_seq = pdb_to_3di(pdb_path)
            if len(aa_seq) != len(ss_seq):
                failed.append((protein_id, f'length mismatch: AA={len(aa_seq)}, 3Di={len(ss_seq)}'))
                continue
            results[protein_id] = {'uniprot': uniprot, 'aa_sequence': aa_seq, '3di_sequence': ss_seq, 'length': len(aa_seq)}
            success += 1
        except Exception as e:
            failed.append((protein_id, str(e)[:100]))
    import json
    output_file = output_dir / 'all_3di_tokens.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    fasta_dir = output_dir / 'fasta'
    fasta_dir.mkdir(exist_ok=True)
    for protein_id, data in results.items():
        with open(fasta_dir / f'{protein_id}_aa.fasta', 'w') as f:
            f.write(f'>{protein_id}\n{data['aa_sequence']}\n')
        with open(fasta_dir / f'{protein_id}_3di.fasta', 'w') as f:
            f.write(f'>{protein_id}\n{data['3di_sequence']}\n')
    print(f'\n{'=' * 60}')
    print(f'3Di Token Extraction Complete')
    print(f'{'=' * 60}')
    print(f'Success: {success}/{len(proteins_to_process)}')
    print(f'Failed:  {len(failed)}')
    if failed:
        print(f'\nFailed:')
        for pid, err in failed[:10]:
            print(f'  {pid}: {err}')
    print(f'\nOutput: {output_file}')
    print(f'Per-protein FASTAs: {fasta_dir}/')
    if results:
        first_key = list(results.keys())[0]
        first = results[first_key]
        print(f'\nExample ({first_key}, length={first['length']}):')
        print(f'  AA:  {first['aa_sequence'][:60]}...')
        print(f'  3Di: {first['3di_sequence'][:60]}...')
if __name__ == '__main__':
    main()
