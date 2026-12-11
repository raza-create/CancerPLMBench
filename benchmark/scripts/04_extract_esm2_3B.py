#!/usr/bin/env python3
"""04 extract esm2 3B"""
import torch
import esm
import pandas as pd
from pathlib import Path
from Bio import SeqIO
import numpy as np
from tqdm import tqdm
import gc
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

def load_model():
    print('Loading ESM-2 3B...')
    model, alphabet = esm.pretrained.esm2_t36_3B_UR50D()
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f'Model loaded on: {device}')
    return (model, alphabet, device)

def extract_mean_embedding(model, alphabet, device, sequence, protein_id):
    batch_converter = alphabet.get_batch_converter()
    max_len = 1022
    truncated = False
    if len(sequence) > max_len:
        sequence = sequence[:max_len]
        truncated = True
    data = [(protein_id, sequence)]
    _, _, batch_tokens = batch_converter(data)
    batch_tokens = batch_tokens.to(device)
    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[36], return_contacts=False)
        embeddings = results['representations'][36]
        mean_emb = embeddings[0, 1:-1, :].mean(0)
        mean_emb_np = mean_emb.cpu().numpy()
        token_emb_np = embeddings[0, 1:-1, :].cpu().numpy()
    del results, embeddings, mean_emb, batch_tokens
    torch.cuda.empty_cache()
    gc.collect()
    return {'mean_embedding': mean_emb_np, 'token_embeddings': token_emb_np, 'sequence_length': len(sequence), 'truncated': truncated}

def main():
    data_dir = Path('../data')
    output_dir = Path('../results')
    model, alphabet, device = load_model()
    metadata = pd.read_csv(data_dir / 'sequence_metadata.csv')
    import shutil
    compact_dir = output_dir / 'esm2_3B_compact'
    if compact_dir.exists():
        shutil.rmtree(compact_dir)
    compact_dir.mkdir(parents=True, exist_ok=True)
    print(f'\nProcessing {len(metadata)} genes with ESM-2 3B...')
    success = 0
    failed = []
    truncated_count = 0
    for idx, row in tqdm(metadata.iterrows(), total=len(metadata)):
        gene = row['gene_symbol']
        seq_dir = data_dir / 'sequences'
        for species in ['human', 'mouse', 'zebrafish']:
            file_col = f'{species}_file'
            if pd.notna(row.get(file_col)):
                fasta_file = seq_dir / row[file_col]
                if fasta_file.exists():
                    protein_id = f'{gene}_{species}'
                    try:
                        record = list(SeqIO.parse(fasta_file, 'fasta'))[0]
                        seq = str(record.seq)
                        result = extract_mean_embedding(model, alphabet, device, seq, protein_id)
                        if result['truncated']:
                            truncated_count += 1
                        np.savez_compressed(compact_dir / f'{protein_id}.npz', mean_embedding=result['mean_embedding'], token_embeddings=result['token_embeddings'], sequence_length=result['sequence_length'], truncated=result['truncated'])
                        success += 1
                    except Exception as e:
                        failed.append((protein_id, str(e)[:80]))
                        torch.cuda.empty_cache()
                        gc.collect()
    print(f'\n{'=' * 50}')
    print(f'ESM-2 3B Extraction Complete')
    print(f'{'=' * 50}')
    print(f'Processed:  {success}/89 proteins')
    print(f'Failed:     {len(failed)}')
    print(f'Truncated:  {truncated_count} (sequences >1022 aa)')
    if failed:
        print(f'\nFailed proteins:')
        for pid, err in failed:
            print(f'  {pid}: {err}')
    import subprocess
    size = subprocess.check_output(['du', '-sh', str(compact_dir)]).decode().split()[0]
    print(f'\nTotal size: {size}')
    print(f'Output: {compact_dir}/')
if __name__ == '__main__':
    main()
