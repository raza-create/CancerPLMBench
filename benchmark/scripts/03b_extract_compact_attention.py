#!/usr/bin/env python3
"""03b extract compact attention"""
import torch
import esm
import pandas as pd
from pathlib import Path
from Bio import SeqIO
import numpy as np
from tqdm import tqdm

def load_model():
    print('Loading ESM-2 650M...')
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    return (model, alphabet, device)

def extract_compact(model, alphabet, device, sequence, protein_id):
    batch_converter = alphabet.get_batch_converter()
    max_len = 1022
    if len(sequence) > max_len:
        sequence = sequence[:max_len]
    data = [(protein_id, sequence)]
    _, _, batch_tokens = batch_converter(data)
    batch_tokens = batch_tokens.to(device)
    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[33], return_contacts=False, need_head_weights=True)
        embeddings = results['representations'][33][0, 1:-1, :]
        mean_emb = embeddings.mean(0).cpu().numpy()
        token_emb = embeddings.cpu().numpy()
        att = results['attentions'].squeeze(1)
        att = att[:, :, 1:-1, 1:-1]
        att_per_head = att.sum(dim=2).cpu().numpy()
        att_per_layer = att_per_head.mean(axis=1)
    return {'mean_embedding': mean_emb, 'token_embeddings': token_emb, 'attention_per_layer': att_per_layer, 'attention_per_head': att_per_head, 'sequence_length': len(sequence)}

def main():
    data_dir = Path('../data')
    output_dir = Path('../results')
    model, alphabet, device = load_model()
    metadata = pd.read_csv(data_dir / 'sequence_metadata.csv')
    print(f'Processing {len(metadata)} genes (compact format)...')
    all_data = {}
    failed = []
    for idx, row in tqdm(metadata.iterrows(), total=len(metadata)):
        gene = row['gene_symbol']
        seq_dir = data_dir / 'sequences'
        for species in ['human', 'mouse', 'zebrafish']:
            file_col = f'{species}_file'
            if pd.notna(row.get(file_col)):
                fasta_file = seq_dir / row[file_col]
                if fasta_file.exists():
                    try:
                        record = list(SeqIO.parse(fasta_file, 'fasta'))[0]
                        seq = str(record.seq)
                        protein_id = f'{gene}_{species}'
                        result = extract_compact(model, alphabet, device, seq, protein_id)
                        all_data[protein_id] = result
                    except Exception as e:
                        failed.append((protein_id, str(e)))
                        print(f'\n  Failed {protein_id}: {e}')
    print('\nSaving compact data...')
    compact_dir = output_dir / 'esm2_650M_compact'
    compact_dir.mkdir(parents=True, exist_ok=True)
    for protein_id, data in all_data.items():
        np.savez_compressed(compact_dir / f'{protein_id}.npz', mean_embedding=data['mean_embedding'], token_embeddings=data['token_embeddings'], attention_per_layer=data['attention_per_layer'], attention_per_head=data['attention_per_head'], sequence_length=data['sequence_length'])
    print(f'\nProcessed: {len(all_data)} proteins')
    print(f'Failed: {len(failed)}')
    print(f'Output: {compact_dir}/')
    import subprocess
    size = subprocess.check_output(['du', '-sh', str(compact_dir)]).decode().split()[0]
    print(f'Total size: {size} (vs 101GB before)')
if __name__ == '__main__':
    main()
