#!/usr/bin/env python3
"""05 extract esm2 150M"""
import torch
import esm
import pandas as pd
from pathlib import Path
from Bio import SeqIO
import numpy as np
from tqdm import tqdm
import gc

def load_model():
    print('Loading ESM-2 150M (downloads ~600MB on first run)...')
    model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f'Model loaded on: {device}')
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
        results = model(batch_tokens, repr_layers=[30], return_contacts=False, need_head_weights=True)
        embeddings = results['representations'][30][0, 1:-1, :]
        mean_emb = embeddings.mean(0).cpu().numpy()
        token_emb = embeddings.cpu().numpy()
        att = results['attentions'].squeeze(1)
        att = att[:, :, 1:-1, 1:-1]
        att_per_head = att.sum(dim=2).cpu().numpy()
        att_per_layer = att_per_head.mean(axis=1)
    del results, embeddings, batch_tokens
    torch.cuda.empty_cache()
    gc.collect()
    return {'mean_embedding': mean_emb, 'token_embeddings': token_emb, 'attention_per_layer': att_per_layer, 'attention_per_head': att_per_head, 'sequence_length': len(sequence)}

def main():
    data_dir = Path('../data')
    output_dir = Path('../results')
    model, alphabet, device = load_model()
    metadata = pd.read_csv(data_dir / 'sequence_metadata.csv')
    compact_dir = output_dir / 'esm2_150M_compact'
    compact_dir.mkdir(parents=True, exist_ok=True)
    print(f'\nProcessing {len(metadata)} genes with ESM-2 150M...')
    success = 0
    failed = []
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
                        result = extract_compact(model, alphabet, device, seq, protein_id)
                        np.savez_compressed(compact_dir / f'{protein_id}.npz', mean_embedding=result['mean_embedding'], token_embeddings=result['token_embeddings'], attention_per_layer=result['attention_per_layer'], attention_per_head=result['attention_per_head'], sequence_length=result['sequence_length'])
                        success += 1
                    except Exception as e:
                        failed.append((protein_id, str(e)[:80]))
                        torch.cuda.empty_cache()
                        gc.collect()
    print(f'\n{'=' * 50}')
    print(f'ESM-2 150M Extraction Complete')
    print(f'{'=' * 50}')
    print(f'Processed: {success}/89 proteins')
    print(f'Failed: {len(failed)}')
    if failed:
        for pid, err in failed[:5]:
            print(f'  {pid}: {err}')
    import subprocess
    size = subprocess.check_output(['du', '-sh', str(compact_dir)]).decode().split()[0]
    print(f'\nTotal size: {size}')
    print(f'Output: {compact_dir}/')
if __name__ == '__main__':
    main()
