#!/usr/bin/env python3
"""03 extract esm2 embeddings"""
import torch
import esm
import pandas as pd
from pathlib import Path
from Bio import SeqIO
import numpy as np
from tqdm import tqdm

def load_esm2_model():
    print('Loading ESM-2 model...')
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f'Model loaded on: {device}')
    return (model, alphabet, device)

def extract_embeddings_and_attention(model, alphabet, device, sequence, protein_id):
    batch_converter = alphabet.get_batch_converter()
    max_len = 1022
    if len(sequence) > max_len:
        print(f'  ⚠ Truncating {protein_id} from {len(sequence)} to {max_len} aa')
        sequence = sequence[:max_len]
    data = [(protein_id, sequence)]
    batch_labels, batch_strs, batch_tokens = batch_converter(data)
    batch_tokens = batch_tokens.to(device)
    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[33], return_contacts=False, need_head_weights=True)
        embeddings = results['representations'][33]
        seq_embedding = embeddings[0, 1:-1, :].mean(0)
        attention_maps = results['attentions']
        attention_maps = attention_maps.squeeze(1)
        attention_maps = attention_maps[:, :, 1:-1, 1:-1]
    return (seq_embedding.cpu().numpy(), attention_maps.cpu().numpy())

def process_all_sequences():
    data_dir = Path('../data')
    seq_dir = data_dir / 'sequences'
    output_dir = Path('../results')
    output_dir.mkdir(parents=True, exist_ok=True)
    model, alphabet, device = load_esm2_model()
    metadata = pd.read_csv(data_dir / 'sequence_metadata.csv')
    print(f'\nProcessing {len(metadata)} genes (human + mouse + zebrafish where available)...')
    embeddings_dict = {}
    attention_dir = output_dir / 'attention_matrices'
    attention_dir.mkdir(parents=True, exist_ok=True)
    for idx, row in tqdm(metadata.iterrows(), total=len(metadata)):
        gene = row['gene_symbol']
        human_file = seq_dir / row['human_file']
        if human_file.exists():
            record = list(SeqIO.parse(human_file, 'fasta'))[0]
            seq = str(record.seq)
            protein_id = f'{gene}_human'
            try:
                emb, att = extract_embeddings_and_attention(model, alphabet, device, seq, protein_id)
                embeddings_dict[protein_id] = emb
                np.savez_compressed(attention_dir / f'{protein_id}_attention.npz', attention=att)
            except Exception as e:
                print(f'  ✗ Failed {protein_id}: {e}')
        if pd.notna(row.get('mouse_file')):
            mouse_file = seq_dir / row['mouse_file']
            if mouse_file.exists():
                record = list(SeqIO.parse(mouse_file, 'fasta'))[0]
                seq = str(record.seq)
                protein_id = f'{gene}_mouse'
                try:
                    emb, att = extract_embeddings_and_attention(model, alphabet, device, seq, protein_id)
                    embeddings_dict[protein_id] = emb
                    np.savez_compressed(attention_dir / f'{protein_id}_attention.npz', attention=att)
                except Exception as e:
                    print(f'  ✗ Failed {protein_id}: {e}')
        if pd.notna(row.get('zebrafish_file')):
            zfish_file = seq_dir / row['zebrafish_file']
            if zfish_file.exists():
                record = list(SeqIO.parse(zfish_file, 'fasta'))[0]
                seq = str(record.seq)
                protein_id = f'{gene}_zebrafish'
                try:
                    emb, att = extract_embeddings_and_attention(model, alphabet, device, seq, protein_id)
                    embeddings_dict[protein_id] = emb
                    np.savez_compressed(attention_dir / f'{protein_id}_attention.npz', attention=att)
                except Exception as e:
                    print(f'  ✗ Failed {protein_id}: {e}')
    print('\nSaving embeddings...')
    np.savez_compressed(output_dir / 'esm2_650M_embeddings.npz', **embeddings_dict)
    print(f'\n✓ Processed {len(embeddings_dict)} protein sequences')
    print(f'✓ Embeddings: {output_dir / 'esm2_650M_embeddings.npz'}')
    print(f'✓ Attention matrices: {attention_dir}/')
    print(f'\nAttention tensor shape per protein: (33 layers, 20 heads, L, L)')
if __name__ == '__main__':
    process_all_sequences()
