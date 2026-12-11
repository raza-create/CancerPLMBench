#!/usr/bin/env python3
"""06 extract prott5"""
import torch
from transformers import T5EncoderModel, T5Tokenizer
import pandas as pd
from pathlib import Path
from Bio import SeqIO
import numpy as np
from tqdm import tqdm
import gc
import re

def load_model():
    print('Loading ProtT5-XL-U50 (downloads ~5GB on first run)...')
    model_name = 'Rostlab/prot_t5_xl_half_uniref50-enc'
    tokenizer = T5Tokenizer.from_pretrained(model_name, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(model_name, torch_dtype=torch.float16)
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f'Model loaded on: {device}')
    return (model, tokenizer, device)

def extract_compact(model, tokenizer, device, sequence, protein_id):
    max_len = 1022
    if len(sequence) > max_len:
        sequence = sequence[:max_len]
    seq_formatted = ' '.join(list(re.sub('[UZOB]', 'X', sequence)))
    inputs = tokenizer(seq_formatted, return_tensors='pt', padding=False, add_special_tokens=True)
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_attentions=True, output_hidden_states=False)
        embeddings = outputs.last_hidden_state[0]
        embeddings = embeddings[:-1]
        mean_emb = embeddings.mean(0).cpu().float().numpy()
        token_emb = embeddings.cpu().float().numpy()
        attentions = outputs.attentions
        att_stack = torch.stack(attentions, dim=0)
        att_stack = att_stack.squeeze(1)
        att_stack = att_stack[:, :, :-1, :-1]
        att_per_head = att_stack.sum(dim=2).cpu().float().numpy()
        att_per_layer = att_per_head.mean(axis=1)
    del outputs, embeddings, attentions, att_stack, input_ids
    torch.cuda.empty_cache()
    gc.collect()
    return {'mean_embedding': mean_emb, 'token_embeddings': token_emb, 'attention_per_layer': att_per_layer, 'attention_per_head': att_per_head, 'sequence_length': len(sequence)}

def main():
    data_dir = Path('../data')
    output_dir = Path('../results')
    model, tokenizer, device = load_model()
    metadata = pd.read_csv(data_dir / 'sequence_metadata.csv')
    compact_dir = output_dir / 'prott5_compact'
    compact_dir.mkdir(parents=True, exist_ok=True)
    print(f'\nProcessing {len(metadata)} genes with ProtT5-XL...')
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
                        result = extract_compact(model, tokenizer, device, seq, protein_id)
                        np.savez_compressed(compact_dir / f'{protein_id}.npz', mean_embedding=result['mean_embedding'], token_embeddings=result['token_embeddings'], attention_per_layer=result['attention_per_layer'], attention_per_head=result['attention_per_head'], sequence_length=result['sequence_length'])
                        success += 1
                    except Exception as e:
                        failed.append((protein_id, str(e)[:80]))
                        torch.cuda.empty_cache()
                        gc.collect()
    print(f'\n{'=' * 50}')
    print(f'ProtT5-XL Extraction Complete')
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
