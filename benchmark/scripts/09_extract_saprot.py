#!/usr/bin/env python3
"""09 extract saprot"""
import torch
from transformers import EsmTokenizer, EsmModel
import pandas as pd
from pathlib import Path
import numpy as np
from tqdm import tqdm
import gc
import json

def load_model():
    print('Loading SaProt 650M with eager attention...')
    model_name = 'westlake-repl/SaProt_650M_AF2'
    tokenizer = EsmTokenizer.from_pretrained(model_name)
    model = EsmModel.from_pretrained(model_name, attn_implementation='eager')
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f'Model loaded on: {device}')
    return (model, tokenizer, device)

def combine_aa_3di(aa_seq, ss_seq):
    if len(aa_seq) != len(ss_seq):
        raise ValueError(f'Length mismatch: AA={len(aa_seq)}, 3Di={len(ss_seq)}')
    combined = ''
    for aa, ss in zip(aa_seq, ss_seq.lower()):
        combined += aa + ss
    return combined

def extract_compact(model, tokenizer, device, combined_seq, protein_id):
    max_residues = 1022
    if len(combined_seq) > max_residues * 2:
        combined_seq = combined_seq[:max_residues * 2]
    inputs = tokenizer(combined_seq, return_tensors='pt').to(device)
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)
        embeddings = outputs.last_hidden_state[0, 1:-1, :]
        mean_emb = embeddings.mean(0).cpu().numpy()
        token_emb = embeddings.cpu().numpy()
        attentions = outputs.attentions
        if attentions is None:
            raise RuntimeError('Model returned None for attentions')
        att_stack = torch.stack(attentions, dim=0).squeeze(1)
        att_stack = att_stack[:, :, 1:-1, 1:-1]
        att_per_head = att_stack.sum(dim=2).cpu().numpy()
        att_per_layer = att_per_head.mean(axis=1)
    del outputs, embeddings, attentions, att_stack
    torch.cuda.empty_cache()
    gc.collect()
    return {'mean_embedding': mean_emb, 'token_embeddings': token_emb, 'attention_per_layer': att_per_layer, 'attention_per_head': att_per_head, 'sequence_length': len(combined_seq) // 2}

def main():
    data_dir = Path('../data')
    output_dir = Path('../results')
    tokens_file = data_dir / '3di_tokens' / 'all_3di_tokens.json'
    with open(tokens_file) as f:
        tokens_data = json.load(f)
    print(f'Loaded 3Di tokens for {len(tokens_data)} proteins')
    model, tokenizer, device = load_model()
    import shutil
    compact_dir = output_dir / 'saprot_compact'
    if compact_dir.exists():
        shutil.rmtree(compact_dir)
    compact_dir.mkdir(parents=True, exist_ok=True)
    print(f'\nProcessing {len(tokens_data)} proteins...')
    success = 0
    failed = []
    for protein_id, data in tqdm(tokens_data.items()):
        try:
            aa_seq = data['aa_sequence']
            ss_seq = data['3di_sequence']
            combined = combine_aa_3di(aa_seq, ss_seq)
            result = extract_compact(model, tokenizer, device, combined, protein_id)
            np.savez_compressed(compact_dir / f'{protein_id}.npz', mean_embedding=result['mean_embedding'], token_embeddings=result['token_embeddings'], attention_per_layer=result['attention_per_layer'], attention_per_head=result['attention_per_head'], sequence_length=result['sequence_length'])
            success += 1
        except Exception as e:
            failed.append((protein_id, str(e)[:120]))
            torch.cuda.empty_cache()
            gc.collect()
    print(f'\n{'=' * 60}')
    print(f'SaProt Extraction Complete')
    print(f'{'=' * 60}')
    print(f'Processed: {success}/{len(tokens_data)}')
    print(f'Failed:    {len(failed)}')
    if failed:
        for pid, err in failed[:10]:
            print(f'  {pid}: {err}')
    import subprocess
    size = subprocess.check_output(['du', '-sh', str(compact_dir)]).decode().split()[0]
    print(f'\nTotal size: {size}')
if __name__ == '__main__':
    main()
