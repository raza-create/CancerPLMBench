#!/usr/bin/env python3
"""Compute LLR scores using ESM-2 650M masked marginal probability."""
import torch
import esm
import pandas as pd
from pathlib import Path
from Bio import SeqIO
import numpy as np
from tqdm import tqdm

def load_model():
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return (model.to(device), alphabet, device)

def compute_llr(model, alphabet, device, sequence, position, wt_aa, mut_aa):
    batch_converter = alphabet.get_batch_converter()
    max_len = 1022
    if len(sequence) > max_len:
        if position > max_len:
            return None
        sequence = sequence[:max_len]
    if position > len(sequence) or position < 1:
        return None
    if sequence[position - 1] != wt_aa:
        return None
    masked_seq = sequence[:position - 1] + '<mask>' + sequence[position:]
    _, _, batch_tokens = batch_converter([('p', masked_seq)])
    batch_tokens = batch_tokens.to(device)
    with torch.no_grad():
        results = model(batch_tokens)
        logits = results['logits']
    token_pos = position
    log_probs = torch.log_softmax(logits[0, token_pos], dim=-1)
    wt_idx = alphabet.get_idx(wt_aa)
    mut_idx = alphabet.get_idx(mut_aa)
    wt_logp = log_probs[wt_idx].item()
    mut_logp = log_probs[mut_idx].item()
    return mut_logp - wt_logp

def main():
    data_dir = Path('../data')
    output_dir = Path('../results')
    variants = pd.read_csv(data_dir / 'clinvar' / 'benchmark_variants.csv')
    seq_meta = pd.read_csv(data_dir / 'sequence_metadata.csv')
    seq_map = {}
    for _, row in seq_meta.iterrows():
        gene = row['gene_symbol']
        fasta = data_dir / 'sequences' / row['human_file']
        if fasta.exists():
            rec = list(SeqIO.parse(fasta, 'fasta'))[0]
            seq_map[gene] = str(rec.seq)
    print(f'Loaded sequences for {len(seq_map)} genes')
    print(f'Computing LLR for {len(variants)} variants...')
    model, alphabet, device = load_model()
    results = []
    skipped = 0
    for _, row in tqdm(variants.iterrows(), total=len(variants)):
        gene = row['target_gene']
        if gene not in seq_map:
            skipped += 1
            continue
        try:
            llr = compute_llr(model, alphabet, device, seq_map[gene], int(row['position']), row['wt_aa'], row['mut_aa'])
            if llr is None:
                skipped += 1
                continue
            results.append({'target_gene': gene, 'variant_id': row['variant_id'], 'position': row['position'], 'wt_aa': row['wt_aa'], 'mut_aa': row['mut_aa'], 'label': row['label'], 'llr_esm2_650M': llr})
        except Exception as e:
            skipped += 1
    df = pd.DataFrame(results)
    out = output_dir / 'llr_esm2_650M.csv'
    df.to_csv(out, index=False)
    print(f'\nComputed: {len(df)}')
    print(f'Skipped:  {skipped}')
    print(f'Output:   {out}')
    print(f'\nPathogenic mean LLR: {df[df.label == 1].llr_esm2_650M.mean():.3f}')
    print(f'Benign mean LLR:     {df[df.label == 0].llr_esm2_650M.mean():.3f}')
if __name__ == '__main__':
    main()
