#!/usr/bin/env python3
"""Compute LLR scores using ESM-2 150M with sliding window."""
import torch
import esm
import pandas as pd
from pathlib import Path
from Bio import SeqIO
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
WINDOW = 1022

def compute_llr_windowed(model, alphabet, device, sequence, position, wt_aa, mut_aa):
    L = len(sequence)
    if position < 1 or position > L or sequence[position - 1] != wt_aa:
        return None
    if L <= WINDOW:
        window_seq = sequence
        local_pos = position
    else:
        half = WINDOW // 2
        start = max(0, position - 1 - half)
        end = start + WINDOW
        if end > L:
            end = L
            start = end - WINDOW
        window_seq = sequence[start:end]
        local_pos = position - 1 - start + 1
        if window_seq[local_pos - 1] != wt_aa:
            return None
    masked = window_seq[:local_pos - 1] + '<mask>' + window_seq[local_pos:]
    batch_converter = alphabet.get_batch_converter()
    _, _, tokens = batch_converter([('p', masked)])
    tokens = tokens.to(device)
    with torch.no_grad():
        logits = model(tokens)['logits']
    log_probs = torch.log_softmax(logits[0, local_pos], dim=-1)
    wt_idx = alphabet.get_idx(wt_aa)
    mut_idx = alphabet.get_idx(mut_aa)
    return (log_probs[mut_idx] - log_probs[wt_idx]).item()

def main():
    data_dir = Path('../data')
    output_dir = Path('../results')
    variants = pd.read_csv(data_dir / 'clinvar' / 'benchmark_variants.csv')
    seq_meta = pd.read_csv(data_dir / 'sequence_metadata.csv')
    seq_map = {}
    for _, row in seq_meta.iterrows():
        fasta = data_dir / 'sequences' / row['human_file']
        if fasta.exists():
            seq_map[row['gene_symbol']] = str(list(SeqIO.parse(fasta, 'fasta'))[0].seq)
    print('Loading ESM-2 150M...')
    model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
    model.eval()
    device = torch.device('cuda')
    model = model.to(device)
    print(f'Computing LLR for {len(variants)} variants...')
    results = []
    skipped = 0
    for _, row in tqdm(variants.iterrows(), total=len(variants)):
        gene = row['target_gene']
        if gene not in seq_map:
            skipped += 1
            continue
        try:
            llr = compute_llr_windowed(model, alphabet, device, seq_map[gene], int(row['position']), row['wt_aa'], row['mut_aa'])
            if llr is None:
                skipped += 1
                continue
            results.append({'target_gene': gene, 'variant_id': row['variant_id'], 'position': row['position'], 'wt_aa': row['wt_aa'], 'mut_aa': row['mut_aa'], 'label': row['label'], 'llr_esm2_150M': llr})
        except Exception:
            skipped += 1
    df = pd.DataFrame(results)
    out = output_dir / 'llr_esm2_150M.csv'
    df.to_csv(out, index=False)
    auc = roc_auc_score(df['label'], -df['llr_esm2_150M'])
    print(f'\nComputed: {len(df)}')
    print(f'Skipped:  {skipped}')
    print(f'ROC-AUC: {auc:.4f}')
    print(f'Pathogenic mean: {df[df.label == 1].llr_esm2_150M.mean():.3f}')
    print(f'Benign mean:     {df[df.label == 0].llr_esm2_150M.mean():.3f}')
    print(f'Output: {out}')
if __name__ == '__main__':
    main()
