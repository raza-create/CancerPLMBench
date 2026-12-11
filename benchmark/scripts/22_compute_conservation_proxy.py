#!/usr/bin/env python3
"""22 compute conservation proxy"""
import torch
import esm
import pandas as pd
from pathlib import Path
from Bio import SeqIO
from tqdm import tqdm
import numpy as np
import gc
WINDOW = 1022

def compute_position_logp(model, alphabet, device, sequence, batch_size=32):
    bc = alphabet.get_batch_converter()
    L = len(sequence)
    if L > WINDOW:
        return None
    log_probs = np.zeros(L, dtype=np.float32)
    masked_seqs = []
    for i in range(L):
        masked = sequence[:i] + '<mask>' + sequence[i + 1:]
        masked_seqs.append((f'p{i}', masked))
    for start in range(0, L, batch_size):
        batch = masked_seqs[start:start + batch_size]
        _, _, tokens = bc(batch)
        tokens = tokens.to(device)
        with torch.no_grad():
            logits = model(tokens)['logits']
        for b_idx, (label, seq) in enumerate(batch):
            i = int(label[1:])
            token_pos = i + 1
            lp = torch.log_softmax(logits[b_idx, token_pos], dim=-1)
            wt_idx = alphabet.get_idx(sequence[i])
            log_probs[i] = lp[wt_idx].item()
        del logits
    torch.cuda.empty_cache()
    gc.collect()
    return log_probs

def compute_long_protein(model, alphabet, device, sequence):
    bc = alphabet.get_batch_converter()
    L = len(sequence)
    log_probs = np.full(L, np.nan, dtype=np.float32)
    stride = WINDOW // 2
    for win_start in range(0, L, stride):
        win_end = min(win_start + WINDOW, L)
        if win_end - win_start < 100:
            break
        window = sequence[win_start:win_end]
        win_L = len(window)
        if win_start == 0:
            score_start = 0
            score_end = min(win_L * 3 // 4, win_L)
        elif win_end == L:
            score_start = win_L // 4
            score_end = win_L
        else:
            score_start = win_L // 4
            score_end = win_L * 3 // 4
        for local_i in range(score_start, score_end):
            global_i = win_start + local_i
            if not np.isnan(log_probs[global_i]):
                continue
            masked = window[:local_i] + '<mask>' + window[local_i + 1:]
            _, _, tokens = bc([('p', masked)])
            tokens = tokens.to(device)
            with torch.no_grad():
                logits = model(tokens)['logits']
            lp = torch.log_softmax(logits[0, local_i + 1], dim=-1)
            wt_idx = alphabet.get_idx(window[local_i])
            log_probs[global_i] = lp[wt_idx].item()
        torch.cuda.empty_cache()
        gc.collect()
    return log_probs

def main():
    data_dir = Path('../data')
    output_dir = Path('../results')
    out_dir = output_dir / 'conservation_proxy'
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_meta = pd.read_csv(data_dir / 'sequence_metadata.csv')
    variants = pd.read_csv(output_dir / 'llr_all_4models_shared.csv')
    needed_genes = set(variants['target_gene'].unique())
    print(f'Computing conservation for {len(needed_genes)} genes...')
    print('Loading ESM-2 650M...')
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model.eval()
    device = torch.device('cuda')
    model = model.to(device)
    for _, row in tqdm(seq_meta.iterrows(), total=len(seq_meta)):
        gene = row['gene_symbol']
        if gene not in needed_genes:
            continue
        out_file = out_dir / f'{gene}_human.npy'
        if out_file.exists():
            continue
        fasta = data_dir / 'sequences' / row['human_file']
        if not fasta.exists():
            continue
        seq = str(list(SeqIO.parse(fasta, 'fasta'))[0].seq)
        try:
            if len(seq) <= WINDOW:
                lp = compute_position_logp(model, alphabet, device, seq)
            else:
                lp = compute_long_protein(model, alphabet, device, seq)
            if lp is not None:
                np.save(out_file, lp)
        except Exception as e:
            print(f'\n  Failed {gene}: {e}')
            torch.cuda.empty_cache()
            gc.collect()
    files = list(out_dir.glob('*.npy'))
    print(f'\n{'=' * 60}')
    print(f'Conservation proxy computed for {len(files)} genes')
    print(f'Output: {out_dir}/')
    if (out_dir / 'TP53_human.npy').exists():
        tp53_cons = np.load(out_dir / 'TP53_human.npy')
        print(f'\nTP53 conservation proxy:')
        print(f'  Length: {len(tp53_cons)}')
        print(f'  Mean log-prob: {tp53_cons[~np.isnan(tp53_cons)].mean():.3f}')
        print(f'  Range: [{np.nanmin(tp53_cons):.3f}, {np.nanmax(tp53_cons):.3f}]')
        print(f'  NaN count: {np.isnan(tp53_cons).sum()}')
        dbd = tp53_cons[93:292]
        non_dbd = np.concatenate([tp53_cons[:93], tp53_cons[292:]])
        print(f'  DBD mean (more conserved expected): {dbd[~np.isnan(dbd)].mean():.3f}')
        print(f'  Non-DBD mean: {non_dbd[~np.isnan(non_dbd)].mean():.3f}')
if __name__ == '__main__':
    main()
