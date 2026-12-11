#!/usr/bin/env python3
"""Fix ESM-2 attention: correct dim handling. Shape is (1, layers, heads, L+2, L+2)."""
import torch
import esm
import pandas as pd
from pathlib import Path
from Bio import SeqIO
import numpy as np
from tqdm import tqdm
import gc

def extract(model, alphabet, device, sequence, repr_layer):
    bc = alphabet.get_batch_converter()
    max_len = 1022
    if len(sequence) > max_len:
        sequence = sequence[:max_len]
    _, _, tokens = bc([('p', sequence)])
    tokens = tokens.to(device)
    with torch.no_grad():
        out = model(tokens, repr_layers=[repr_layer], need_head_weights=True)
        emb = out['representations'][repr_layer][0, 1:-1, :]
        mean_emb = emb.mean(0).cpu().numpy()
        token_emb = emb.cpu().numpy()
        attn = out['attentions'][0]
        attn = attn[:, :, 1:-1, 1:-1]
        att_per_head = attn.sum(dim=2).cpu().numpy()
        att_per_layer = att_per_head.mean(axis=1)
    del out, attn, emb
    torch.cuda.empty_cache()
    gc.collect()
    return (mean_emb, token_emb, att_per_layer, att_per_head)

def process(loader, repr_layer, expect_layers, subdir):
    data_dir = Path('../data')
    out_dir = Path('../results') / subdir
    meta = pd.read_csv(data_dir / 'sequence_metadata.csv')
    print(f'\n{subdir}: loading model...')
    model, alphabet = loader()
    model.eval().to('cuda')
    device = torch.device('cuda')
    ok = 0
    bad = []
    checked = False
    for _, row in tqdm(meta.iterrows(), total=len(meta), desc=subdir):
        seq_dir = data_dir / 'sequences'
        for sp in ['human', 'mouse', 'zebrafish']:
            col = f'{sp}_file'
            if pd.notna(row.get(col)):
                f = seq_dir / row[col]
                if f.exists():
                    pid = f'{row['gene_symbol']}_{sp}'
                    try:
                        rec = list(SeqIO.parse(f, 'fasta'))[0]
                        seq = str(rec.seq)
                        m, t, al, ah = extract(model, alphabet, device, seq, repr_layer)
                        if not checked:
                            print(f'\n  {pid}: layer={al.shape}, head={ah.shape}')
                            assert al.shape[0] == expect_layers, f'got {al.shape[0]} layers, expect {expect_layers}'
                            checked = True
                        np.savez_compressed(out_dir / f'{pid}.npz', mean_embedding=m, token_embeddings=t, attention_per_layer=al, attention_per_head=ah, sequence_length=min(len(seq), 1022))
                        ok += 1
                    except Exception as e:
                        bad.append((pid, str(e)[:80]))
                        torch.cuda.empty_cache()
                        gc.collect()
    print(f'\n{subdir}: {ok}/89 OK, {len(bad)} failed')
    for p, e in bad[:3]:
        print(f'  {p}: {e}')
    del model
    torch.cuda.empty_cache()

def main():
    process(esm.pretrained.esm2_t33_650M_UR50D, 33, 33, 'esm2_650M_compact')
    process(esm.pretrained.esm2_t30_150M_UR50D, 30, 30, 'esm2_150M_compact')
    print('\nDone.')
if __name__ == '__main__':
    main()
