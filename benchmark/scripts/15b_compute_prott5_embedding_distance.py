#!/usr/bin/env python3
"""15b compute prott5 embedding distance"""
import torch
from transformers import T5EncoderModel, T5Tokenizer
import pandas as pd
from pathlib import Path
from Bio import SeqIO
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import re
WINDOW = 1022

def load_model():
    print('Loading ProtT5-XL encoder (FP16)...')
    model_name = 'Rostlab/prot_t5_xl_half_uniref50-enc'
    tokenizer = T5Tokenizer.from_pretrained(model_name, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(model_name, torch_dtype=torch.float16)
    model.eval()
    device = torch.device('cuda')
    return (model.to(device), tokenizer, device)

def get_position_embedding(model, tokenizer, device, sequence, position):
    seq_clean = re.sub('[UZOB]', 'X', sequence)
    text = ' '.join(list(seq_clean))
    inputs = tokenizer(text, return_tensors='pt').to(device)
    with torch.no_grad():
        out = model(**inputs)
    emb = out.last_hidden_state[0, position - 1, :].float()
    return emb

def compute_distance(model, tokenizer, device, sequence, position, wt_aa, mut_aa):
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
    wt_seq = window_seq
    mut_seq = window_seq[:local_pos - 1] + mut_aa + window_seq[local_pos:]
    wt_emb = get_position_embedding(model, tokenizer, device, wt_seq, local_pos)
    mut_emb = get_position_embedding(model, tokenizer, device, mut_seq, local_pos)
    cos_sim = torch.nn.functional.cosine_similarity(wt_emb.unsqueeze(0), mut_emb.unsqueeze(0)).item()
    cos_dist = 1.0 - cos_sim
    eucl = (wt_emb - mut_emb).norm().item()
    return (cos_dist, eucl)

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
    model, tokenizer, device = load_model()
    print(f'Computing embedding distances for {len(variants)} variants...')
    print('(Note: 2 forward passes per variant - slower than LLR)')
    results = []
    skipped = 0
    for _, row in tqdm(variants.iterrows(), total=len(variants)):
        gene = row['target_gene']
        if gene not in seq_map:
            skipped += 1
            continue
        try:
            out = compute_distance(model, tokenizer, device, seq_map[gene], int(row['position']), row['wt_aa'], row['mut_aa'])
            if out is None:
                skipped += 1
                continue
            cos_dist, eucl = out
            results.append({'target_gene': gene, 'variant_id': row['variant_id'], 'position': row['position'], 'wt_aa': row['wt_aa'], 'mut_aa': row['mut_aa'], 'label': row['label'], 'prott5_cosine_dist': cos_dist, 'prott5_euclidean_dist': eucl})
        except Exception:
            skipped += 1
    df = pd.DataFrame(results)
    out = output_dir / 'llr_prott5.csv'
    df.to_csv(out, index=False)
    print(f'\nComputed: {len(df)}')
    print(f'Skipped:  {skipped}')
    if len(df) > 0:
        auc_cos = roc_auc_score(df['label'], df['prott5_cosine_dist'])
        auc_eucl = roc_auc_score(df['label'], df['prott5_euclidean_dist'])
        print(f'ROC-AUC (cosine dist):    {auc_cos:.4f}')
        print(f'ROC-AUC (euclidean dist): {auc_eucl:.4f}')
        print(f'\nPathogenic cosine mean: {df[df.label == 1]['prott5_cosine_dist'].mean():.4f}')
        print(f'Benign     cosine mean: {df[df.label == 0]['prott5_cosine_dist'].mean():.4f}')
if __name__ == '__main__':
    main()
