#!/usr/bin/env python3
"""Compute LLR scores using SaProt with AA+3Di tokens."""
import torch
from transformers import EsmTokenizer, EsmForMaskedLM
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import json
WINDOW = 1022

def combine_aa_3di(aa_seq, ss_seq):
    return ''.join((aa + ss.lower() for aa, ss in zip(aa_seq, ss_seq)))

def compute_llr_saprot(model, tokenizer, device, aa_seq, ss_seq, position, wt_aa, mut_aa):
    L = len(aa_seq)
    if position < 1 or position > L or aa_seq[position - 1] != wt_aa:
        return None
    if L <= WINDOW:
        local_aa = aa_seq
        local_ss = ss_seq
        local_pos = position
    else:
        half = WINDOW // 2
        start = max(0, position - 1 - half)
        end = start + WINDOW
        if end > L:
            end = L
            start = end - WINDOW
        local_aa = aa_seq[start:end]
        local_ss = ss_seq[start:end]
        local_pos = position - 1 - start + 1
        if local_aa[local_pos - 1] != wt_aa:
            return None
    ss_letter = local_ss[local_pos - 1].lower()
    tokens_list = []
    for i, (aa, ss) in enumerate(zip(local_aa, local_ss.lower()), start=1):
        if i == local_pos:
            tokens_list.append('#' + ss)
        else:
            tokens_list.append(aa + ss)
    seq_for_tokenizer = ' '.join(tokens_list)
    inputs = tokenizer(seq_for_tokenizer, return_tensors='pt').to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    token_pos = local_pos
    log_probs = torch.log_softmax(logits[0, token_pos], dim=-1)
    wt_token = wt_aa + ss_letter
    mut_token = mut_aa + ss_letter
    try:
        wt_id = tokenizer.convert_tokens_to_ids(wt_token)
        mut_id = tokenizer.convert_tokens_to_ids(mut_token)
        if wt_id == tokenizer.unk_token_id or mut_id == tokenizer.unk_token_id:
            return None
    except Exception:
        return None
    return (log_probs[mut_id] - log_probs[wt_id]).item()

def main():
    data_dir = Path('../data')
    output_dir = Path('../results')
    variants = pd.read_csv(data_dir / 'clinvar' / 'benchmark_variants.csv')
    with open(data_dir / '3di_tokens' / 'all_3di_tokens.json') as f:
        tokens_data = json.load(f)
    seq_map = {}
    for protein_id, data in tokens_data.items():
        if protein_id.endswith('_human'):
            gene = protein_id.replace('_human', '')
            seq_map[gene] = (data['aa_sequence'], data['3di_sequence'])
    print(f'Loaded sequences for {len(seq_map)} genes')
    print('Loading SaProt...')
    model_name = 'westlake-repl/SaProt_650M_AF2'
    tokenizer = EsmTokenizer.from_pretrained(model_name)
    model = EsmForMaskedLM.from_pretrained(model_name, attn_implementation='eager')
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
        aa_seq, ss_seq = seq_map[gene]
        try:
            llr = compute_llr_saprot(model, tokenizer, device, aa_seq, ss_seq, int(row['position']), row['wt_aa'], row['mut_aa'])
            if llr is None:
                skipped += 1
                continue
            results.append({'target_gene': gene, 'variant_id': row['variant_id'], 'position': row['position'], 'wt_aa': row['wt_aa'], 'mut_aa': row['mut_aa'], 'label': row['label'], 'llr_saprot': llr})
        except Exception:
            skipped += 1
    df = pd.DataFrame(results)
    out = output_dir / 'llr_saprot.csv'
    df.to_csv(out, index=False)
    if len(df) > 0:
        auc = roc_auc_score(df['label'], -df['llr_saprot'])
        print(f'\nComputed: {len(df)}')
        print(f'Skipped:  {skipped}')
        print(f'ROC-AUC: {auc:.4f}')
        print(f'Pathogenic mean: {df[df.label == 1].llr_saprot.mean():.3f}')
        print(f'Benign mean:     {df[df.label == 0].llr_saprot.mean():.3f}')
        print(f'Output: {out}')
if __name__ == '__main__':
    main()
