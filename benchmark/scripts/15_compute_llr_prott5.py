#!/usr/bin/env python3
"""15 compute llr prott5"""
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
import pandas as pd
from pathlib import Path
from Bio import SeqIO
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import re
WINDOW = 1022

def load_model():
    print('Loading ProtT5-XL...')
    model_name = 'Rostlab/prot_t5_xl_uniref50'
    tokenizer = T5Tokenizer.from_pretrained(model_name, do_lower_case=False)
    model = T5ForConditionalGeneration.from_pretrained(model_name, torch_dtype=torch.float16)
    model.eval()
    device = torch.device('cuda')
    model = model.to(device)
    return (model, tokenizer, device)

def get_aa_token_id(tokenizer, aa):
    tid = tokenizer.convert_tokens_to_ids('▁' + aa)
    if tid == tokenizer.unk_token_id:
        return None
    return tid

def compute_llr_t5(model, tokenizer, device, sequence, position, wt_aa, mut_aa, extra0_id, pad_id):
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
    seq_clean = re.sub('[UZOB]', 'X', window_seq)
    tokens_list = list(seq_clean)
    tokens_list[local_pos - 1] = '<extra_id_0>'
    input_text = ' '.join(tokens_list)
    inputs = tokenizer(input_text, return_tensors='pt').to(device)
    decoder_input_ids = torch.tensor([[pad_id, extra0_id]], device=device)
    with torch.no_grad():
        outputs = model(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'], decoder_input_ids=decoder_input_ids)
        logits = outputs.logits[0, 1].float()
    log_probs = torch.log_softmax(logits, dim=-1)
    wt_id = get_aa_token_id(tokenizer, wt_aa)
    mut_id = get_aa_token_id(tokenizer, mut_aa)
    if wt_id is None or mut_id is None:
        return None
    return (log_probs[mut_id] - log_probs[wt_id]).item()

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
    extra0_id = tokenizer.convert_tokens_to_ids('<extra_id_0>')
    pad_id = tokenizer.pad_token_id
    print(f'Token ID check: ▁M={get_aa_token_id(tokenizer, 'M')}, ▁R={get_aa_token_id(tokenizer, 'R')}')
    print(f'Computing LLR for {len(variants)} variants...')
    results = []
    skipped = 0
    for _, row in tqdm(variants.iterrows(), total=len(variants)):
        gene = row['target_gene']
        if gene not in seq_map:
            skipped += 1
            continue
        try:
            llr = compute_llr_t5(model, tokenizer, device, seq_map[gene], int(row['position']), row['wt_aa'], row['mut_aa'], extra0_id, pad_id)
            if llr is None:
                skipped += 1
                continue
            results.append({'target_gene': gene, 'variant_id': row['variant_id'], 'position': row['position'], 'wt_aa': row['wt_aa'], 'mut_aa': row['mut_aa'], 'label': row['label'], 'llr_prott5': llr})
        except Exception:
            skipped += 1
    df = pd.DataFrame(results)
    out = output_dir / 'llr_prott5.csv'
    df.to_csv(out, index=False)
    print(f'\nComputed: {len(df)}')
    print(f'Skipped:  {skipped}')
    if len(df) > 0:
        auc = roc_auc_score(df['label'], -df['llr_prott5'])
        print(f'ROC-AUC: {auc:.4f}')
        print(f'Pathogenic mean: {df[df.label == 1].llr_prott5.mean():.3f}')
        print(f'Benign mean:     {df[df.label == 0].llr_prott5.mean():.3f}')
if __name__ == '__main__':
    main()
