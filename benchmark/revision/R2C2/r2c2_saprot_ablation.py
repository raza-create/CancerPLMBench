#!/usr/bin/env python3
"""SaProt scored with structure tokens masked"""
import json, numpy as np, pandas as pd, torch
from pathlib import Path
from tqdm import tqdm
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score
from transformers import EsmTokenizer, EsmForMaskedLM
B = Path.home() / 'p53_family_analysis/benchmark'
D = B / 'data'
OUT = B / 'revision/R2C2'
WINDOW = 1022
read_fasta = lambda p: ''.join((l.strip() for l in open(p) if not l.startswith('>')))
S3 = {k.replace('_human', ''): (v['aa_sequence'], v['3di_sequence']) for k, v in json.load(open(D / '3di_tokens' / 'all_3di_tokens.json')).items() if k.endswith('_human')}
meta = pd.read_csv(D / 'sequence_metadata.csv')
print('sequence_metadata columns:', list(meta.columns))
gcol = next((c for c in meta.columns if 'gene' in c.lower()))
fcols = sorted([c for c in meta.columns if any((x in c.lower() for x in ('file', 'fasta', 'path')))], key=lambda c: 'human' not in c.lower())
SEQ, SRC = ({}, {})
for _, r in meta.iterrows():
    g = str(r[gcol])
    cands = []
    fx = D / 'sequences_fixed' / f'{g}_corrected.fasta'
    if fx.exists():
        cands.append(fx)
    for c in fcols:
        v = str(r[c])
        if v in ('', 'nan') or 'mouse' in v.lower() or '3di' in v.lower():
            continue
        p = Path(v)
        cands += [p] if p.is_absolute() else [D / v] + sorted(D.rglob(p.name))
    for p in cands:
        if p.exists() and p.is_file():
            SEQ[g] = read_fasta(p)
            SRC[g] = p.name
            break
m = pd.read_csv(B / 'results' / 'master_scores.csv', low_memory=False, usecols=['target_gene', 'variant_id', 'position', 'wt_aa', 'mut_aa', 'label', 'raw_saprot', 'raw_esm2_650m', 'in_shared_all'])
for g in sorted(set(m.target_gene)):
    sub = m[m.target_gene == g]
    if g in SEQ:
        ok = np.mean([0 < p <= len(SEQ[g]) and SEQ[g][p - 1] == w for p, w in zip(sub.position.astype(int), sub.wt_aa)])
        if ok < 0.95:
            print(f'  {g}: plain sequence {SRC[g]} matches only {ok:.1%} of wild types -> not used')
            SEQ.pop(g)
print(f'3Di sequences: {len(S3)} genes | verified plain sequences: {len(SEQ)} genes | missing: {sorted(set(m.target_gene) - set(SEQ))}')

def llr(model, tok, aa, ss, pos, wt, mt, masked):
    L = len(aa)
    if pos < 1 or pos > L or aa[pos - 1] != wt:
        return None
    s, e = (0, L)
    if L > WINDOW:
        half = WINDOW // 2
        s = max(0, pos - 1 - half)
        e = s + WINDOW
        if e > L:
            e = L
            s = e - WINDOW
    a = aa[s:e]
    st = '#' * len(a) if masked else ss[s:e].lower()
    lp = pos - 1 - s
    toks = ['#' + st[i] if i == lp else a[i] + st[i] for i in range(len(a))]
    ids = tok(' '.join(toks), return_tensors='pt').to('cuda')
    with torch.no_grad():
        lps = torch.log_softmax(model(**ids).logits[0, lp + 1], -1)
    w, x = (tok.convert_tokens_to_ids(wt + st[lp]), tok.convert_tokens_to_ids(mt + st[lp]))
    if tok.unk_token_id in (w, x):
        return None
    return (lps[x] - lps[w]).item()
name = 'westlake-repl/SaProt_650M_AF2'
tok = EsmTokenizer.from_pretrained(name)
model = EsmForMaskedLM.from_pretrained(name, attn_implementation='eager').eval().to('cuda')
rows = []
for r in tqdm(m.itertuples(), total=len(m)):
    g, p, w, x = (r.target_gene, int(r.position), r.wt_aa, r.mut_aa)
    s_struct = s_mask = s_all = None
    if g in S3:
        aa, ss = S3[g]
        s_struct = llr(model, tok, aa, ss, p, w, x, False)
        s_mask = llr(model, tok, aa, ss, p, w, x, True)
    if g in SEQ:
        s_all = s_mask if g in S3 and SEQ[g] == S3[g][0] else llr(model, tok, SEQ[g], None, p, w, x, True)
    rows.append(dict(target_gene=g, variant_id=r.variant_id, llr_struct=s_struct, llr_masked=s_mask, llr_masked_all=s_all))
R = pd.DataFrame(rows)
R.to_csv(OUT / 'llr_saprot_ablation.csv', index=False)
A = m.merge(R, on=['target_gene', 'variant_id'])
A['shared'] = A.in_shared_all.astype(str).str.lower().isin(['true', '1', '1.0'])
print('\n=== 1. REPRODUCTION CHECK (new structure-aware run vs original SaProt scores) ===')
o = A[A.llr_struct.notna() & A.raw_saprot.notna()]
print(f'n={len(o)} | identical (|diff|<1e-3): {np.mean(np.abs(o.llr_struct - o.raw_saprot) < 0.001):.3f} | Spearman {spearmanr(o.llr_struct, o.raw_saprot).statistic:.4f} | new-only {int((A.llr_struct.notna() & A.raw_saprot.isna()).sum())} | original-only {int((A.llr_struct.isna() & A.raw_saprot.notna()).sum())}')

def compare(d, a, b, label):
    d = d[d[a].notna() & d[b].notna()]
    au = lambda c, x: roc_auc_score(x.label, -x[c])
    A1, A2 = (au(a, d), au(b, d))
    genes = d.target_gene.unique()
    parts = {g: x for g, x in d.groupby('target_gene')}
    rng = np.random.default_rng(1213)
    diffs = []
    for _ in range(1000):
        s = pd.concat([parts[g] for g in rng.choice(genes, len(genes))])
        if s.label.nunique() == 2:
            diffs.append(au(a, s) - au(b, s))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    pg = np.array([au(a, x) - au(b, x) for g, x in d.groupby('target_gene') if (x.label == 1).sum() >= 10 and (x.label == 0).sum() >= 10])
    wp = wilcoxon(pg).pvalue if len(pg) >= 5 else float('nan')
    print(f'{label}\n   n={len(d)}, {len(genes)} genes | AUC {A1:.4f} vs {A2:.4f} | delta {A1 - A2:+.4f} (gene-clustered 95% CI {lo:+.4f} to {hi:+.4f}) | per gene: {len(pg)} genes, median {np.median(pg):+.4f}, {int((pg > 0).sum())} higher / {int((pg < 0).sum())} lower, Wilcoxon P = {wp:.3g}')
print('\n=== 2. STRUCTURE EFFECT WITHIN SaProt (with vs without structure, same variants) ===')
compare(A, 'llr_struct', 'llr_masked', 'all variants SaProt scores with structure:')
compare(A[A.shared], 'llr_struct', 'llr_masked', 'ten-method shared subset:')
print('\n=== 3. SaProt WITHOUT structure vs ESM-2 650M ===')
compare(A, 'llr_masked', 'raw_esm2_650m', 'same variants as SaProt-with-structure:')
compare(A[A.shared], 'llr_masked', 'raw_esm2_650m', 'ten-method shared subset:')
compare(A, 'llr_masked_all', 'raw_esm2_650m', 'all genes (structure-free SaProt):')
print("\n=== 4. REFERENCE: SaProt WITH structure vs ESM-2 650M (the paper's comparison) ===")
compare(A[A.shared], 'llr_struct', 'raw_esm2_650m', 'ten-method shared subset:')
print('\n=== 5. COVERAGE OF STRUCTURE-FREE SaProt ===')
c = A.groupby('target_gene')[['llr_struct', 'llr_masked_all']].apply(lambda x: x.notna().mean().mul(100).round(1))
print(c.to_string())
print('total scored without structure:', int(A.llr_masked_all.notna().sum()), 'of', len(A))
