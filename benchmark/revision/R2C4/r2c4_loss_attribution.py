#!/usr/bin/env python3
"""Attribution of excluded variants to missing scores."""
import pandas as pd
from pathlib import Path
B = Path(__file__).resolve().parents[2]
OUT = B / 'revision/R2C4'
TEN = {'AlphaMissense': 's_alphamissense', 'SaProt': 's_saprot', 'REVEL': 's_revel', 'ESM-2 650M': 's_esm2_650m', 'CADD': 's_cadd', 'SIFT': 's_sift', 'PolyPhen-2': 's_polyphen2', 'ESM-2 150M': 's_esm2_150m', 'ESM-1v': 's_esm1v', 'EVE': 's_eve'}
new = pd.read_csv(B / 'results/master_scores.csv', low_memory=False)
if (B / 'results_submitted/master_scores.csv').exists():
    old = pd.read_csv(B / 'results_submitted/master_scores.csv', low_memory=False)
    show = ['REVEL', 'CADD', 'SIFT', 'PolyPhen-2', 'EVE', 'AlphaMissense', 'SaProt']
    rows = []
    for g in ['BRCA2', 'ATM', 'APC', 'NF1']:
        for lab, d in [('submitted', old), ('corrected', new)]:
            x = d[d.target_gene == g]
            rows.append({'gene': g, 'version': lab, 'n': len(x), **{k: round(100 * x[TEN[k]].notna().mean(), 1) for k in show}})
    pd.DataFrame(rows).to_csv(OUT / 'coverage_long_genes.csv', index=False)
miss = new[list(TEN.values())].isna()
miss.columns = list(TEN)
nm = miss.sum(axis=1)
combo = miss.apply(lambda r: '+'.join(r.index[r]), axis=1)
new['reason'] = 'retained'
new.loc[nm == 1, 'reason'] = combo[nm == 1] + ' only'
new.loc[nm > 1, 'reason'] = 'multiple'
t = pd.crosstab(new.target_gene, new.reason, margins=True, margins_name='Total')
t.to_csv(OUT / 'loss_by_cause.csv')
print(f'retained {int((nm == 0).sum())} of {len(new)}')
print(new.loc[nm > 0, 'reason'].value_counts().to_string())
print(combo[nm > 1].value_counts().head(8).to_string())
print(t.to_string())
