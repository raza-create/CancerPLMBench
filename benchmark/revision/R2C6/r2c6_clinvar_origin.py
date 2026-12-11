#!/usr/bin/env python3
"""ClinVar origin of benchmark variants."""
import pandas as pd
from pathlib import Path
B = Path(__file__).resolve().parents[2]
ONC = ['ALK', 'BRAF', 'EGFR', 'ERBB2', 'HRAS', 'KIT', 'MET', 'MYCN', 'RET']
co = pd.read_csv(B / 'revision/R1C1/variant_coords_grch38.csv', low_memory=False)
vs = pd.read_csv(B / 'data/clinvar/variant_summary.txt.gz', sep='\t', usecols=['VariationID', 'OriginSimple'], low_memory=False)
co['VariationID'] = pd.to_numeric(co.VariationID, errors='coerce')
co['origin'] = co.VariationID.map(vs.drop_duplicates('VariationID').set_index('VariationID').OriginSimple).fillna('not found')
prim = co[co.is_primary.astype(str).str.lower().isin(['true', '1', '1.0'])]
use = pd.concat([prim, co[~co.variant_id.isin(prim.variant_id)]])

def cat(o):
    o = o.lower()
    if 'germline' in o and 'somatic' in o:
        return 'germline and somatic'
    if 'germline' in o:
        return 'germline only'
    if 'somatic' in o:
        return 'somatic only'
    return 'unknown / not provided'
v = use.groupby('variant_id').agg(gene=('target_gene', 'first'), label=('label', 'first'), origin=('origin', lambda s: ';'.join(sorted(set(map(str, s))))))
v['origin_class'] = v.origin.apply(cat)
v['gene_class'] = v.gene.map(lambda g: 'Oncogene' if g in ONC else 'Tumour suppressor')
v.to_csv(B / 'revision/R2C6/variant_origin.csv')
for by in ['gene_class', 'label']:
    print(pd.crosstab(v[by], v.origin_class, margins=True).to_string(), '\n')
