#!/usr/bin/env python3
"""01 download cancer genes"""
import requests
import pandas as pd
from pathlib import Path
import time

def download_cosmic_census():
    print('Downloading COSMIC Cancer Gene Census...')
    url = 'https://cancer.sanger.ac.uk/cosmic/census'
    print('Note: Full COSMIC download requires registration at:')
    print('https://cancer.sanger.ac.uk/cosmic/download')
    print("For now, we'll create a curated list from literature...")
    return None

def create_curated_cancer_gene_list():
    tumor_suppressors = [('TP53', 'P04637', 'Tumor suppressor', 'p53 family'), ('TP63', 'Q9H3D4', 'Tumor suppressor', 'p53 family'), ('TP73', 'O15350', 'Tumor suppressor', 'p53 family'), ('RB1', 'P06400', 'Tumor suppressor', 'RB family'), ('RBL1', 'P28749', 'Tumor suppressor', 'RB family'), ('RBL2', 'Q08999', 'Tumor suppressor', 'RB family'), ('BRCA1', 'P38398', 'Tumor suppressor', 'BRCA family'), ('BRCA2', 'P51587', 'Tumor suppressor', 'BRCA family'), ('PTEN', 'P60484', 'Tumor suppressor', 'Phosphatase'), ('APC', 'P25054', 'Tumor suppressor', 'Wnt pathway'), ('VHL', 'P40337', 'Tumor suppressor', 'E3 ligase'), ('NF1', 'P21359', 'Tumor suppressor', 'RAS regulator'), ('NF2', 'P35240', 'Tumor suppressor', 'Cytoskeleton'), ('ATM', 'Q13315', 'Tumor suppressor', 'DNA damage'), ('CDKN2A', 'P42771', 'Tumor suppressor', 'Cell cycle'), ('STK11', 'Q15831', 'Tumor suppressor', 'Kinase'), ('TSC1', 'Q92574', 'Tumor suppressor', 'mTOR pathway'), ('TSC2', 'P49815', 'Tumor suppressor', 'mTOR pathway'), ('WT1', 'P19544', 'Tumor suppressor', 'Transcription'), ('SMAD4', 'Q13485', 'Tumor suppressor', 'TGF-beta')]
    oncogenes = [('HRAS', 'P01112', 'Oncogene', 'RAS family'), ('KRAS', 'P01116', 'Oncogene', 'RAS family'), ('NRAS', 'P01111', 'Oncogene', 'RAS family'), ('MYC', 'P01106', 'Oncogene', 'MYC family'), ('MYCN', 'P04198', 'Oncogene', 'MYC family'), ('MYCL', 'P12524', 'Oncogene', 'MYC family'), ('EGFR', 'P00533', 'Oncogene', 'RTK'), ('ERBB2', 'P04626', 'Oncogene', 'RTK'), ('MET', 'P08581', 'Oncogene', 'RTK'), ('ALK', 'Q9UM73', 'Oncogene', 'RTK'), ('RET', 'P07949', 'Oncogene', 'RTK'), ('KIT', 'P10721', 'Oncogene', 'RTK'), ('PDGFRA', 'P16234', 'Oncogene', 'RTK'), ('BCL2', 'P10415', 'Oncogene', 'Apoptosis'), ('MDM2', 'Q00987', 'Oncogene', 'E3 ligase'), ('BRAF', 'P15056', 'Oncogene', 'MAPK pathway'), ('PIK3CA', 'P42336', 'Oncogene', 'PI3K pathway'), ('AKT1', 'P31749', 'Oncogene', 'PI3K pathway'), ('CCND1', 'P24385', 'Oncogene', 'Cell cycle'), ('FOS', 'P01100', 'Oncogene', 'Transcription')]
    all_genes = tumor_suppressors + oncogenes
    df = pd.DataFrame(all_genes, columns=['gene_symbol', 'uniprot_id', 'gene_type', 'family'])
    return df

def main():
    output_dir = Path('../data')
    output_dir.mkdir(parents=True, exist_ok=True)
    print('=' * 70)
    print('Cancer Gene Database Builder')
    print('=' * 70)
    print('\nBuilding curated cancer gene list...')
    df = create_curated_cancer_gene_list()
    output_file = output_dir / 'cancer_genes_curated.csv'
    df.to_csv(output_file, index=False)
    print(f'\n✓ Saved {len(df)} cancer genes to {output_file}')
    print(f'\nBreakdown:')
    print(f'  Tumor suppressors: {len(df[df['gene_type'] == 'Tumor suppressor'])}')
    print(f'  Oncogenes: {len(df[df['gene_type'] == 'Oncogene'])}')
    print('\nGene families:')
    print(df.groupby('family').size())
    print('\nFirst 10 entries:')
    print(df.head(10).to_string(index=False))
    print('\n' + '=' * 70)
    print('Next steps:')
    print("1. We'll fetch sequences for all these genes")
    print('2. Extract orthologs for mouse and zebrafish')
    print('3. Compute ESM-2 embeddings and attention for all')
    print('=' * 70)
if __name__ == '__main__':
    main()
