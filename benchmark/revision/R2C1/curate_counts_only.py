#!/usr/bin/env python3
"""Pathogenic and benign counts for the 40 curated genes"""
import pandas as pd
from pathlib import Path

def main():
    data_dir = Path('../data')
    clinvar_file = data_dir / 'clinvar' / 'all_genes_clinvar_variants.csv'
    df = pd.read_csv(clinvar_file)
    print(f'Loaded {len(df)} ClinVar entries')
    pathogenic_set = {'pathogenic', 'likely_pathogenic'}
    benign_set = {'benign', 'likely_benign'}
    df['label'] = df['classification'].apply(lambda x: 1 if x in pathogenic_set else 0 if x in benign_set else None)
    df_labeled = df[df['label'].notna()].copy()
    df_labeled['label'] = df_labeled['label'].astype(int)
    print(f'\nLabeled variants (P/LP=1, B/LB=0): {len(df_labeled)}')
    gene_stats = df_labeled.groupby('target_gene').agg(total=('variant_id', 'count'), pathogenic=('label', 'sum')).reset_index()
    gene_stats['benign'] = gene_stats['total'] - gene_stats['pathogenic']
    gene_stats['usable'] = (gene_stats['pathogenic'] >= 10) & (gene_stats['benign'] >= 10)
    gene_stats.to_csv(str(Path(__file__).resolve().parents[2]) + '/revision/R2C1/gene_stats_all40.csv')
    raise SystemExit(0)
    usable_genes = gene_stats[gene_stats['usable']].sort_values('total', ascending=False)
    not_usable = gene_stats[~gene_stats['usable']].sort_values('total', ascending=False)
    print(f'\n{'=' * 70}')
    print(f'USABLE BENCHMARK GENES (>=10 P and >=10 B): {len(usable_genes)}')
    print(f'{'=' * 70}')
    print(usable_genes[['target_gene', 'pathogenic', 'benign', 'total']].to_string(index=False))
    print(f'\n{'=' * 70}')
    print(f'INSUFFICIENT DATA: {len(not_usable)}')
    print(f'{'=' * 70}')
    print(not_usable[['target_gene', 'pathogenic', 'benign', 'total']].to_string(index=False))
    usable_set = set(usable_genes['target_gene'])
    df_benchmark = df_labeled[df_labeled['target_gene'].isin(usable_set)].copy()
    df_benchmark = df_benchmark.drop_duplicates(subset=['target_gene', 'variant_id'], keep='first')
    output_file = data_dir / 'clinvar' / 'benchmark_variants.csv'
    df_benchmark[['target_gene', 'variant_id', 'position', 'wt_aa', 'mut_aa', 'label', 'classification', 'ReviewStatus']].to_csv(output_file, index=False)
    summary_file = data_dir / 'clinvar' / 'benchmark_summary.csv'
    usable_genes[['target_gene', 'pathogenic', 'benign', 'total']].to_csv(summary_file, index=False)
    print(f'\n{'=' * 70}')
    print(f'FINAL BENCHMARK DATASET')
    print(f'{'=' * 70}')
    print(f'Genes:    {len(usable_set)}')
    print(f'Variants: {len(df_benchmark)} ({df_benchmark['label'].sum()} P + {len(df_benchmark) - df_benchmark['label'].sum()} B)')
    print(f'\nOutput:')
    print(f'  Variants: {output_file}')
    print(f'  Summary:  {summary_file}')
if __name__ == '__main__':
    main()
