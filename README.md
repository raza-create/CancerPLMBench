# Cancer PLMBench

Code and data for:

**Benchmark design shapes the evaluation of protein language models for missense variant effect prediction in cancer genes**
Syed Raza Abbas, Zeeshan Abbas, Maha Yousaf, Jae June Dong, Seung Won Lee. *Briefings in Bioinformatics* (under revision).

## Contents

- `step*.py`: benchmark construction, sequence-integrity checks, WT1 isoform correction, gene-aware statistics,
  calibration, temporally held-out validation and structural analyses.
- `benchmark/scripts/`: score retrieval, scoring, figures and later analysis steps (retention modelling, predictor
  taxonomy, native-coverage ranking, wild-cluster inference, resolved VUS, ESM-1v ensemble).
- `benchmark/revision/`: analyses added in revision.
  - `R1C1/`: GRCh38 coordinate mapping, coordinate-keyed scores from dbNSFP 4.8a, MyVariant.info cross-check,
    rebuilt score table, full re-run, and the verification output over every reported value (`final_numbers.txt`).
  - `R1C2/`: like-for-like ranking on the 34-method intersection. `R1C3/`: gene-identity baseline.
  - `R1m2/`: predictor taxonomy with CADD as population-supervised. `R2C1/`: gene-selection counts.
  - `R2C2/`: SaProt with structure tokens masked. `R2C3/`: one-factor-at-a-time decomposition of design effects.
  - `R2C4/`: attribution of excluded variants to missing scores. `R2C5/`: gene-level sensitivity analyses.
  - `R2C6/`: tumour suppressors versus oncogenes, ClinVar origin, resolved-VUS inference.
- `benchmark/results/`: result tables. `master_scores.csv` is the final score table (4,316 variants, 24 genes);
  GRCh38 coordinates are in `benchmark/revision/R1C1/variant_coords_grch38.csv`.
- `benchmark/data/sequences/`, `benchmark/data/sequences_fixed/`: sequences used for scoring.

Coordinate-keyed retrieval (`benchmark/revision/R1C1/`) supersedes the gene-query retrieval used before revision.

## Data sources

ClinVar (current release and the December 2020 and December 2022 archives, NCBI FTP); dbNSFP 4.8a release files,
keyed on GRCh38 chromosome, position, reference and alternate allele; AlphaMissense hg38 release (canonical
transcripts); MyVariant.info for an independent cross-check. These source files are not redistributed because of
their size and licences. Third-party predictor scores in `master_scores.csv` are provided for non-commercial
research reproducibility and remain subject to the licences of their original sources.

## Requirements

Python 3.10 or later with pandas, NumPy, SciPy, scikit-learn, statsmodels, matplotlib and openpyxl.
Language-model scoring additionally requires PyTorch and the published model weights.

## License

Code: MIT (see `LICENSE`).

## Pre-revision outputs

`benchmark/results/pre_revision/` holds result tables produced before the coordinate-keyed score retrieval that were not regenerated. They are kept for reference and are superseded by the files in `benchmark/results/` and `benchmark/revision/`.

## Running

Scripts in `benchmark/revision/` use paths relative to the repository. Earlier scripts use the paths of the original analysis machine; to run them, place or link the repository at `~/p53_family_analysis` (for example `ln -s /path/to/CancerPLMBench ~/p53_family_analysis`).
