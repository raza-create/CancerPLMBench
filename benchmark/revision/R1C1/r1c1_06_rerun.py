#!/usr/bin/env python3
"""Re-run the analysis scripts on the rebuilt score table"""
import hashlib, subprocess, time, shutil
import pandas as pd
from pathlib import Path
ROOT = Path.home() / 'p53_family_analysis'
B = ROOT / 'benchmark'
S = B / 'scripts'
RES = B / 'results'
LOG = B / 'revision/R1C1/rerun'
LOG.mkdir(parents=True, exist_ok=True)
MASTER = RES / 'master_scores.csv'
CORR = B / 'revision/R1C1/master_scores_corrected.csv'
STALE = ['baselines_dbnsfp.csv', 'all_methods_merged.csv', 'benchmark_5methods.csv', 'final_benchmark_10methods.csv', 'step10b_new_predictors.csv', 'step10_dbnsfp_cache.json', 'step16_transcript_cache.json', 'myvariant.info']
P = ['step02_gene_aware', 'step03_pooling', 'step06_structure', 'step06b_fix_verdict', 'step06c_disorder', 'step06d_verify_disorder', 'step06e_rescue', 'step06f_final', 'step06g_confirm', 'step07_calibration', 'step07b_fix', 'step07c_reconcile', 'step08_review_stars', 'step09_coverage_bias', 'step11_paired_modern', 'step12_prospective', 'step12b_balanced', 'step13b_diagnose', 'step13c_outliers', 'step13d_final', 'step18_disorder_clean']
Q = ['step18_fig1_fig3', 'step19_missingness', 'step20_threshold', 'step21_fig4', 'step22_fig5_plddt', 'step23_plddt_matched', 'step26_fig5_fix', 'step27_taxonomy', 'step28_native', 'step29_wildcluster', 'step30_resolved_vus', 'step33_reviewstars_verify', 'step34_panelb_geneset']
RUN = [ROOT / f'{p}.py' for p in P] + [S / f'{q}.py' for q in Q] + [ROOT / 'step17_verify_all.py']
SCORE = lambda cols: [c for c in cols if c.startswith(('raw_', 's_', 'am_')) or c in ('cadd_phred', 'polyphen2', 'in_shared_all', 'in_shared_plm_am', 'n_methods_scored')]
md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
ref = pd.read_csv(CORR, low_memory=False)
sc = SCORE(ref.columns)
rows = []
for f in RUN:
    name = f.stem
    if not f.exists():
        rows.append((name, '-', '-', 'MISSING'))
        continue
    txt = f.read_text(errors='ignore')
    stale = [s for s in STALE if s in txt]
    if stale:
        rows.append((name, '-', '-', 'SKIPPED, reads stale: ' + ','.join(stale)))
        print(f'{name:28s} SKIPPED', flush=True)
        continue
    cwd = f.parent if "'../" in txt or '"../' in txt else ROOT if f.parent == ROOT else B
    before = md5(MASTER)
    t0 = time.time()
    with open(LOG / f'{name}.log', 'w') as lf:
        try:
            rc = subprocess.run(['python', str(f)], cwd=cwd, stdout=lf, stderr=subprocess.STDOUT, timeout=3600).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    note = ''
    if md5(MASTER) != before:
        now = pd.read_csv(MASTER, low_memory=False)
        same = len(now) == len(ref) and all((c in now for c in sc)) and now[sc].equals(ref[sc])
        if same:
            note = 'master rewritten, score columns unchanged'
        else:
            shutil.copy(CORR, MASTER)
            note = 'SCORE COLUMNS CHANGED -> corrected master restored'
    rows.append((name, f'{time.time() - t0:.0f}s', rc, note))
    print(f'{name:28s} {rows[-1][1]:>6s} exit={rc} {note}', flush=True)
print('\n=== SUMMARY ===')
print(pd.DataFrame(rows, columns=['script', 'time', 'exit', 'note']).to_string(index=False))
