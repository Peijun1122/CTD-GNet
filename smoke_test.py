"""Smoke test of the pipeline: CTD-GNet runs, two baselines and the analyses of their checkpoints, one epoch on one
fold (a few minutes on one GPU). summarize.py and review_report.py, which only read result files, are not run.

    python smoke_test.py            # run the checks, then delete everything the test wrote
    python smoke_test.py --keep     # keep the outputs of the test for inspection

scripts/setup.sh runs it after checking the environment and the data; run it again after changing the code and
before a full run with scripts/run.sh. All runs use SEED-IV, LOSO fold 0, seed 0 and one training epoch under the
protocol of the paper (window-level DE features, session-wise calibration, selection on the validation subjects):
  (a) the final configuration (FINAL_TEACHER with the GRU context encoder and bidirectional distillation, i.e.
      ARCH_CANDIDATES['arch_gru_nosg']): teacher and student trained jointly, checkpoint kept;
  (b) the student trained without distillation (--distill none), checkpoint kept;
  (c) one teacher ablation of launch.py's ABLATIONS (abl_no_ctx), without checkpoint;
  (d) one control of the eye-movement routes (rev_eye_readout: eye movements only in the readout) and the
      unseen-film-clip run (--clip_out, Table 5), without checkpoints;
  (e) the baselines concat and bimodal_lstm, checkpoints kept;
  (f) evaluate_robustness.py on the checkpoints of (a) and of bimodal_lstm from (e), one draw per level
      (missing and noisy eye data, Sec. 4.4);
  (g) analyze_graphs.py on the checkpoints of (a) and (b) (Sec. 4.5): the stored graphs must contain the
      graph of the student without distillation; then analyze_graphs.py --regions_only, which writes the eye
      attribution per scalp region (Table 9) from the stored graphs;
  (h) efficiency.py (parameters, FLOPs and latency, Table 4);
  (i) search_hparams.py --report, which also runs without search results;
  (j) launch.py --status --datasets seed4, the task lists of every phase.
Every tag starts with '_smoke': summarize.py skips tags that start with '_' and the other scripts read fixed
tags, so no report of the paper includes these runs. At the end the test deletes the files and folders it
created (Python's __pycache__ folders stay) and prints 'ALL TESTS PASSED'.
"""
import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from launch import ABLATIONS, ARCH_CANDIDATES, FINAL_TEACHER, REVIEW_CTD, nodistill_tag      # noqa: E402
from utils.common import CKPTS, LOGS, RESULTS                                                # noqa: E402

DS = 'seed4'
FINAL = FINAL_TEACHER + ARCH_CANDIDATES['arch_gru_nosg']     # teacher of the paper (selected on validation)
TAG = '_smoke_final'
TAG_NODISTILL = nodistill_tag(TAG)                           # _smoke_final_nodistill
BASE_TAG = '_smoke'                                          # tag of the baseline runs
ABLATION = 'abl_no_ctx'
CONTROL = 'rev_eye_readout'
ROBUST_BASELINE = 'bimodal_lstm'
COMMON = ['--dataset', DS, '--folds', '0', '--seeds', '0', '--overwrite', '--quiet', '--epochs', '1']
# folders the test may create; those that did not exist before are removed again when they end up empty
FOLDERS = [RESULTS, os.path.join(RESULTS, DS), CKPTS, os.path.join(CKPTS, DS), LOGS] + \
          [os.path.join(d, DS, m) for d in (RESULTS, CKPTS) for m in ('ctd', 'concat', ROBUST_BASELINE)]


def run(script, args, common=True):
    argv = [script] + (COMMON if common else []) + args
    print(f"\n$ python {' '.join(argv)}", flush=True)
    subprocess.run([sys.executable] + argv, check=True, cwd=ROOT)


def check_run(method, tag, ckpt, **config):
    """One result file with test predictions, a checkpoint only when `ckpt`, and the expected options."""
    def found(root, ext):
        return glob.glob(os.path.join(root, DS, method, tag, '*' + ext))

    res = found(RESULTS, '.json')
    assert len(res) == 1, f'{method}/{tag}: expected one result file, found {res}'
    assert found(RESULTS, '.pred.npz'), f'{method}/{tag}: no test predictions (.pred.npz)'
    n_ckpt = len(found(CKPTS, '.pt'))
    assert n_ckpt == int(ckpt), f'{method}/{tag}: {n_ckpt} checkpoint(s), expected {int(ckpt)}'
    with open(res[0]) as fh:
        r = json.load(fh)
    cfg = r['config']
    for k, v in config.items():
        assert cfg[k] == v, f'{method}/{tag}: {k} = {cfg[k]!r}, expected {v!r}'
    print(f'  ok {method}/{tag}: ' + ', '.join(f"{k} test acc {o['test']['acc']:.3f}"
                                               for k, o in r['outputs'].items()), flush=True)


def tests():
    # (a) final teacher + student, (b) student without distillation; both keep their checkpoints
    run('train_loso.py', ['--tag', TAG] + FINAL)
    check_run('ctd', TAG, True, variant='gru', no_stopgrad=True, node_path='gated', eye_pool=True, distill='ctd')
    run('train_loso.py', ['--tag', TAG_NODISTILL, '--distill', 'none'] + FINAL)
    check_run('ctd', TAG_NODISTILL, True, variant='gru', distill='none')

    # (c) teacher ablation (options replace FINAL_TEACHER, as in launch.py --phases ablation)
    run('train_loso.py', ['--tag', f'_smoke_{ABLATION}', '--no_ckpt'] + ABLATIONS[ABLATION])
    check_run('ctd', f'_smoke_{ABLATION}', False, variant='no_ctx', node_path='gated')

    # (d) control of the eye-movement routes and unseen film clips (as in launch.py --phases review)
    run('train_loso.py', ['--tag', f'_smoke_{CONTROL}', '--no_ckpt'] + FINAL + REVIEW_CTD[CONTROL])
    check_run('ctd', f'_smoke_{CONTROL}', False, node_path='none', no_eye_prompt=True, ctx_no_eye=True)
    run('train_loso.py', ['--tag', '_smoke_clipout', '--no_ckpt', '--clip_out'] + FINAL)
    check_run('ctd', '_smoke_clipout', False, clip_out=True)

    # (e) baselines (always with checkpoints)
    for m in ('concat', ROBUST_BASELINE):
        run('train_baselines.py', ['--method', m, '--tag', BASE_TAG])
        check_run(m, BASE_TAG, True)

    # (f) missing and noisy eye data at test time
    run('evaluate_robustness.py', ['--dataset', DS, '--ctd_tag', TAG, '--baselines', ROBUST_BASELINE,
                                   '--baseline_tags', BASE_TAG, '--draws', '1'], common=False)
    with open(os.path.join(RESULTS, DS, f'robustness_{TAG}.csv')) as fh:
        methods = {r['method'] for r in csv.DictReader(fh)}
    assert {'teacher', 'student', 'dual', ROBUST_BASELINE} <= methods, methods
    print(f'  ok robustness: {sorted(methods)}', flush=True)

    # (g) learned graphs (as in launch.py --phases graphs), then the eye attribution per scalp region
    run('analyze_graphs.py', ['--dataset', DS, '--tag', TAG, '--nodistill_tag', TAG_NODISTILL], common=False)
    with np.load(os.path.join(RESULTS, DS, f'graphs_{TAG}.npz')) as g:
        assert {'A_T', 'A_S', 'A_S0', 'dA', 'I'} <= set(g.keys()), list(g.keys())
        assert np.abs(g['A_S0']).sum() > 0, 'graphs: the student without distillation was not found'
        print('  ok graphs:', ', '.join(f'{k} {g[k].shape}' for k in ('A_T', 'A_S', 'A_S0', 'dA', 'I')), flush=True)
    regions_csv = os.path.join(RESULTS, DS, f'graphs_{TAG}_regions.csv')
    if os.path.exists(regions_csv):              # written by the full analysis; --regions_only must rewrite it
        os.remove(regions_csv)
    run('analyze_graphs.py', ['--dataset', DS, '--tag', TAG, '--regions_only'], common=False)
    with open(regions_csv) as fh:
        rows = list(csv.DictReader(fh))
    regions = [k for k in rows[0] if k not in ('class_index', 'class_name')] if rows else []
    assert len(rows) == 4 and regions, rows                      # one row per SEED-IV class
    for r in rows:                                               # the changes of one class sum to zero
        assert abs(sum(float(r[k]) for k in regions)) < 0.01, r
    print(f"  ok regions: {len(rows)} classes x {len(regions)} regions ({', '.join(regions)})", flush=True)

    # (h) parameters, FLOPs and latency
    run('efficiency.py', ['--dataset', DS, '--n', '20', '--K', '5', '--out', 'efficiency_smoke.csv',
                          '--ctd_args=' + ' '.join(FINAL)], common=False)
    assert os.path.exists(os.path.join(RESULTS, DS, 'efficiency_smoke.csv'))

    # (i) report of the hyperparameter search, (j) task lists of the scheduler
    run('search_hparams.py', ['--dataset', DS, '--report'], common=False)
    run('launch.py', ['--status', '--datasets', DS], common=False)


def cleanup(existed):
    paths = (glob.glob(os.path.join(RESULTS, DS, '*', '_smoke*')) + glob.glob(os.path.join(CKPTS, DS, '*', '_smoke*'))
             + glob.glob(os.path.join(RESULTS, DS, 'robustness__smoke*.csv'))
             + glob.glob(os.path.join(RESULTS, DS, 'graphs__smoke*'))
             + glob.glob(os.path.join(RESULTS, DS, 'efficiency_smoke.csv')))
    for p in paths:
        if os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)
        elif os.path.exists(p):
            os.remove(p)
    for d in sorted(set(FOLDERS) - existed, key=len, reverse=True):     # deepest first
        if os.path.isdir(d) and not os.listdir(d):
            os.rmdir(d)
    print(f'\nremoved {len(paths)} test output(s)', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--keep', action='store_true', help="keep the outputs of the test (tags '_smoke*')")
    a = ap.parse_args()
    existed = {d for d in FOLDERS if os.path.isdir(d)}
    t0 = time.time()
    try:
        tests()
    except BaseException:
        print('\nSMOKE TEST FAILED' + ('' if a.keep else ' (rerun with --keep to inspect the outputs)'), flush=True)
        raise
    finally:
        if a.keep:
            print(f'\noutputs kept: {RESULTS}/{DS}/*/_smoke*, {CKPTS}/{DS}/*/_smoke*, {RESULTS}/{DS}/*_smoke*',
                  flush=True)
        else:
            cleanup(existed)
    print(f'\nALL TESTS PASSED ({(time.time() - t0) / 60:.1f} min)')
