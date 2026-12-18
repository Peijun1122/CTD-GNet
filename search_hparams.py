"""Three-stage selection of the loss weights, the temperature and K on the validation subjects (Sec. 4.1).

    Stage 1: lambda_1..3 in {0.5, 1, 2}^3 with K = 5, tau = 4               (27 configurations)
    Stage 2: tau in {2, 4, 8} with the best lambdas, K = 5                  (3 configurations)
    Stage 3: K in {3, 5, 7, 9} with the best lambdas and tau                (4 configurations)

    python search_hparams.py --dataset seed4 --stage 1                         # all 27 configs, seed 0
    python search_hparams.py --dataset seed4 --stage 1 --part 0 3              # 1st third (run 3 jobs in parallel)
    python search_hparams.py --dataset seed4 --report                          # every config of each stage
    python search_hparams.py --dataset seed4 --stage 2                         # uses the stage-1 winner
    python search_hparams.py --dataset seed4 --stage 3                         # uses the stage-1/2 winners

`python launch.py --phases search` runs the same configurations on all folds of both datasets in parallel.
Every configuration trains the base configuration of the paper: the teacher options FINAL_TEACHER of launch.py
with the TCN context encoder and one-directional distillation (stop-gradient on the teacher side).
Selection uses only validation macro-F1 averaged over folds: the student for stages 1-2 (with the
stop-gradient, lambda and tau do not affect the teacher), the mean of teacher and student for stage 3.
Tags: s1_l<l1>_<l2>_<l3>, s2_t<tau>, s3_K<K>; the validation accuracies of these runs (teacher_acc and
student_acc of val_scores) are the data of Fig. 7. Search runs do not save checkpoints. Any extra option is
forwarded to train_loso.py (e.g. --epochs 60).
"""
import argparse
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_loso import get_parser, run_experiment   # noqa: E402
from utils.common import RESULTS, load_json   # noqa: E402

LAMS = [0.5, 1.0, 2.0]
TAUS = [2.0, 4.0, 8.0]
KS = [3, 5, 7, 9]


def lam_tag(l):
    return 's1_l' + '_'.join(f'{x:g}' for x in l)


def val_scores(dataset, tag):
    d = os.path.join(RESULTS, dataset, 'ctd', tag)
    if not os.path.isdir(d):
        return None
    per = {}
    for f in os.listdir(d):
        if not f.endswith('.json'):                 # skip *.pred.npz and other side files
            continue
        r = load_json(os.path.join(d, f))
        o = r['outputs']
        per.setdefault(r['fold'], []).append((o['teacher']['val']['f1'], o['student']['val']['f1'],
                                              o['teacher']['val']['acc'], o['student']['val']['acc']))
    if not per:
        return None
    m = np.array([np.mean(v, 0) for v in per.values()])        # fold means over seeds
    return dict(teacher=m[:, 0].mean(), student=m[:, 1].mean(), teacher_acc=m[:, 2].mean(),
                student_acc=m[:, 3].mean(), n_folds=len(per))


def stage_configs(stage, best):
    if stage == 1:
        return [(lam_tag(l), dict(lam=list(l), tau=4.0, K=5)) for l in itertools.product(LAMS, repeat=3)]
    if stage == 2:
        return [(f's2_t{t:g}', dict(lam=best['lam'], tau=t, K=5)) for t in TAUS]
    return [(f's3_K{k}', dict(lam=best['lam'], tau=best['tau'], K=k)) for k in KS]


def best_so_far(dataset, upto):
    best = dict(lam=[1.0, 1.0, 1.0], tau=4.0, K=5)
    table = {}
    for stage in range(1, upto + 1):
        rows = []
        for tag, cfg in stage_configs(stage, best):
            s = val_scores(dataset, tag)
            if s:
                crit = s['student'] if stage < 3 else (s['teacher'] + s['student']) / 2
                rows.append((crit, tag, cfg, s))
        table[stage] = rows
        if rows:
            best = max(rows, key=lambda r: r[0])[2]
    return best, table


def report(dataset):
    """Every configuration with results, best criterion first: validation macro-F1 (the selection) and validation
    accuracy (Fig. 7) of teacher and student, in %, mean over folds."""
    best, table = best_so_far(dataset, 3)
    for stage, rows in table.items():
        print(f'\nstage {stage}: {len(rows)} configurations with results')
        for crit, tag, cfg, s in sorted(rows, key=lambda r: -r[0]):
            print(f"  {tag:<22} criterion {100 * crit:6.2f} | val F1 teacher {100 * s['teacher']:6.2f} "
                  f"student {100 * s['student']:6.2f} | val acc teacher {100 * s['teacher_acc']:6.2f} "
                  f"student {100 * s['student_acc']:6.2f} | {s['n_folds']} folds")
    print('\nselected:', best)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', choices=['seed', 'seed4'], required=True)
    ap.add_argument('--stage', type=int, choices=[1, 2, 3])
    ap.add_argument('--part', type=int, nargs=2, default=[0, 1], metavar=('I', 'N'),
                    help='run the I-th of N slices of the configurations')
    ap.add_argument('--report', action='store_true')
    a, rest = ap.parse_known_args()
    if a.report or a.stage is None:
        report(a.dataset)
        sys.exit()
    from launch import FINAL_TEACHER           # teacher options of every CTD-GNet run (as in launch.py --phases search)
    best, _ = best_so_far(a.dataset, a.stage - 1)
    configs = stage_configs(a.stage, best)[a.part[0]::a.part[1]]
    print(f'stage {a.stage}: {len(configs)} configurations, base {best}')
    for tag, cfg in configs:
        argv = ['--dataset', a.dataset, '--tag', tag, '--no_ckpt', '--quiet', '--seeds', '0',
                '--lam', *map(str, cfg['lam']), '--tau', str(cfg['tau']), '--K', str(cfg['K'])] + FINAL_TEACHER + rest
        run_experiment(get_parser().parse_args(argv))
