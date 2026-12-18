"""Aggregate the result JSONs into one CSV and the LaTeX rows of the result tables.

    python summarize.py --dataset seed4                 # CTD-GNet tag final (final configuration)
    python summarize.py --dataset seed

Fold score = mean over seeds; tables report mean +- std over folds of accuracy and macro-F1 (in %).
When one method has several tags (hyperparameter configurations), the tag with the best mean validation
macro-F1 is used; the test subject is never used for this choice. The significance markers of Table 1
(two-sided Wilcoxon, Holm correction) come from review_report.py.
summary_all.csv has one row per method, tag and output (teacher / student for CTD-GNet, model for a baseline)
with accuracy and macro-F1 (Tables 1, 3 and 6), the F1 score of each class (columns f1_class*, Table 2) and
acc_worst, the lowest per-fold accuracy (Worst column of Table 1, which only summary_all.csv contains). The LaTeX
rows give accuracy and macro-F1 of Table 1 (main results), of Table 3 in its row order (prediction without eye
movements: students of the base configuration, tags nodistill, kd_* and main; baselines and the teacher with all
eye data removed, from the rows r = 100% of robustness_<main_tag>.csv of evaluate_robustness.py; students of
main_tag and of its tag without distillation) and of the ablation runs (abl_*, stud_*). Clip-out runs (tag
clipout, stimulus control) are excluded and reported by review_report.py.
Writes results/<dataset>/summary_all.csv and results/<dataset>/tables_<main_tag>.tex.
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from launch import nodistill_tag  # noqa: E402
from utils.common import RESULTS, load_json  # noqa: E402

MAIN_ROWS = [('EEG only', 'SVM', 'svm'), ('EEG only', 'EEGNet', 'eegnet'), ('EEG only', 'DGCNN', 'dgcnn'),
             ('EEG only', 'RGNN', 'rgnn'), ('Eye only', 'MLP', 'eye_mlp'), ('Eye only', 'Random forest', 'rf'),
             ('Fusion', 'Feature concatenation', 'concat'), ('Fusion', 'BDAE', 'bdae'), ('Fusion', 'DCCA', 'dcca'),
             ('Fusion', 'DCCA-AM', 'dcca_am'), ('Fusion', 'TFN', 'tfn'), ('Fusion', 'LMF', 'lmf'),
             ('Fusion', 'MISA', 'misa'), ('Fusion', 'Cross-attention', 'xattn'),
             ('Fusion', 'Bimodal-LSTM', 'bimodal_lstm'), ('Missing', 'Cross-attention + ModDrop', 'xattn_moddrop'),
             ('Missing', 'MMIN', 'mmin')]
# Table 3. Upper block: students of the base configuration (tag main) without distillation (tag nodistill), with
# the distillation baselines (tags kd_<method>_l<lambda>, lambda with the best validation macro-F1) and with the
# topology distillation of CTD-GNet. Middle block: multimodal baselines with all eye data removed at test time.
KD_ROWS = [('Vanilla KD', 'kd_kd'), ('FitNets', 'kd_fitnets'), ('RKD', 'kd_rkd'), ('SP', 'kd_sp'), ('LSP', 'kd_lsp')]
EYE_REMOVED_ROWS = [('Cross-attention + ModDrop', 'xattn_moddrop'), ('MMIN', 'mmin'), ('Bimodal-LSTM', 'bimodal_lstm')]


def collect(dataset):
    """{(method, tag, output): {fold: dict(acc, f1, val_f1, f1_pc, n_seeds)}}"""
    raw = defaultdict(lambda: defaultdict(list))
    base = os.path.join(RESULTS, dataset)
    for method in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        mdir = os.path.join(base, method)
        if not os.path.isdir(mdir):
            continue
        for tag in sorted(os.listdir(mdir)):
            tdir = os.path.join(mdir, tag)
            # clipout: stimulus control on other test windows (review_report.py), not a configuration to select from
            if tag.startswith('_') or tag == 'clipout' or not os.path.isdir(tdir):
                continue
            for f in os.listdir(tdir):
                if f.endswith('.json'):
                    r = load_json(os.path.join(tdir, f))
                    for out, o in r['outputs'].items():
                        raw[(method, tag, out)][r['fold']].append(o)
    res = {}
    for key, folds in raw.items():
        res[key] = {}
        for fold, runs in folds.items():
            res[key][fold] = dict(acc=np.mean([r['test']['acc'] for r in runs]),
                                  f1=np.mean([r['test']['f1'] for r in runs]),
                                  val_f1=np.mean([r['val']['f1'] for r in runs]) if runs[0].get('val') else np.nan,
                                  f1_pc=np.mean([r['test']['f1_per_class'] for r in runs], 0),
                                  n_seeds=len(runs))
    return res


def stat(folds, key):
    v = np.array([folds[f][key] for f in sorted(folds)]) * 100
    return v.mean(), v.std()


def select(res, method, output='model', prefix=None, n_folds=None):
    """Tag of `method` with the best mean validation F1 among tags with all folds (optionally with a prefix)."""
    cands = []
    for (m, tag, out), folds in res.items():
        if m != method or out != output or (prefix is not None and not (tag == prefix or tag.startswith(prefix + '_'))):
            continue
        if n_folds and len(folds) < n_folds:
            continue
        cands.append((np.nanmean([f['val_f1'] for f in folds.values()]), tag))
    return max(cands)[1] if cands else None


def fmt(m, s):
    return f'{m:.2f}{{\\scriptsize$\\,\\pm\\,${s:.2f}}}'


def robust_full_missing(dataset, method, ctd_tag):
    """Accuracy / F1 per fold with all eye data removed (r = 100%) from the robustness CSV."""
    path = os.path.join(RESULTS, dataset, f'robustness_{ctd_tag}.csv')
    if not os.path.exists(path):
        return None
    per = defaultdict(lambda: defaultdict(list))
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r['method'] == method and r['condition'] == 'missing' and float(r['level']) == 1.0:
                per[int(r['fold'])]['acc'].append(float(r['acc']))
                per[int(r['fold'])]['f1'].append(float(r['f1']))
    return {f: dict(acc=np.mean(v['acc']), f1=np.mean(v['f1'])) for f, v in per.items()} or None


def main(a):
    res = collect(a.dataset)
    if not res:
        print('no results yet')
        return
    n_folds = max(len(v) for v in res.values())
    # ---------------------------------------------------------------- everything
    out_csv = os.path.join(RESULTS, a.dataset, 'summary_all.csv')
    n_cls = len(next(iter(next(iter(res.values())).values()))['f1_pc'])
    with open(out_csv, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['method', 'tag', 'output', 'n_folds', 'n_seeds', 'acc_mean', 'acc_std', 'f1_mean', 'f1_std',
                    'val_f1_mean'] + [f'f1_class{i}' for i in range(n_cls)] + ['acc_worst'])
        print(f"\n{'method/tag/output':<45} folds seeds   acc            f1             val-f1  worst")
        for key in sorted(res):
            folds = res[key]
            (am, as_), (fm, fs) = stat(folds, 'acc'), stat(folds, 'f1')
            vf = 100 * np.nanmean([f['val_f1'] for f in folds.values()])
            pc = 100 * np.mean([f['f1_pc'] for f in folds.values()], 0)
            ns = min(f['n_seeds'] for f in folds.values())
            worst = 100 * min(f['acc'] for f in folds.values())       # fold with the lowest seed-mean accuracy
            print(f"{'/'.join(key):<45} {len(folds):>5} {ns:>5}  {am:6.2f}+{as_:5.2f}  {fm:6.2f}+{fs:5.2f}  "
                  f"{vf:6.2f}  {worst:6.2f}")
            w.writerow(list(key) + [len(folds), ns, am, as_, fm, fs, vf] + list(pc) + [worst])
    print('saved', out_csv)

    tex = []
    # ---------------------------------------------------------------- Table 1 (main results), Table 2 (per-class F1)
    t_key, s_key = ('ctd', a.main_tag, 'teacher'), ('ctd', a.main_tag, 'student')
    teacher, student = res.get(t_key), res.get(s_key)
    print(f'\nMain table ({a.dataset})')
    tex.append(f'% Table main, {a.dataset}: accuracy & macro-F1')
    for cat, name, method in MAIN_ROWS:
        tag = select(res, method, n_folds=n_folds)
        if tag is None:
            print(f'{name:<24} (not run)')
            continue
        folds = res[(method, tag, 'model')]
        (am, as_), (fm, fs) = stat(folds, 'acc'), stat(folds, 'f1')
        print(f'{name:<24} [{tag}] acc {am:6.2f}+{as_:5.2f} f1 {fm:6.2f}+{fs:5.2f}')
        tex.append(f'{name} & {fmt(am, as_)} & {fmt(fm, fs)} \\\\')
    for name, folds in [('CTD-GNet teacher', teacher), ('CTD-GNet student', student)]:
        if folds:
            (am, as_), (fm, fs) = stat(folds, 'acc'), stat(folds, 'f1')
            print(f'{name:<24} [{a.main_tag}] acc {am:6.2f}+{as_:5.2f} f1 {fm:6.2f}+{fs:5.2f}')
            tex.append(f'{name} & {fmt(am, as_)} & {fmt(fm, fs)} \\\\')

    # ---------------------------------------------------------------- Table 3 (prediction without eye movements)
    print(f'\nEEG-only inference ({a.dataset})')
    tex.append(f'% Table EEG-only inference, {a.dataset}')

    def row(name, folds, label, missing='not run'):
        if not folds:
            print(f'{name:<40} ({missing})')
            return
        (am, as_), (fm, fs) = stat(folds, 'acc'), stat(folds, 'f1')
        print(f'{name:<40} [{label}] acc {am:6.2f}+{as_:5.2f} f1 {fm:6.2f}+{fs:5.2f}')
        tex.append(f'{name} & {am:.2f} & {fm:.2f} \\\\')

    row('Student without distillation', res.get(('ctd', 'nodistill', 'student')), 'nodistill')
    for name, prefix in KD_ROWS:
        tag = select(res, 'ctd', 'student', prefix=prefix, n_folds=n_folds)
        row(name, res.get(('ctd', tag, 'student')), tag)
    row('Topology distillation (ours)', res.get(('ctd', 'main', 'student')), 'main')
    for name, method in EYE_REMOVED_ROWS:
        row(name, robust_full_missing(a.dataset, method, a.main_tag), 'eye removed',
            'run evaluate_robustness.py first')
    # lower block: the evaluated configuration main_tag (final -> final_nodistill, same architecture)
    nod = nodistill_tag(a.main_tag)
    row('CTD-GNet student without distillation', res.get(('ctd', nod, 'student')), nod)
    row('CTD-GNet student', student, a.main_tag)
    row('CTD-GNet teacher, eye movements removed', robust_full_missing(a.dataset, 'teacher', a.main_tag),
        'eye removed', 'run evaluate_robustness.py first')

    # ---------------------------------------------------------------- ablations (abl_*, stud_*)
    print(f'\nAblations ({a.dataset}): teacher variants (abl_*) and distillation variants (stud_*)')
    tex.append(f'% Ablations, {a.dataset}')
    for (m, tag, out), folds in sorted(res.items()):
        if m == 'ctd' and ((tag.startswith('abl_') and out == 'teacher') or
                           (tag.startswith('stud_') and out in ('student', 'teacher'))):
            (am, _), (fm, _) = stat(folds, 'acc'), stat(folds, 'f1')
            print(f'{tag + "/" + out:<34} acc {am:6.2f} f1 {fm:6.2f} ({len(folds)} folds)')
            tex.append(f'{tag}/{out} & {am:.2f} & {fm:.2f} \\\\')
    path = os.path.join(RESULTS, a.dataset, f'tables_{a.main_tag}.tex')
    with open(path, 'w') as fh:
        fh.write('\n'.join(tex) + '\n')
    print('saved', path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', choices=['seed', 'seed4'], required=True)
    ap.add_argument('--main_tag', default='final', help='CTD-GNet tag of the evaluated configuration')
    main(ap.parse_args())
