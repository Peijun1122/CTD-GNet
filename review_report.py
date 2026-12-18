"""Significance tests of Tables 1, 5 and 6 (CTD-GNet tag final, its variants and the ablations), both datasets.

    python review_report.py      # -> results/review_report.txt and results/review_numbers.json

Needs the results of the launch.py phases baselines (tag default), main and ablation (tags main, abl_no_*,
abl_static), arch (tags abl_gru, stud_nostopgrad), final (tags final, final_nodistill) and review (tags rev_* and
clipout of CTD-GNet, tag clipout of eye_mlp, dgcnn, concat, bimodal_lstm and mmin); a row without results is
marked '(no results)'.
1. Markers of Table 1: two-sided Wilcoxon signed-rank tests on per-fold accuracies (mean over the seeds), teacher
   vs each of the 13 eye-only, fusion and missing-modality baselines and student vs each of the 4 EEG-only
   baselines, with Holm correction within each of the two families.
2. Table 6: teacher accuracy, macro-F1 and validation macro-F1 and student accuracy of every row, and the
   exact two-sided Wilcoxon test (wilcoxon_exact) of the teacher against the first row of its block (uncorrected
   p: the markers of Table 6) with Holm correction within the block. Upper block: variants of the final
   configuration against `final`; lower block: components removed from the base configuration (launch.ABLATIONS)
   against `main`.
3. Stimulus control (tag clipout, Table 5): accuracy on the held-out clips when no subject's windows of these clips
   were used for training (clipout runs; the values of Table 5) and when they were (the regular runs restricted to
   the same test windows through their .pred.npz files), and the teacher against each baseline on the held-out
   clips (two-sided Wilcoxon, Holm correction).
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset.seed_dataset import load_processed, stimulus_holdout  # noqa: E402
from launch import ABLATIONS  # noqa: E402
from utils.common import PROCESSED, RESULTS  # noqa: E402

DATASETS = ['seed4', 'seed']
DS_NAME = {'seed4': 'SEED-IV', 'seed': 'SEED'}
TAG = 'final'
NAMES = {'svm': 'SVM', 'eegnet': 'EEGNet', 'dgcnn': 'DGCNN', 'rgnn': 'RGNN', 'eye_mlp': 'Eye MLP',
         'rf': 'Random forest', 'concat': 'Concatenation', 'bdae': 'BDAE', 'dcca': 'DCCA', 'dcca_am': 'DCCA-AM',
         'tfn': 'TFN', 'lmf': 'LMF', 'misa': 'MISA', 'xattn': 'Cross-attention', 'bimodal_lstm': 'Bimodal-LSTM',
         'xattn_moddrop': 'ModDrop', 'mmin': 'MMIN', 'teacher': 'CTD-GNet teacher', 'student': 'CTD-GNet student'}
EEG_ONLY = ['svm', 'eegnet', 'dgcnn', 'rgnn']
MULTI = ['eye_mlp', 'rf', 'concat', 'bdae', 'dcca', 'dcca_am', 'tfn', 'lmf', 'misa', 'xattn', 'bimodal_lstm',
         'xattn_moddrop', 'mmin']
# Table 6. Upper block: the final configuration (GRU, bidirectional distillation) and its variants; the
# architecture candidates stud_nostopgrad and abl_gru differ from it in the context encoder or in the direction
# of the distillation. Lower block: the base configuration (tag main) and the components removed from it.
CONTROLS = [('final', 'final (GRU, bidirectional)'), ('stud_nostopgrad', 'TCN instead of GRU'),
            ('abl_gru', 'one-directional distillation'), ('final_nodistill', 'no distillation'),
            ('rev_bi_logit', 'bidirectional, logit loss only'), ('rev_bi_topo', 'bidirectional, topology loss only'),
            ('rev_eye_graph', 'eye in edges/nodes/context only'), ('rev_eye_readout', 'eye only in the readout')]
ABLATION_NAMES = {'abl_no_ctx': 'w/o temporal context', 'abl_no_prompts': 'w/o both prompts',
                  'abl_static': 'static learnable adjacency', 'abl_no_mixup': 'w/o mixup',
                  'abl_no_ema': 'w/o weight averaging'}
TABLE6 = [  # key in review_numbers.json, title, rows (the first row is the reference of the block)
    ('controls', 'variants of the final configuration', CONTROLS),
    ('ablations', 'components removed from the base configuration',
     [('main', 'base (TCN, one-directional)')] + [(t, ABLATION_NAMES[t]) for t in ABLATIONS])]
CLIP_METHODS = [('ctd', 'teacher'), ('ctd', 'student'), ('eye_mlp', 'model'), ('dgcnn', 'model'),
                ('concat', 'model'), ('bimodal_lstm', 'model'), ('mmin', 'model')]


def runs(ds, method, tag):
    out = []
    for f in sorted(glob.glob(os.path.join(RESULTS, ds, method, tag, '*.json'))):
        with open(f) as fh:
            out.append((f, json.load(fh)))
    return out


def fold_scores(ds, method, tag, out, key='acc', split='test'):
    """{test subject: mean over seeds} of a metric (in %)."""
    v = defaultdict(list)
    for _, r in runs(ds, method, tag):
        v[r['test_subject']].append(r['outputs'][out][split][key])
    return {s: 100 * float(np.mean(x)) for s, x in v.items()}


def paired(a, b):
    keys = sorted(set(a) & set(b))
    return np.array([a[k] for k in keys]), np.array([b[k] for k in keys])


def wilcoxon(a, b):
    x, y = paired(a, b)
    if len(x) < 5 or np.allclose(x, y):
        return float('nan')
    return float(stats.wilcoxon(x, y, alternative='two-sided').pvalue)


def wilcoxon_exact(a, b):
    """Two-sided Wilcoxon signed-rank test with the exact null distribution of W+, also when absolute differences
    are tied (midranks; differences within 1e-12 count as tied); zero differences are dropped. Used for Table 6."""
    x, y = paired(a, b)
    if len(x) < 5:
        return float('nan')
    d = y - x
    d = d[np.abs(d) > 1e-12]
    n, ad = len(d), np.abs(d)
    order = np.argsort(ad, kind='stable')
    r2 = np.empty(n, dtype=np.int64)                  # doubled ranks, integers also for midranks
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ad[order[j + 1]] - ad[order[i]] < 1e-12:
            j += 1
        r2[order[i:j + 1]] = i + j + 2
        i = j + 1
    count = np.zeros(int(r2.sum()) + 1)               # sign assignments per value of the doubled W+
    count[0] = 1.0
    for r in r2:
        count[r:] = count[r:] + count[:-r]
    w = int(r2[d > 0].sum())
    lo, hi = count[:w + 1].sum(), count[w:].sum()
    return float(min(1.0, 2 * min(lo, hi) / 2.0 ** n))


def holm(p):
    """Holm-adjusted p-values over the tests that were run (finite p); a NaN p (no test) stays NaN."""
    p = np.asarray(p, dtype=float)
    ok = np.flatnonzero(np.isfinite(p))
    adj, run = np.full(len(p), np.nan), 0.0
    for k, i in enumerate(ok[np.argsort(p[ok])]):
        run = max(run, (len(ok) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def ms(d):
    v = np.array(list(d.values()))
    return (float(v.mean()), float(v.std())) if len(v) else (float('nan'), float('nan'))


def significance(ds, lines, num):
    teacher, student = fold_scores(ds, 'ctd', TAG, 'teacher'), fold_scores(ds, 'ctd', TAG, 'student')
    out = {}
    for fam, ref, methods in (('teacher', teacher, MULTI), ('student', student, EEG_ONLY)):
        sc = {m: fold_scores(ds, m, 'default', 'model') for m in methods}
        p = [wilcoxon(ref, sc[m]) for m in methods]
        ph = holm(p)
        lines.append(f'\n[{DS_NAME[ds]}] {fam} vs baselines (two-sided Wilcoxon, Holm over '
                     f'{int(np.isfinite(p).sum())} tests)')
        lines.append(f"  {'method':<16}{'acc':>8}{'diff':>8}{'p raw':>10}{'p Holm':>10}  sig")
        for m, pr, pa in zip(methods, p, ph):
            mu, d = ms(sc[m])[0], ms(ref)[0] - ms(sc[m])[0]
            sig = ('not tested' if np.isnan(pa) else
                   ('higher' if d < 0 else 'lower') + ' (sig.)' if pa < 0.05 else 'n.s.')
            lines.append(f'  {NAMES[m]:<16}{mu:8.2f}{d:+8.2f}{pr:10.4f}{pa:10.4f}  baseline {sig}')
            out[f'{fam}_vs_{m}'] = dict(acc=mu, diff=d, p=pr, p_holm=float(pa))
        n_raw = sum(x < 0.05 for x in p)
        n_holm = sum(x < 0.05 for x in ph)
        lines.append(f'  significant: {n_raw}/{len(methods)} uncorrected, {n_holm}/{len(methods)} after Holm')
        out[f'{fam}_n_sig_raw'], out[f'{fam}_n_sig_holm'] = n_raw, n_holm
    num[ds]['significance'] = out


def controls(ds, lines, num):
    """Both blocks of Table 6 (TABLE6): the teacher of every row against the first row of its block."""
    for key, title, rows in TABLE6:
        ref_tag = rows[0][0]
        pkey = f'p_vs_{ref_tag}'                     # p_vs_final, p_vs_main
        ref = fold_scores(ds, 'ctd', ref_tag, 'teacher')
        out = {}
        for tag, _ in rows:
            t = fold_scores(ds, 'ctd', tag, 'teacher')
            if not t:
                continue
            tf = fold_scores(ds, 'ctd', tag, 'teacher', 'f1')
            tv = fold_scores(ds, 'ctd', tag, 'teacher', 'f1', split='val')
            s = fold_scores(ds, 'ctd', tag, 'student')
            p = float('nan') if tag == ref_tag else wilcoxon_exact(ref, t)
            out[tag] = {'teacher_acc': ms(t), 'teacher_f1': ms(tf)[0], 'teacher_val_f1': ms(tv)[0],
                        'student_acc': ms(s), pkey: p, 'n_folds': len(t)}
        tested = [tag for tag in out if tag != ref_tag and np.isfinite(out[tag][pkey])]
        for tag, pa in zip(tested, holm([out[tag][pkey] for tag in tested])):
            out[tag]['p_holm'] = float(pa)
        lines.append(f'\n[{DS_NAME[ds]}] Table 6, {title} (teacher | student; p: teacher vs {ref_tag}, exact '
                     f'two-sided Wilcoxon, uncorrected and Holm over the {len(tested)} tests of the block)')
        lines.append(f"  {'tag':<18}{'description':<36}{'T acc':>8}{'T F1':>8}{'T valF1':>9}{'S acc':>8}{'p':>9}"
                     f"{'p Holm':>9}")
        for tag, desc in rows:
            if tag not in out:
                lines.append(f'  {tag:<18}{desc:<36}  (no results)')
                continue
            o = out[tag]
            lines.append(f"  {tag:<18}{desc:<36}{o['teacher_acc'][0]:8.2f}{o['teacher_f1']:8.2f}"
                         f"{o['teacher_val_f1']:9.2f}{o['student_acc'][0]:8.2f}{o[pkey]:9.4f}"
                         f"{o.get('p_holm', float('nan')):9.4f}")
        if len(tested) < len(rows) - 1:
            lines.append(f'  warning: {len(rows) - 1 - len(tested)} row(s) without a test (no results or fewer than '
                         f'5 folds), so Holm runs over {len(tested)} instead of {len(rows) - 1} tests')
        num[ds][key] = out


def clip_control(ds, lines, num):
    clip = runs(ds, 'ctd', 'clipout')
    if not clip:
        lines.append(f'\n[{DS_NAME[ds]}] stimulus control: no clipout results')
        return
    data = load_processed(PROCESSED, ds)
    masks = {r['fold']: stimulus_holdout(data, r['fold']) for _, r in clip}
    out = {}
    lines.append(f'\n[{DS_NAME[ds]}] stimulus control: accuracy on the held-out clips (mean over folds)')
    lines.append(f"  {'method':<18}{'seen':>8}{'unseen':>8}{'drop':>8}{'p':>9}")
    unseen_all = {}
    for method, o in CLIP_METHODS:
        reg_tag = TAG if method == 'ctd' else 'default'
        seen, unseen = defaultdict(list), defaultdict(list)
        for f, r in runs(ds, method, 'clipout'):
            unseen[r['test_subject']].append(100 * r['outputs'][o]['test']['acc'])
            reg = os.path.join(RESULTS, ds, method, reg_tag, os.path.basename(f))[:-5] + '.pred.npz'
            if not os.path.exists(reg):
                continue
            z = np.load(reg)
            if r['fold'] not in masks:              # a fold without CTD-GNet clipout results
                masks[r['fold']] = stimulus_holdout(data, r['fold'])
            keep = masks[r['fold']][z['rows']]
            pred = np.asarray(z[o], dtype=np.float32)[keep].argmax(1)
            seen[r['test_subject']].append(100 * float(np.mean(pred == z['y'][keep])))
        su = {k: float(np.mean(v)) for k, v in unseen.items()}
        ss = {k: float(np.mean(v)) for k, v in seen.items()}
        unseen_all[(method, o)] = su
        p = wilcoxon(ss, su) if ss else float('nan')
        name = NAMES['teacher' if o == 'teacher' else 'student' if o == 'student' else method]
        lines.append(f'  {name:<18}{ms(ss)[0]:8.2f}{ms(su)[0]:8.2f}{ms(ss)[0] - ms(su)[0]:8.2f}{p:9.4f}')
        out[name] = dict(seen=ms(ss), unseen=ms(su), p_seen_vs_unseen=p)
    t = unseen_all[('ctd', 'teacher')]
    others = [(m, o) for m, o in CLIP_METHODS if m != 'ctd']
    p = [wilcoxon(t, unseen_all[k]) for k in others]
    lines.append('  teacher vs baselines on unseen clips (two-sided Wilcoxon, Holm): '
                 + ', '.join(f'{NAMES[m]} p={a:.4f}' for (m, _), a in zip(others, holm(p))))
    out['teacher_vs_baselines_holm'] = {NAMES[m]: float(a) for (m, _), a in zip(others, holm(p))}
    n_test = [int((masks[f] & (data.subject == s)).sum()) for f, s in
              {(r['fold'], r['test_subject']) for _, r in clip}]
    out['test_windows_per_fold'] = [int(min(n_test)), int(max(n_test))]
    lines.append(f'  held-out test windows per fold: {min(n_test)}-{max(n_test)}')
    num[ds]['clip_control'] = out


if __name__ == '__main__':
    lines, num = [f'review report ({RESULTS})'], {ds: {} for ds in DATASETS}
    for ds in DATASETS:
        significance(ds, lines, num)
        controls(ds, lines, num)
        clip_control(ds, lines, num)
    txt = '\n'.join(lines)
    print(txt)
    with open(os.path.join(RESULTS, 'review_report.txt'), 'w') as fh:
        fh.write(txt + '\n')
    with open(os.path.join(RESULTS, 'review_numbers.json'), 'w') as fh:
        json.dump(num, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print('saved', os.path.join(RESULTS, 'review_report.txt'))
