"""Accuracy under missing and noisy eye-movement data at test time (Sec. 4.4, Table 7, Fig. 8).

    python evaluate_robustness.py --dataset seed
    python evaluate_robustness.py --dataset seed4
    python evaluate_robustness.py --print_only      # summary tables of the existing CSVs of both datasets

Missing: a fraction r of the test windows (sampled uniformly) lose their eye features (-> training mean,
also inside the TCB histories); the dual-mode variant receives the true availability flags.
Noise: N(0, sigma^2) in standardized units is added to the eye features of all test windows; the availability
flags stay those of the recordings.
Every level except r = 0 and sigma = 0 is repeated with --draws random draws (default 5).
Needs the checkpoints of checkpoints/<dataset>/ctd/<ctd_tag> (train_loso.py without --no_ckpt; default tag
final) and of the baselines in --baselines (tags in --baseline_tags, default 'default'); a missing baseline
checkpoint stops the evaluation. The default --baselines are the ten baselines of Table 7 and Fig. 8
(ROBUST_BASELINES of launch.py); --baselines without names evaluates CTD-GNet alone.
Output: results/<dataset>/robustness_<ctd_tag>.csv with accuracy and macro-F1 per method, condition, level, fold,
seed and draw (Table 7, Fig. 8); its rows with r = 100% also give the rows without eye movements of Table 3 in
summarize.py. The printed table gives the mean +- std over folds of the accuracy (%), where the score of a fold
is the mean over seeds and draws.
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset.seed_dataset import FoldData, ProcessedData            # noqa: E402
from train_baselines import build_baseline, predict as predict_baseline  # noqa: E402
from train_loso import build_model, history_len, predict as predict_ctd   # noqa: E402
from utils.common import CKPTS, PROCESSED, RESULTS, get_device, metrics  # noqa: E402

RATES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
SIGMAS = [0.0, 0.25, 0.5, 1.0, 2.0]


def check_protocol(cfg, path):
    """Checkpoints store the options of their run; this code always feeds window-level DE features with the
    session-wise calibration and all eye-movement features, so a run trained with other data options is refused
    (architecture options that differ already fail in load_state_dict). A missing key means the value of this code,
    except in configs that store eye_feats: the original code wrote them and read a missing norm as 'fold'."""
    for key, value in (('features', 'de'), ('norm', 'session'), ('eye_feats', 'all')):
        got = cfg.get(key, 'fold' if key == 'norm' and 'eye_feats' in cfg else value)
        if got != value:
            raise ValueError(f'{path}: trained with {key}={got!r}; this code supports {key}={value!r} only')


def load_ctd(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    check_protocol(ck['config'], path)
    model = build_model(ck['config'], ck['d_e'], ck['n_classes']).to(device)
    model.teacher.load_state_dict(ck['teacher'])
    model.student.load_state_dict(ck['student'])
    return model.eval(), ck


def load_baseline(method, path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    check_protocol(ck['config'], path)
    model = build_baseline(method, ck['d_e'], ck['n_classes'], ck['config']).to(device)
    model.load_state_dict(ck['state'])
    if ck.get('stage'):
        model.stage = ck['stage']
    return model.eval()


def evaluate(args):
    device = get_device(args.device)
    ctd_dir = os.path.join(CKPTS, args.dataset, 'ctd', args.ctd_tag)
    files = sorted(f for f in os.listdir(ctd_dir) if f.endswith('.pt'))
    out_csv = os.path.join(RESULTS, args.dataset, f'robustness_{args.ctd_tag}.csv')
    rows, data = [], None
    for f in files:
        model, ck = load_ctd(os.path.join(ctd_dir, f), device)
        cfg, split, seed = ck['config'], ck['split'], ck['seed']
        if data is None:
            data = ProcessedData(args.processed, args.dataset)
        fd = FoldData(data, split, device, K=history_len(cfg, model))
        test = fd.idx['test']
        y = fd.y[test].cpu().numpy()
        base = {}
        for m, tag in zip(args.baselines, args.baseline_tags):
            p = os.path.join(CKPTS, args.dataset, m, tag, f)
            if not os.path.exists(p):                 # every requested baseline must be in the table
                raise FileNotFoundError(f'missing checkpoint {p} (baseline {m}, tag {tag})')
            base[m] = load_baseline(m, p, device)
        print(f"{f}: baselines {list(base)}", flush=True)

        def score(eye, missing):
            out = {}
            p = predict_ctd(model, fd, 'test', eye=eye)
            pt, ps = p['teacher'].argmax(1).cpu().numpy(), p['student'].argmax(1).cpu().numpy()
            avail = ~missing[test].cpu().numpy()
            out['teacher'], out['student'] = pt, ps
            out['dual'] = np.where(avail, pt, ps)
            for m, bm in base.items():
                out[m] = predict_baseline(bm, fd, 'test', eye=eye, missing=missing).argmax(1).cpu().numpy()
            return {k: metrics(y, v, data.n_classes) for k, v in out.items()}

        for r in RATES:
            for draw in range(1 if r == 0 else args.draws):
                rng = np.random.RandomState(10007 * split['fold'] + 101 * seed + 7 * draw + int(r * 100))
                n_miss = int(round(r * len(test)))
                rows_m = test[torch.as_tensor(rng.choice(len(test), n_miss, replace=False), device=test.device,
                                              dtype=torch.long)]
                eye, missing = fd.eye_missing(rows_m)
                for k, v in score(eye, missing).items():
                    rows.append([args.dataset, k, 'missing', r, split['fold'], split['test'], seed, draw,
                                 v['acc'], v['f1']])
        for sigma in SIGMAS:
            for draw in range(1 if sigma == 0 else args.draws):
                gen = torch.Generator().manual_seed(20011 * split['fold'] + 101 * seed + 7 * draw + int(sigma * 100))
                eye = fd.eye_noisy(test, sigma, gen)
                for k, v in score(eye, fd.missing).items():
                    rows.append([args.dataset, k, 'noise', sigma, split['fold'], split['test'], seed, draw,
                                 v['acc'], v['f1']])
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['dataset', 'method', 'condition', 'level', 'fold', 'test_subject', 'seed', 'draw', 'acc', 'f1'])
        w.writerows(rows)
    print('saved', out_csv)
    print_table(out_csv)


def aggregate(csv_path):
    """{(method, condition, level): (mean, std over folds)} of accuracy; fold score = mean over seeds and draws."""
    per = defaultdict(list)
    with open(csv_path) as fh:
        for r in csv.DictReader(fh):
            per[(r['method'], r['condition'], float(r['level']), int(r['fold']))].append(float(r['acc']))
    folds = defaultdict(list)
    for (m, c, l, f), v in per.items():
        folds[(m, c, l)].append(np.mean(v))
    return {k: (100 * np.mean(v), 100 * np.std(v)) for k, v in folds.items()}


def print_table(csv_path):
    agg = aggregate(csv_path)
    methods = sorted({k[0] for k in agg})
    for cond, levels in [('missing', RATES), ('noise', SIGMAS)]:
        print(f'\n{cond}: ' + ' '.join(f'{l:>12}' for l in levels))
        for m in methods:
            print(f'{m:>14}: ' + ' '.join(f'{agg[(m, cond, l)][0]:6.2f}+{agg[(m, cond, l)][1]:5.2f}'
                                          if (m, cond, l) in agg else f'{"-":>12}' for l in levels))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', choices=['seed', 'seed4'],
                    help='required for the evaluation; --print_only without --dataset prints both datasets')
    ap.add_argument('--ctd_tag', default='final', help='tag of the CTD-GNet checkpoints')
    ap.add_argument('--baselines', nargs='*', default=None,
                    help='baselines evaluated with CTD-GNet (default: ROBUST_BASELINES of launch.py)')
    ap.add_argument('--baseline_tags', nargs='*', default=None, help='one tag per baseline (default: default)')
    ap.add_argument('--draws', type=int, default=5)
    ap.add_argument('--processed', default=PROCESSED)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--print_only', action='store_true',
                    help='print the summary table of the existing robustness_<ctd_tag>.csv of --dataset (default: '
                         'both datasets)')
    a = ap.parse_args()
    if a.print_only:
        for ds in [a.dataset] if a.dataset else ['seed', 'seed4']:
            path = os.path.join(RESULTS, ds, f'robustness_{a.ctd_tag}.csv')
            print(f'\n{ds}: {path}')
            if os.path.exists(path):
                print_table(path)
            else:
                print('  not found')
        sys.exit()
    if a.dataset is None:
        ap.error('--dataset is required unless --print_only is given')
    if a.baselines is None:
        from launch import ROBUST_BASELINES
        a.baselines = list(ROBUST_BASELINES)
    a.baseline_tags = a.baseline_tags or ['default'] * len(a.baselines)
    if len(a.baseline_tags) != len(a.baselines):
        ap.error(f'--baseline_tags needs one tag per baseline ({len(a.baselines)})')
    evaluate(a)
