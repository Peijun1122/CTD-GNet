"""Baselines under the same LOSO folds, features, session-wise calibration and validation subjects as CTD-GNet
(Sec. 4.1; results in Tables 1-3, 5 and 7).

    python train_baselines.py --dataset seed4 --method dgcnn
    python train_baselines.py --dataset seed4 --method svm --seeds 0          # deterministic
    python train_baselines.py --dataset seed4 --method xattn_moddrop
    python train_baselines.py --dataset seed4 --method mmin --tag clipout --clip_out  # unseen film clips (Table 5)

Methods (the 17 baselines of Table 1)
  EEG only   : svm, eegnet (needs preprocess.py --save_raw), dgcnn, rgnn
  eye only   : eye_mlp, rf
  fusion     : concat, bdae, dcca, dcca_am, tfn, lmf, misa, xattn, bimodal_lstm (uses --K past windows)
  missing    : xattn_moddrop, mmin
launch.py trains every method with the tag default and five of them with --tag clipout --clip_out (Table 5).
Results: results/<dataset>/<method>/<tag>/*.json (+ *.pred.npz for the neural baselines);
checkpoints: checkpoints/<dataset>/<method>/<tag>/*.pt (neural baselines).
"""
import argparse
import copy
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset.seed_dataset import FoldData, load_processed, loso_folds, stimulus_holdout  # noqa: E402
from models.baselines import (BDAE, DCCA, DCCAAM, DGCNN, LMF, MISA, MMIN, RGNN, TFN,  # noqa: E402
                              BimodalLSTM, ConcatMLP, CrossAttention, EEGNet, EyeMLP, emotion_soft_labels)
from utils.common import (PROCESSED, ckpt_path, get_device, metrics, result_path, save_json,  # noqa: E402
                          save_pred, seed_everything, state_copy)

TORCH_METHODS = ['eye_mlp', 'eegnet', 'dgcnn', 'rgnn', 'concat', 'bdae', 'dcca', 'dcca_am', 'tfn', 'lmf', 'misa',
                 'xattn', 'bimodal_lstm', 'xattn_moddrop', 'mmin']
HISTORY_METHODS = ['bimodal_lstm']
SKLEARN_METHODS = ['svm', 'rf']


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', choices=['seed', 'seed4'], required=True)
    ap.add_argument('--method', choices=TORCH_METHODS + SKLEARN_METHODS, required=True)
    ap.add_argument('--tag', default='default')
    ap.add_argument('--processed', default=PROCESSED)
    ap.add_argument('--K', type=int, default=5, help='past windows of the sequence baselines (bimodal_lstm)')
    ap.add_argument('--folds', type=int, nargs='*', default=None)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--device', default='auto')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--pre_epochs', type=int, default=30, help='unsupervised stage of BDAE / DCCA')
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--lr_min', type=float, default=1e-5)
    ap.add_argument('--wd', type=float, default=1e-2)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--cca_bs', type=int, default=1024)
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--rgnn_l1', type=float, default=1e-4)
    ap.add_argument('--rgnn_eps', type=float, default=0.2, help='EmotionDL label smoothing')
    ap.add_argument('--svm_C', type=float, nargs='+', default=[0.1, 1.0, 10.0])
    ap.add_argument('--rf_depth', type=int, nargs='+', default=[0, 10, 20], help='0 = unlimited')
    ap.add_argument('--n_jobs', type=int, default=4, help='CPU processes of the random forest')
    ap.add_argument('--raw_on_cpu', action='store_true', help='keep EEGNet segments in host memory')
    ap.add_argument('--clip_out', action='store_true',
                    help='stimulus control: the clips held out in this fold are removed from the training and '
                         'validation subjects, and the test subject is evaluated on these clips only')
    return ap


def build_baseline(method, d_e, n_classes, cfg):
    c = cfg if isinstance(cfg, dict) else vars(cfg)
    p = c.get('dropout', 0.3)
    if method == 'eye_mlp':
        return EyeMLP(d_e, n_classes, dropout=p, hidden=128)
    if method == 'eegnet':
        return EEGNet(n_classes, dropout=0.25)
    if method == 'dgcnn':
        return DGCNN(n_classes, dropout=p, hidden=32)
    if method == 'rgnn':
        return RGNN(n_classes, dropout=p, l1=c.get('rgnn_l1', 1e-4), hidden=64)
    if method == 'concat':
        return ConcatMLP(d_e, n_classes, dropout=p, hidden=256)
    if method == 'bdae':
        return BDAE(d_e, n_classes, dropout=p)
    if method == 'dcca':
        return DCCA(d_e, n_classes, dropout=p)
    if method == 'dcca_am':
        return DCCAAM(d_e, n_classes, dropout=p)
    if method == 'tfn':
        return TFN(d_e, n_classes, dropout=p)
    if method == 'lmf':
        return LMF(d_e, n_classes, dropout=p)
    if method == 'misa':
        return MISA(d_e, n_classes, dropout=p)
    if method == 'bimodal_lstm':
        return BimodalLSTM(d_e, n_classes, dropout=p)
    if method in ('xattn', 'xattn_moddrop'):
        return CrossAttention(d_e, n_classes, dropout=p, moddrop=0.5 if method == 'xattn_moddrop' else 0.0)
    if method == 'mmin':
        return MMIN(d_e, n_classes, dropout=p)
    raise ValueError(method)


@torch.no_grad()
def predict(model, fd, split, eye=None, missing=None, bs=1024):
    model.eval()
    hist = getattr(model, 'needs_history', False)
    out = [model(fd.batch(idx, eye=eye, missing=missing, need_hist=hist))['logits']
           for idx in fd.batches(split, bs)]
    return torch.cat(out)


def fit(model, fd, args, n_classes, loss_fn, epochs, select=True, bs=None, score_fn=None, seed=0, label=''):
    """AdamW + cosine annealing; with select=True, early stopping on validation macro-F1."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=args.lr_min)
    gen = torch.Generator().manual_seed(seed)
    y_val = fd.y[fd.idx['val']].cpu().numpy()
    score_fn = score_fn or (lambda: metrics(y_val, predict(model, fd, 'val').argmax(1).cpu().numpy(), n_classes))
    best = dict(f1=-1.0, epoch=0, state=None, val=None)
    hist = getattr(model, 'needs_history', False)
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for idx in fd.batches('train', bs or args.bs, shuffle=True, generator=gen):
            b = fd.batch(idx, need_hist=hist)
            loss = loss_fn(model(b), b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot, nb = tot + loss.detach(), nb + 1          # stays on the GPU: one sync per epoch
        sched.step()
        tot = float(tot)
        if not select:
            if not args.quiet and (epoch % 10 == 0 or epoch == 1):
                print(f'  [{label}] ep {epoch:3d} loss {tot / nb:.4f} | {time.time() - t0:.0f}s', flush=True)
            continue
        v = score_fn()
        if v['f1'] > best['f1']:
            best.update(f1=v['f1'], epoch=epoch, state=state_copy(model), val=dict(acc=v['acc'], f1=v['f1']))
        if not args.quiet:
            print(f"  [{label}] ep {epoch:3d} loss {tot / nb:.4f} | val acc {v['acc']:.3f} f1 {v['f1']:.3f} | "
                  f"{time.time() - t0:.0f}s", flush=True)
        if epoch - best['epoch'] >= args.patience:
            break
    if select:
        model.load_state_dict(best['state'])
    return best


def ce_loss(out, b):
    return F.cross_entropy(out['logits'], b['y']) + out['aux']


def run_torch(args, data, split, seed, device):
    seed_everything(seed)
    method, C = args.method, data.n_classes
    model = build_baseline(method, data.d_e, C, args).to(device)
    holdout = stimulus_holdout(data, split['fold']) if getattr(args, 'clip_out', False) else None
    fd = FoldData(data, split, device, K=args.K if method in HISTORY_METHODS else 0, need_raw=method == 'eegnet',
                  raw_on_device=not args.raw_on_cpu, holdout=holdout)
    y_val = fd.y[fd.idx['val']].cpu().numpy()

    if method == 'rgnn':
        q = emotion_soft_labels(C, args.rgnn_eps).to(device)
        best = fit(model, fd, args, C, lambda o, b: F.cross_entropy(o['logits'], q[b['y']]) + o['aux'],
                   args.epochs, seed=seed, label=method)
    elif method in ('bdae', 'dcca', 'dcca_am'):
        model.stage = 'pretrain'
        fit(model, fd, args, C, lambda o, b: o['aux'], args.pre_epochs, select=False,
            bs=args.cca_bs if method.startswith('dcca') else args.bs, seed=seed, label=f'{method}-pretrain')
        model.stage = 'finetune'
        best = fit(model, fd, args, C, ce_loss, args.epochs, seed=seed, label=method)
    elif method == 'mmin':
        model.stage = 'pretrain'
        fit(model, fd, args, C, ce_loss, args.epochs, seed=seed, label='mmin-pretrain')
        model.target = [copy.deepcopy(model.enc_g).eval().requires_grad_(False),
                        copy.deepcopy(model.enc_e).eval().requires_grad_(False)]
        model.stage = 'mmin'
        all_missing = torch.ones_like(fd.missing)

        def score():          # mean of the validation scores with and without eye data
            full = metrics(y_val, predict(model, fd, 'val').argmax(1).cpu().numpy(), C)
            miss = metrics(y_val, predict(model, fd, 'val', eye=torch.zeros_like(fd.eye), missing=all_missing)
                           .argmax(1).cpu().numpy(), C)
            return dict(acc=(full['acc'] + miss['acc']) / 2, f1=(full['f1'] + miss['f1']) / 2)
        best = fit(model, fd, args, C, ce_loss, args.epochs, score_fn=score, seed=seed, label='mmin')
    else:
        best = fit(model, fd, args, C, ce_loss, args.epochs, seed=seed, label=method)

    y = fd.y[fd.idx['test']].cpu().numpy()
    prob = torch.softmax(predict(model, fd, 'test').float(), -1).cpu().numpy()
    pred = prob.argmax(1)
    path = ckpt_path(args.dataset, method, args.tag, split['fold'], split['test'], seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(dict(state=best['state'], config=vars(args), split=split, seed=seed, d_e=data.d_e, n_classes=C,
                    stage=getattr(model, 'stage', None)), path)
    return dict(model=dict(best_epoch=best['epoch'], val=best['val'], test=metrics(y, pred, C)),
                _pred=dict(rows=fd.idx['test'].cpu().numpy(), y=y, probs=dict(model=prob)))


def run_sklearn(args, data, split, seed):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    holdout = stimulus_holdout(data, split['fold']) if getattr(args, 'clip_out', False) else None
    fd = FoldData(data, split, 'cpu', K=0, holdout=holdout)
    feats = (lambda i: fd.de[i].flatten(1).numpy()) if args.method == 'svm' else (lambda i: fd.eye[i].numpy())
    X = {k: feats(fd.idx[k]) for k in ('train', 'val', 'test')}
    Y = {k: fd.y[fd.idx[k]].numpy() for k in ('train', 'val', 'test')}
    if args.method == 'svm':
        grid = [dict(C=c) for c in args.svm_C]
        make = lambda g: SVC(C=g['C'], kernel='rbf', gamma='scale', cache_size=4000)
    else:
        grid = [dict(max_depth=d or None) for d in args.rf_depth]
        make = lambda g: RandomForestClassifier(500, max_depth=g['max_depth'], n_jobs=args.n_jobs, random_state=seed)
    best = None
    for g in grid:
        t0 = time.time()
        clf = make(g).fit(X['train'], Y['train'])
        v = metrics(Y['val'], clf.predict(X['val']), data.n_classes)
        print(f'  [{args.method}] {g} val acc {v["acc"]:.3f} f1 {v["f1"]:.3f} ({time.time() - t0:.0f}s)', flush=True)
        if best is None or v['f1'] > best[1]['f1']:
            best = (g, v, clf)
    g, v, clf = best
    return dict(model=dict(best_param=g, val=dict(acc=v['acc'], f1=v['f1']),
                           test=metrics(Y['test'], clf.predict(X['test']), data.n_classes)))


def run_experiment(args):
    device = get_device(args.device)
    data = load_processed(args.processed, args.dataset)
    folds = loso_folds(data.subjects)
    chosen = folds if args.folds is None else [folds[i] for i in args.folds]
    print(f'[{args.dataset}/{args.method}/{args.tag}] device={device} folds={[f["fold"] for f in chosen]} '
          f'seeds={args.seeds}', flush=True)
    for split in chosen:
        for seed in args.seeds:
            path = result_path(args.dataset, args.method, args.tag, split['fold'], split['test'], seed)
            if os.path.exists(path) and not args.overwrite:
                print(f'  skip existing {os.path.basename(path)}')
                continue
            print(f"fold {split['fold']} test subject {split['test']} val {split['val']} seed {seed}", flush=True)
            t0 = time.time()
            if args.method in SKLEARN_METHODS:
                outputs = run_sklearn(args, data, split, seed)
            else:
                outputs = run_torch(args, data, split, seed, device)
            pred = outputs.pop('_pred', None)
            res = dict(method=args.method, tag=args.tag, dataset=args.dataset, fold=split['fold'],
                       test_subject=split['test'], val_subjects=split['val'], seed=seed, time_s=time.time() - t0,
                       config=vars(args), outputs=outputs)
            save_json(res, path)
            if pred is not None:
                save_pred(path, pred['rows'], pred['y'], pred['probs'])
            te = outputs['model']['test']
            print(f"  -> test acc {te['acc']:.4f} f1 {te['f1']:.4f} ({res['time_s']:.0f}s)", flush=True)


if __name__ == '__main__':
    run_experiment(get_parser().parse_args())
