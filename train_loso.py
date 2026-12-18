r"""CTD-GNet under leave-one-subject-out: teacher and student trained jointly (Sec. 3).

Final configuration of the paper on LOSO fold 0 (seeds 0, 1 and 2): lambda_1..3, tau and K selected on the
validation subjects (Sec. 4.1), the teacher options FINAL_TEACHER of launch.py (--node_path gated ... --eye_pool)
and the architecture selected on the validation subjects, a GRU context encoder with bidirectional distillation
(--variant gru --no_stopgrad):

    python train_loso.py --dataset seed --tag final --folds 0 --lam 2 2 2 --tau 4 --K 5 \
        --node_path gated --eye_branch --aux_w 0.5 --mixup 0.4 --ema 0.995 --ctx_readout --eye_pool \
        --variant gru --no_stopgrad
    python train_loso.py --dataset seed4 --tag final --folds 0 --lam 0.5 2 0.5 --tau 2 --K 5 \
        --node_path gated --eye_branch --aux_w 0.5 --mixup 0.4 --ema 0.995 --ctx_readout --eye_pool \
        --variant gru --no_stopgrad

launch.py runs these options for every fold and seed (one task per --folds <f> --seeds <s>) and builds the
options of every other run of the paper. Without --variant gru --no_stopgrad the same options give the base
configuration (TCN context encoder, stop-gradient on the teacher side of the distillation losses, i.e.
one-directional distillation), which the hyperparameter search, the lower block of Table 6 and the
distillation baselines of Table 3 use. Other runs add options to one of the two configurations, for example
    --distill none                    student trained without distillation (tags nodistill, final_nodistill)
    --losses logit                    one distillation loss only (Table 6)
    --variant no_ctx                  a teacher ablation (Table 6)
    --distill fitnets --lam_kd 1      a distillation baseline for the student (Table 3)
    --clip_out                        stimulus-disjoint protocol: unseen film clips (Table 5)

One run gives the teacher (EEG, eye movements and the K past windows), the student (one EEG window) and the
dual-mode variant (teacher where the eye data are valid, student elsewhere). --mixup mixes pairs of training
windows (inputs, histories and labels; Zhang et al., 2018), --ema evaluates and keeps an exponential moving
average of the weights. Every run uses window-level DE features with the session-wise calibration of
dataset/seed_dataset.py.
Results: results/<dataset>/ctd/<tag>/*.json (+ *.pred.npz: test-window probabilities)
Checkpoints: checkpoints/<dataset>/ctd/<tag>/*.pt
"""
import argparse
import copy
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset.electrodes import knn_neighbours                                   # noqa: E402
from dataset.seed_dataset import FoldData, load_processed, loso_folds, stimulus_holdout  # noqa: E402
from models.ctd_gnet import TEACHER_VARIANTS, CTDGNet                          # noqa: E402
from utils.common import (PROCESSED, ckpt_path, get_device, metrics, result_path, save_json,  # noqa: E402
                          save_pred, seed_everything, state_copy)
from utils.losses import FitNetsLoss, LSPLoss, logit_loss, rel_loss, rkd_loss, sp_loss, topo_loss  # noqa: E402

DISTILL = ['ctd', 'none', 'kd', 'fitnets', 'rkd', 'sp', 'lsp']


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', choices=['seed', 'seed4'], required=True)
    ap.add_argument('--tag', default='main', help='name of this configuration (output folder)')
    ap.add_argument('--processed', default=PROCESSED)
    ap.add_argument('--folds', type=int, nargs='*', default=None, help='fold indices to run (default all)')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--device', default='auto')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--no_ckpt', action='store_true')
    ap.add_argument('--quiet', action='store_true')
    # architecture (teacher: Sec. 3.2, student: Sec. 3.3); --variant gru selects the GRU context encoder of the
    # final configuration, --variant no_ctx / no_prompts / static the teacher ablations of Table 6
    ap.add_argument('--variant', default='full', choices=list(TEACHER_VARIANTS))
    ap.add_argument('--K', type=int, default=5, help='history windows')
    ap.add_argument('--t_dh', type=int, default=64)
    ap.add_argument('--t_dk', type=int, default=32)
    ap.add_argument('--t_layers', type=int, default=3)
    ap.add_argument('--s_dh', type=int, default=32)
    ap.add_argument('--s_dk', type=int, default=16)
    ap.add_argument('--s_layers', type=int, default=2)
    ap.add_argument('--d_s', type=int, default=32)
    ap.add_argument('--d_c', type=int, default=64)
    ap.add_argument('--tcn_levels', type=int, default=2)
    ap.add_argument('--kernel', type=int, default=3)
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--node_path', choices=['none', 'gated'], default='none',
                    help="'gated': gated, electrode-specific eye-movement term in every node embedding (Sec. 3.2)")
    ap.add_argument('--eye_branch', action='store_true',
                    help='fuse the graph readout with an eye encoder by a gated multimodal unit (GMU readout, '
                         'Sec. 3.2)')
    ap.add_argument('--d_r', type=int, default=64, help='width of the GMU fusion')
    ap.add_argument('--ctx_readout', action='store_true',
                    help='the context vector of the temporal context bank is a third input of the GMU readout')
    ap.add_argument('--eye_pool', action='store_true',
                    help='the eye cue is the mean eye feature of the current and the K past windows')
    ap.add_argument('--aux_w', type=float, default=0.0,
                    help='weight lambda_a of the cross-entropy of the eye-only and graph-only auxiliary heads '
                         '(needs --eye_branch; 0 = no auxiliary heads)')
    # controls on the final configuration: routes of the eye movements (Table 6), unseen film clips (Table 5)
    ap.add_argument('--no_eye_prompt', action='store_true', help='no eye movements in the keys (edge route)')
    ap.add_argument('--ctx_no_eye', action='store_true', help='no eye movements in the context-bank tokens')
    ap.add_argument('--readout_no_eye', action='store_true', help='no eye movements in the GMU readout')
    ap.add_argument('--clip_out', action='store_true',
                    help='stimulus control: the clips held out in this fold are removed from the training and '
                         'validation subjects, and the test subject is evaluated on these clips only')
    # mixup and weight averaging (part of FINAL_TEACHER in launch.py; Table 6 removes each of them)
    ap.add_argument('--mixup', type=float, default=0.0, help='mixup Beta(alpha, alpha) parameter (0 = off)')
    ap.add_argument('--ema', type=float, default=0.0, help='decay of the weight EMA used for evaluation (0 = off)')
    # distillation
    ap.add_argument('--distill', choices=DISTILL, default='ctd')
    ap.add_argument('--losses', default='topo,rel,logit', help="subset of topo,rel,logit for --distill ctd")
    ap.add_argument('--lam', type=float, nargs=3, default=[1.0, 1.0, 1.0], help='lambda_1..3')
    ap.add_argument('--lam_kd', type=float, default=1.0, help='weight of a baseline distillation loss')
    ap.add_argument('--tau', type=float, default=4.0)
    ap.add_argument('--tau_r', type=float, default=0.1)
    ap.add_argument('--no_stopgrad', action='store_true')
    # optimisation
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--warmup', type=int, default=10, help='E_w of the distillation ramp')
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--lr_min', type=float, default=1e-5)
    ap.add_argument('--wd', type=float, default=1e-2)
    ap.add_argument('--bs', type=int, default=128)
    return ap


def build_model(cfg, d_e, n_classes):
    """cfg: argparse namespace or dict with the architecture fields (e.g. the config stored in a checkpoint)."""
    c = cfg if isinstance(cfg, dict) else vars(cfg)
    return CTDGNet(d_e, n_classes, teacher_variant=c['variant'],
                   t_dh=c['t_dh'], t_dk=c['t_dk'], t_layers=c['t_layers'], s_dh=c['s_dh'], s_dk=c['s_dk'],
                   s_layers=c['s_layers'], d_s=c['d_s'], d_c=c['d_c'], tcn_levels=c['tcn_levels'],
                   kernel=c['kernel'], dropout=c['dropout'], node_path=c.get('node_path', 'none'),
                   eye_branch=c.get('eye_branch', False), d_r=c.get('d_r', 64),
                   aux_heads=c.get('aux_w', 0.0) > 0, ctx_readout=c.get('ctx_readout', False),
                   eye_pool=c.get('eye_pool', False),
                   eye_prompt=not c.get('no_eye_prompt', False), ctx_eye=not c.get('ctx_no_eye', False),
                   readout_eye=not c.get('readout_no_eye', False))


def mix_batch(b, alpha):
    """Mixup of a batch: inputs and histories of window i are mixed with those of window perm(i).
    Returns the mixed batch and a cross-entropy function for the mixed labels."""
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(len(b['y']), device=b['y'].device)
    out = dict(b)
    for k in ('de', 'eye', 'de_hist', 'eye_hist'):
        if k in b:
            out[k] = lam * b[k] + (1 - lam) * b[k][perm]
    y_a, y_b = b['y'], b['y'][perm]
    return out, lambda logits: lam * F.cross_entropy(logits, y_a) + (1 - lam) * F.cross_entropy(logits, y_b)


@torch.no_grad()
def ema_update(ema, model, decay):
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.lerp_(p, 1.0 - decay)
    for be, b in zip(ema.buffers(), model.buffers()):
        be.copy_(b)


@torch.no_grad()
def test_probs(model, fd, split='test', bs=2048):
    """Softmax outputs of the teacher and the student on the windows of `split`, in the order of fd.idx[split]
    (stored as float16 by save_pred)."""
    model.eval()
    out = {}
    for idx in fd.batches(split, bs):
        b = fd.batch(idx, need_hist=fd.hist is not None)
        for name, v in (('teacher', model.teacher(b)['logits']), ('student', model.student(b)['logits'])):
            out.setdefault(name, []).append(torch.softmax(v.float(), -1))
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}


def history_len(cfg, model):
    c = cfg if isinstance(cfg, dict) else vars(cfg)
    return c['K'] if model.teacher.needs_history else 0


def distill_loss(args, t, s, extra):
    """Weighted distillation loss and its unweighted components (for logging)."""
    if args.distill == 'ctd':
        use = [x for x in args.losses.split(',') if x]
        fns = dict(topo=lambda: topo_loss(t, s, args.tau), rel=lambda: rel_loss(t, s, args.tau_r),
                   logit=lambda: logit_loss(t, s, args.tau))
        lam = dict(topo=args.lam[0], rel=args.lam[1], logit=args.lam[2])
        parts = {k: fns[k]() for k in use}
        return sum(lam[k] * v for k, v in parts.items()), parts
    fn = dict(kd=lambda: logit_loss(t, s, args.tau), rkd=lambda: rkd_loss(t, s), sp=lambda: sp_loss(t, s),
              fitnets=lambda: extra(t, s), lsp=lambda: extra(t, s))[args.distill]
    v = fn()
    return args.lam_kd * v, {args.distill: v}


@torch.no_grad()
def predict(model, fd, split, eye=None, which=('teacher', 'student'), bs=2048):
    model.eval()
    out = {w: [] for w in which}
    for idx in fd.batches(split, bs):
        b = fd.batch(idx, eye=eye, need_hist=fd.hist is not None)
        for w in which:
            out[w].append(getattr(model, w)(b)['logits'])
    return {w: torch.cat(v) for w, v in out.items()}


def macro_f1(logits, y, n_classes):
    return metrics(y.cpu().numpy(), logits.argmax(1).cpu().numpy(), n_classes)


def run_fold(args, data, split, seed, device):
    seed_everything(seed)
    model = build_model(args, data.d_e, data.n_classes).to(device)
    holdout = stimulus_holdout(data, split['fold']) if getattr(args, 'clip_out', False) else None
    fd = FoldData(data, split, device, K=history_len(args, model), holdout=holdout)
    extra = None
    if args.distill == 'fitnets':
        extra = FitNetsLoss(args.s_dh, args.t_dh).to(device)
    elif args.distill == 'lsp':
        extra = LSPLoss(knn_neighbours(8), tau=args.tau_r).to(device)
    params = list(model.parameters()) + (list(extra.parameters()) if extra is not None else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr_min)
    gen = torch.Generator().manual_seed(seed)
    y_val = fd.y[fd.idx['val']]
    best = {m: dict(f1=-1.0, epoch=0, state=None, val=None) for m in ('teacher', 'student')}
    mixup, ema_decay = getattr(args, 'mixup', 0.0), getattr(args, 'ema', 0.0)
    ema = copy.deepcopy(model).requires_grad_(False) if ema_decay > 0 else None
    net = ema if ema is not None else model                  # the weights that are evaluated and kept
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        omega = min(1.0, epoch / args.warmup)
        tot, nb, logs = 0.0, 0, {}
        for idx in fd.batches('train', args.bs, shuffle=True, generator=gen):
            b = fd.batch(idx, need_hist=fd.hist is not None)
            if mixup > 0:
                b, ce = mix_batch(b, mixup)
            else:
                ce = lambda logits, y=b['y']: F.cross_entropy(logits, y)     # noqa: E731
            t, s = model.teacher(b), model.student(b)
            ce_t, ce_s = ce(t['logits']), ce(s['logits'])
            loss = ce_t + ce_s
            parts = dict(ce_T=ce_t, ce_S=ce_s, maxA_T=t['A'].detach().amax(-1).mean(),
                         maxA_S=s['A'].detach().amax(-1).mean())      # attention sharpness (1 = one-hot rows)
            if 'gmu_graph' in t:
                parts['gmu_T'] = t['gmu_graph'].detach().mean()       # weight of the graph pathway
            if 'logits_eye' in t:                                     # auxiliary unimodal heads (--aux_w)
                ce_e, ce_g = ce(t['logits_eye']), ce(t['logits_graph'])
                loss = loss + args.aux_w * (ce_e + ce_g)
                parts.update(ce_eye=ce_e, ce_graph=ce_g)
            if args.distill != 'none':
                if args.no_stopgrad:                                  # bidirectional distillation
                    tt = t
                else:                                                 # stop-gradient on the teacher side
                    tt = {k: v.detach() for k, v in t.items()}
                kd, kd_parts = distill_loss(args, tt, s, extra)
                loss, parts = loss + omega * kd, {**parts, **kd_parts}
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if ema is not None:
                ema_update(ema, model, ema_decay)
            tot, nb = tot + loss.detach(), nb + 1          # stays on the GPU: one sync per epoch
            for k, v in parts.items():
                logs[k] = logs.get(k, 0.0) + (v.detach() if torch.is_tensor(v) else v)
        sched.step()
        p = predict(net, fd, 'val')
        msg = []
        for m in ('teacher', 'student'):
            v = macro_f1(p[m], y_val, data.n_classes)
            if v['f1'] > best[m]['f1']:
                best[m].update(f1=v['f1'], epoch=epoch, state=state_copy(getattr(net, m)),
                               val=dict(acc=v['acc'], f1=v['f1']))
            msg.append(f"{m[0].upper()} acc {v['acc']:.3f} f1 {v['f1']:.3f}")
        if not args.quiet:
            comp = ' '.join(f'{k} {float(v) / nb:.3f}' for k, v in logs.items())
            print(f"  ep {epoch:3d} loss {float(tot) / nb:.3f} ({comp}) | val {' | '.join(msg)} | "
                  f"{time.time() - t0:.0f}s", flush=True)
        if epoch - max(best['teacher']['epoch'], best['student']['epoch']) >= args.patience:
            break

    model.teacher.load_state_dict(best['teacher']['state'])
    model.student.load_state_dict(best['student']['state'])
    probs = test_probs(model, fd)
    y = fd.y[fd.idx['test']].cpu().numpy()
    m_t = (~fd.missing[fd.idx['test']]).cpu().numpy()
    pred_t, pred_s = probs['teacher'].argmax(1), probs['student'].argmax(1)
    res = dict(method='ctd', tag=args.tag, dataset=args.dataset, fold=split['fold'], test_subject=split['test'],
               val_subjects=split['val'], seed=seed, epochs_run=epoch, time_s=time.time() - t0, config=vars(args),
               _pred=dict(rows=fd.idx['test'].cpu().numpy(), y=y, probs=probs),
               outputs=dict(
                   teacher=dict(best_epoch=best['teacher']['epoch'], val=best['teacher']['val'],
                                test=metrics(y, pred_t, data.n_classes)),
                   student=dict(best_epoch=best['student']['epoch'], val=best['student']['val'],
                                test=metrics(y, pred_s, data.n_classes)),
                   dual=dict(val=best['teacher']['val'],
                             test=metrics(y, np.where(m_t, pred_t, pred_s), data.n_classes))))
    if not args.no_ckpt:
        path = ckpt_path(args.dataset, 'ctd', args.tag, split['fold'], split['test'], seed)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(dict(teacher=best['teacher']['state'], student=best['student']['state'], config=vars(args),
                        split=split, seed=seed, d_e=data.d_e, n_classes=data.n_classes), path)
    return res


def run_experiment(args):
    device = get_device(args.device)
    data = load_processed(args.processed, args.dataset)
    folds = loso_folds(data.subjects)
    chosen = folds if args.folds is None else [folds[i] for i in args.folds]
    print(f'[{args.dataset}/{args.tag}] device={device} windows={len(data.y)} d_e={data.d_e} '
          f'classes={data.n_classes} folds={[f["fold"] for f in chosen]} seeds={args.seeds}', flush=True)
    out = []
    for split in chosen:
        for seed in args.seeds:
            path = result_path(args.dataset, 'ctd', args.tag, split['fold'], split['test'], seed)
            if os.path.exists(path) and not args.overwrite:
                print(f'  skip existing {os.path.basename(path)}')
                continue
            print(f"fold {split['fold']} test subject {split['test']} val {split['val']} seed {seed}", flush=True)
            res = run_fold(args, data, split, seed, device)
            pred = res.pop('_pred')
            save_json(res, path)
            save_pred(path, pred['rows'], pred['y'], pred['probs'])
            o = res['outputs']
            print(f"  -> test teacher acc {o['teacher']['test']['acc']:.4f} f1 {o['teacher']['test']['f1']:.4f} | "
                  f"student acc {o['student']['test']['acc']:.4f} f1 {o['student']['test']['f1']:.4f} "
                  f"({res['time_s']:.0f}s)", flush=True)
            out.append(res)
    return out


if __name__ == '__main__':
    run_experiment(get_parser().parse_args())
