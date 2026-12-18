"""Analysis of the learned graphs (Sec. 4.5) and of the accuracy along the trial (Fig. 6).

    python analyze_graphs.py --dataset seed                    # checkpoints of the tags final and final_nodistill
    python analyze_graphs.py --dataset seed4
    python analyze_graphs.py --dataset seed4 --regions_only    # Table 9 from an existing graphs_final.npz

For every test window of every fold it computes the teacher graph A_T, the distilled student graph A_S, the
graph of the student trained without distillation (checkpoints of --nodistill_tag), the eye-movement attribution
dA = A_T - A_T(x_e = 0), where the eye features of the test windows are set to their calibrated mean of zero in
every route of the teacher, and the band-wise topology sensitivity I_{b,i} (Eq. 20). It reports the mean
row-wise KL(A_T || A_S) and the Jaccard overlap of the 10% strongest edges (Table 8), the test accuracy against
the position of the window in the trial (Fig. 6), and the change of the attention that the electrodes of each
scalp region receive through the eye movements, (100 / N) sum_i sum_{j in R} dA_ij with N = 62 (Table 9).
Needs the checkpoints of checkpoints/<dataset>/ctd/<tag> and ctd/<nodistill_tag> of train_loso.py (a missing
one is an error); --regions_only reads only results/<dataset>/graphs_<tag>.npz.
Outputs in results/<dataset>/: graphs_<tag>.npz (per-emotion means of A_T, A_S, A_S0, dA and I; Figs. 9-11),
graphs_<tag>_stats.json (Table 8), graphs_<tag>_position.csv (Fig. 6) and graphs_<tag>_regions.csv (Table 9).
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset.electrodes import CHANNELS                         # noqa: E402
from dataset.seed_dataset import FoldData, ProcessedData       # noqa: E402
from evaluate_robustness import load_ctd                        # noqa: E402
from preprocess import SEED4_CLASSES, SEED_CLASSES              # noqa: E402
from train_loso import history_len                              # noqa: E402
from utils.common import CKPTS, PROCESSED, RESULTS, get_device  # noqa: E402

CLASSES = {'seed': SEED_CLASSES, 'seed4': SEED4_CLASSES}        # class names in label order
REGIONS = ['frontal', 'central', 'temporal', 'parietal', 'occipital']
POS_BIN = 5                                                     # windows per bin of the position analysis (20 s)


def row_kl(a, b, eps=1e-12):
    return (a * (torch.log(a + eps) - torch.log(b + eps))).sum(-1).mean(-1)           # per window


def top_jaccard(a, b, frac=0.1):
    n = a.shape[-1]
    off = ~torch.eye(n, dtype=torch.bool, device=a.device)
    fa, fb = a[:, off], b[:, off]
    k = int(round(frac * fa.shape[1]))
    ma = torch.zeros_like(fa, dtype=torch.bool).scatter_(1, fa.topk(k, 1).indices, True)
    mb = torch.zeros_like(fb, dtype=torch.bool).scatter_(1, fb.topk(k, 1).indices, True)
    return (ma & mb).sum(1).float() / (ma | mb).sum(1).float()


def scalp_region(channel):
    """Scalp region of an electrode name (Table 9). Temporal: FT7, FT8, T7, T8, TP7, TP8; frontal: FP*, AF*, F
    followed by a digit or Z; central: FC*, C followed by a digit or Z; parietal: CP*, P followed by a digit or Z;
    occipital: all others (PO*, O*, CB*)."""
    c = channel.upper()
    if c in ('FT7', 'FT8', 'T7', 'T8', 'TP7', 'TP8'):
        return 'temporal'
    if c.startswith(('FP', 'AF')) or re.match('F[0-9Z]', c):
        return 'frontal'
    if c.startswith('FC') or re.match('C[0-9Z]', c):
        return 'central'
    if c.startswith('CP') or re.match('P[0-9Z]', c):
        return 'parietal'
    return 'occipital'


def region_attribution(dA):
    """(n_classes, len(REGIONS)) change of the attention that the electrodes of each region receive through the
    eye movements, in points: (100 / N) sum_i sum_{j in R} dA[c, i, j]. Nodes follow the order of
    dataset.electrodes.CHANNELS, the channel order of the recordings. Each row of A_T sums to one, so every row of
    the result sums to zero."""
    dA = np.asarray(dA, dtype=np.float64)
    n = dA.shape[-1]
    assert dA.shape[1:] == (len(CHANNELS), len(CHANNELS)), dA.shape
    region = np.array([scalp_region(c) for c in CHANNELS])
    return np.stack([100 * dA[:, :, region == r].sum((1, 2)) / n for r in REGIONS], 1)


def write_regions(dataset, tag, dA):
    """results/<dataset>/graphs_<tag>_regions.csv (Table 9): one row per class (label index and name), in the
    alphabetical order of the class names used by Table 9."""
    vals = region_attribution(dA)
    names = CLASSES[dataset]
    assert len(vals) == len(names), (vals.shape, names)
    order = sorted(range(len(names)), key=lambda c: names[c])
    out = os.path.join(RESULTS, dataset, f'graphs_{tag}_regions.csv')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as fh:
        fh.write('class_index,class_name,' + ','.join(REGIONS) + '\n')
        for c in order:
            fh.write(f'{c},{names[c]},' + ','.join(f'{v:.4f}' for v in vals[c]) + '\n')
    print(f'\nchange of the attention received by each scalp region through the eye movements (points), {dataset}')
    print(f"  {'class':<10}" + ''.join(f'{r:>10}' for r in REGIONS))
    for c in order:
        print(f'  {names[c]:<10}' + ''.join(f'{v:10.2f}' for v in vals[c]))
    print('saved', out)


@torch.no_grad()
def analyse(args):
    device = get_device(args.device)
    d_main = os.path.join(CKPTS, args.dataset, 'ctd', args.tag)
    d_nod = os.path.join(CKPTS, args.dataset, 'ctd', args.nodistill_tag)
    files = sorted(f for f in os.listdir(d_main) if f.endswith('.pt'))
    data, C = None, None
    acc = {}                               # running sums per class
    stats = dict(kl_distilled=[], kl_nodistill=[], jac_distilled=[], jac_nodistill=[])
    pos_bins = np.arange(0, 70, POS_BIN)               # accuracy vs window position in the trial (Fig. 6)
    pos_hits = {k: np.zeros(len(pos_bins)) for k in ('teacher', 'student', 'student_nodistill')}
    pos_n = np.zeros(len(pos_bins))
    for f in files:
        model, ck = load_ctd(os.path.join(d_main, f), device)
        p_nod = os.path.join(d_nod, f)
        if not os.path.exists(p_nod):          # Table 8 and Fig. 6 compare with the student without distillation
            raise FileNotFoundError(f'missing checkpoint {p_nod} (tag {args.nodistill_tag})')
        model0 = load_ctd(p_nod, device)[0]
        cfg = ck['config']
        if data is None:
            data = ProcessedData(args.processed, args.dataset)
            C = data.n_classes
            n = 62
            for k in ['A_T', 'A_S', 'A_S0', 'dA']:
                acc[k] = torch.zeros(C, n, n, device=device)
            acc['I'] = torch.zeros(C, 5, n, device=device)
            acc['count'] = torch.zeros(C, device=device)
        fd = FoldData(data, ck['split'], device, K=history_len(cfg, model))
        eye0 = fd.eye.clone()
        eye0[fd.idx['test']] = 0.0
        de_full = fd.de
        de_band = []                         # band b of all electrodes (current and history) -> calibrated mean
        for band in range(5):
            d = de_full.clone()
            d[..., band] = 0.0
            de_band.append(d)
        per = {k: [] for k in stats}
        for idx in fd.batches('test', 512):
            b = fd.batch(idx, need_hist=fd.hist is not None)
            y = b['y']
            out_t, out_s = model.teacher(b), model.student(b)
            at, as_ = out_t['A'], out_s['A']
            bins = np.minimum(data.pos[idx.cpu().numpy()] // POS_BIN, len(pos_bins) - 1)
            np.add.at(pos_n, bins, 1)
            for k, o in [('teacher', out_t), ('student', out_s), ('student_nodistill', model0.student(b))]:
                np.add.at(pos_hits[k], bins, (o['logits'].argmax(1) == y).cpu().numpy())
            at0 = model.teacher(fd.batch(idx, eye=eye0, need_hist=fd.hist is not None))['A']
            oh = torch.nn.functional.one_hot(y, C).float()
            acc['A_T'] += torch.einsum('bc,bij->cij', oh, at)
            acc['A_S'] += torch.einsum('bc,bij->cij', oh, as_)
            acc['dA'] += torch.einsum('bc,bij->cij', oh, at - at0)
            acc['count'] += oh.sum(0)
            per['kl_distilled'].append(row_kl(at, as_))
            per['jac_distilled'].append(top_jaccard(at, as_))
            as0 = model0.student(b)['A']
            acc['A_S0'] += torch.einsum('bc,bij->cij', oh, as0)
            per['kl_nodistill'].append(row_kl(at, as0))
            per['jac_nodistill'].append(top_jaccard(at, as0))
            for band in range(5):
                fd.de = de_band[band]
                atb = model.teacher(fd.batch(idx, need_hist=fd.hist is not None))['A']
                fd.de = de_full
                acc['I'][:, band] += torch.einsum('bc,bi->ci', oh, (at - atb).abs().sum(-1))
        for k, v in per.items():
            if v:
                stats[k].append(float(torch.cat(v).mean()))
        print(f"{f}: KL(A_T||A_S) {stats['kl_distilled'][-1]:.4f}  Jaccard {stats['jac_distilled'][-1]:.3f}"
              f" | no-distill KL {stats['kl_nodistill'][-1]:.4f} Jaccard {stats['jac_nodistill'][-1]:.3f}",
              flush=True)
    cnt = acc.pop('count').clamp_min(1)
    means = {k: (v / cnt.view(-1, *[1] * (v.dim() - 1))).cpu().numpy() for k, v in acc.items()}
    summary = {k: (float(np.mean(v)), float(np.std(v)), len(v)) for k, v in stats.items() if v}
    out = os.path.join(RESULTS, args.dataset, f'graphs_{args.tag}.npz')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, **means)
    with open(out.replace('.npz', '_stats.json'), 'w') as fh:
        json.dump(summary, fh, indent=1)
    with open(out.replace('.npz', '_position.csv'), 'w') as fh:
        fh.write('pos_start_window,pos_start_s,n,' + ','.join(pos_hits) + '\n')
        for i, p in enumerate(pos_bins):
            if pos_n[i]:
                fh.write(f'{p},{4 * p},{int(pos_n[i])},' +
                         ','.join(f'{pos_hits[k][i] / pos_n[i]:.4f}' for k in pos_hits) + '\n')
    print('mean over folds (mean, std, n):', json.dumps(summary, indent=1))
    print('saved', out)
    write_regions(args.dataset, args.tag, means['dA'])
    return means


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', choices=['seed', 'seed4'], required=True)
    ap.add_argument('--tag', default='final', help='CTD-GNet tag of the analysed checkpoints')
    ap.add_argument('--nodistill_tag', default='final_nodistill',
                    help='tag of the student trained without distillation')
    ap.add_argument('--processed', default=PROCESSED)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--regions_only', action='store_true',
                    help='write graphs_<tag>_regions.csv (Table 9) from an existing graphs_<tag>.npz')
    a = ap.parse_args()
    if a.regions_only:
        with np.load(os.path.join(RESULTS, a.dataset, f'graphs_{a.tag}.npz')) as g:
            write_regions(a.dataset, a.tag, g['dA'])
    else:
        analyse(a)
