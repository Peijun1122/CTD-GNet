r"""Parameters, FLOPs and latency per window at batch size one (Table 4, Sec. 4.2).

    TEACHER="--node_path gated --eye_branch --aux_w 0.5 --mixup 0.4 --ema 0.995 --ctx_readout --eye_pool"
    python efficiency.py --dataset seed4 --K 5 --ctd_args="$TEACHER --variant gru --no_stopgrad" \
        --out efficiency_final.csv

--ctd_args takes train_loso.py options of the CTD-GNet model (above: the final configuration, as launch.py
passes it); write it as --ctd_args="..." because the value starts with --. No data or checkpoints are needed:
the models are built with random weights; only data/processed/<dataset>_meta.json is read for the input sizes.
FLOPs are counted by torch.utils.flop_counter (one multiply-add = 2 FLOPs); LSTM and GRU layers are counted
analytically. CPU latency uses one thread; GPU latency is added when CUDA is available. Latency depends on the
hardware: Table 4 reports SEED-IV with K = 5, measured on one core of an Intel Xeon Gold 6430 CPU and on an
NVIDIA RTX 4090 GPU. The row 'CTD-GNet student (vec_E)' is the student of Table 4; vec_E names the input
vec(E^S) of its prompt network phi_s (Sec. 3.3).
Output: results/<dataset>/<--out> (default efficiency.csv); Table 4 is efficiency_final.csv, written by launch.py.
"""
import argparse
import csv
import json
import os
import platform
import sys
import time

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_baselines import build_baseline                 # noqa: E402
from train_loso import build_model, get_parser             # noqa: E402
from utils.common import PROCESSED, RESULTS, count_params  # noqa: E402


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, b):
        return self.m(b)['logits']


def dummy_batch(d_e, K, device):
    b = dict(de=torch.randn(1, 62, 5), eye=torch.randn(1, d_e), raw=torch.randn(1, 62, 512),
             eye_missing=torch.zeros(1, dtype=torch.bool), y=torch.zeros(1, dtype=torch.long))
    if K:
        b['de_hist'], b['eye_hist'] = torch.randn(1, K, 62, 5), torch.randn(1, K, d_e)
    return {k: v.to(device) for k, v in b.items()}


RNN_GATES = {torch.nn.LSTM: 4, torch.nn.GRU: 3}


def rnn_flops(m, x):
    """2 * gates * h * (input + h) per step, layer and direction (matrix products only)."""
    steps, dirs, d_in, f = x.shape[0] * x.shape[1], 2 if m.bidirectional else 1, m.input_size, 0
    for _ in range(m.num_layers):
        f += dirs * steps * 2 * RNN_GATES[type(m)] * m.hidden_size * (d_in + m.hidden_size)
        d_in = m.hidden_size * dirs
    return f


def flops(model, b):
    """FLOPs of one forward pass. The flop counter may not see the fused LSTM / GRU kernels, so whatever it
    attributes to a recurrent layer is replaced by the analytic count of that layer."""
    rnns = []
    hooks = [m.register_forward_hook(lambda m, i, o: rnns.append((m, i[0].detach())))
             for m in model.modules() if type(m) in RNN_GATES]
    with FlopCounterMode(display=False) as fc:
        model(b)
    for h in hooks:
        h.remove()
    total = fc.get_total_flops()
    for m, x in rnns:
        with FlopCounterMode(display=False) as fr:
            m(x)
        total += rnn_flops(m, x) - fr.get_total_flops()
    return total


@torch.no_grad()
def latency_ms(model, b, n=500, warmup=50, cuda=False):
    for _ in range(warmup):
        model(b)
    ts = []
    for _ in range(n):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(b)
        if cuda:
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return 1000 * float(np.median(ts))


def main(a):
    if a.K is None:                                   # K selected by search_hparams.py, else the default 5
        from search_hparams import best_so_far
        best, table = best_so_far(a.dataset, 3)
        a.K = best['K'] if table.get(3) else 5
        print('K =', a.K)
    meta = json.load(open(os.path.join(a.processed, f'{a.dataset}_meta.json')))
    d_e = meta['d_e']
    C = len(meta['classes'])
    cfg = vars(get_parser().parse_args(['--dataset', a.dataset, '--K', str(a.K)] + a.ctd_args.split()))
    ctd = build_model(cfg, d_e, C)
    mmin = build_baseline('mmin', d_e, C, {})
    mmin.stage = 'mmin'                                  # inference path with the imagination network
    models = {
        'DGCNN': (build_baseline('dgcnn', d_e, C, {}), 0),
        'RGNN': (build_baseline('rgnn', d_e, C, {}), 0),
        'DCCA': (build_baseline('dcca', d_e, C, {}), 0),
        'Cross-attention': (build_baseline('xattn', d_e, C, {}), 0),
        'TFN': (build_baseline('tfn', d_e, C, {}), 0),
        'LMF': (build_baseline('lmf', d_e, C, {}), 0),
        'MISA': (build_baseline('misa', d_e, C, {}), 0),
        'Bimodal-LSTM': (build_baseline('bimodal_lstm', d_e, C, {}), 5),     # train_baselines.py --K 5
        'MMIN': (mmin, 0),
        'CTD-GNet teacher': (ctd.teacher, a.K if ctd.teacher.needs_history else 0),
        'CTD-GNet student (vec_E)': (build_model(cfg, d_e, C).student, 0),
    }
    torch.set_num_threads(1)
    rows = []
    for name, (m, K) in models.items():
        w = Wrap(m).eval()
        b = dummy_batch(d_e, K, 'cpu')
        row = dict(model=name, params=count_params(m), flops=flops(w, b), cpu_ms=latency_ms(w, b, a.n))
        if torch.cuda.is_available():
            wg = Wrap(m).cuda().eval()
            row['gpu_ms'] = latency_ms(wg, dummy_batch(d_e, K, 'cuda'), a.n, cuda=True)
            m.cpu()
        rows.append(row)
        print(f"{name:>18}: params {row['params']:>9,d}  FLOPs {row['flops'] / 1e6:8.3f} M  CPU {row['cpu_ms']:.3f} ms"
              + (f"  GPU {row['gpu_ms']:.3f} ms" if 'gpu_ms' in row else ''), flush=True)
    t = next(r for r in rows if r['model'] == 'CTD-GNet teacher')
    s = next(r for r in rows if r['model'] == 'CTD-GNet student (vec_E)')
    print(f"student / teacher: params {100 * s['params'] / t['params']:.1f}%  "
          f"FLOPs {100 * s['flops'] / t['flops']:.1f}%  speed-up {t['cpu_ms'] / s['cpu_ms']:.2f}x")
    print('CPU:', platform.processor() or platform.machine(),
          '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')
    out = os.path.join(RESULTS, a.dataset, a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['model', 'params', 'flops', 'cpu_ms', 'gpu_ms'])
        w.writeheader()
        w.writerows(rows)
    print('saved', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', choices=['seed', 'seed4'], required=True)
    ap.add_argument('--K', type=int, default=None, help='default: K selected by search_hparams.py (else 5)')
    ap.add_argument('--n', type=int, default=500, help='timed forward passes')
    ap.add_argument('--processed', default=PROCESSED)
    ap.add_argument('--ctd_args', default='',
                    help="train_loso.py options of the CTD-GNet model, "
                         "e.g. --ctd_args='--node_path gated --eye_branch'")
    ap.add_argument('--out', default='efficiency.csv', help='file name in results/<dataset>/')
    main(ap.parse_args())
