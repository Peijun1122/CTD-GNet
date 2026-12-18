"""Shared paths and helpers: repository layout, seeding, metrics, result and checkpoint file names.

    from utils.common import PROCESSED, RESULTS, result_path

All paths are relative to the repository root:
    data/processed/  preprocessed features (seed.npz, seed4.npz, *_meta.json, optional raw_seed*/; preprocess.py)
    results/         results/<dataset>/<method>/<tag>/foldXX_subYY_seedZ.json (+ .pred.npz) and the summaries
    checkpoints/     checkpoints/<dataset>/<method>/<tag>/foldXX_subYY_seedZ.pt
    logs/            logs of launch.py
"""
import json
import os
import random

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # repository root
PROCESSED = os.path.join(ROOT, 'data', 'processed')       # seed.npz, seed4.npz, raw_seed*/
RESULTS = os.path.join(ROOT, 'results')
CKPTS = os.path.join(ROOT, 'checkpoints')
LOGS = os.path.join(ROOT, 'logs')


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name='auto'):
    if name != 'auto':
        return torch.device(name)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def metrics(y_true, y_pred, n_classes):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return dict(acc=float(accuracy_score(y_true, y_pred)),
                f1=float(f1_score(y_true, y_pred, average='macro', labels=list(range(n_classes)), zero_division=0)),
                f1_per_class=f1_score(y_true, y_pred, average=None, labels=list(range(n_classes)),
                                      zero_division=0).tolist(),
                cm=confusion_matrix(y_true, y_pred, labels=list(range(n_classes))).tolist())


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(obj, fh, indent=1)


def save_pred(json_path, rows, y, probs):
    """Test-window probabilities next to a result JSON (<name>.pred.npz; float16). rows are the global window
    indices of ProcessedData, so the trial and the position of every window can be recovered (review_report.py
    uses them to restrict the regular runs to the held-out clips of the stimulus control)."""
    np.savez_compressed(json_path[:-5] + '.pred.npz', rows=np.asarray(rows, dtype=np.int32),
                        y=np.asarray(y, dtype=np.int8),
                        **{k: np.asarray(v, dtype=np.float16) for k, v in probs.items()})


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


def result_path(dataset, method, tag, fold, test_subject, seed):
    return os.path.join(RESULTS, dataset, method, tag, f'fold{fold:02d}_sub{test_subject:02d}_seed{seed}.json')


def ckpt_path(dataset, method, tag, fold, test_subject, seed):
    return os.path.join(CKPTS, dataset, method, tag, f'fold{fold:02d}_sub{test_subject:02d}_seed{seed}.pt')


def state_copy(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def count_params(module):
    return sum(p.numel() for p in module.parameters())
