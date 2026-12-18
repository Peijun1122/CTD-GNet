"""Processed SEED / SEED-IV windows, LOSO folds, calibration, standardization and GPU-resident batches.

Reads data/processed/{seed,seed4}.npz written by preprocess.py. All windows of a dataset fit on the GPU
(SEED: ~30k x 62 x 5), so batches are gathered by index instead of going through a DataLoader. History
windows are gathered from the same tensors through a (n_windows, K) index, so masking or corrupting eye
features of a window also affects every history that contains it.

Usage (library module, used by train_loso.py, train_baselines.py, evaluate_robustness.py, analyze_graphs.py,
review_report.py):
    from dataset.seed_dataset import FoldData, load_processed, loso_folds
    data = load_processed('data/processed', 'seed4')
    split = loso_folds(data.subjects)[0]
    fd = FoldData(data, split, 'cuda', K=5)
"""
import functools
import os

import numpy as np
import torch


def group_standardize(x, groups, valid=None):
    """Standardize the rows of each group with that group's mean and std (over its valid rows)."""
    x = np.asarray(x, dtype=np.float32).copy()
    for g in np.unique(groups):
        rows = groups == g
        ref = rows & valid if valid is not None else rows
        if not ref.any():
            continue
        mu, sd = x[ref].mean(0), x[ref].std(0) + 1e-6
        x[rows] = (x[rows] - mu) / sd
    return x


class ProcessedData:
    """All windows of a dataset: window-level DE features as computed by preprocess.py and the official
    eye-movement features, with the session-wise calibration of the paper (Sec. 4.1): every feature is
    standardized with the mean and std of its recording session, computed over the unlabelled windows of the
    session (eye features over the windows with valid eye data). FoldData standardizes with the statistics of the
    training subjects afterwards (close to identity here)."""

    def __init__(self, processed_dir, dataset):
        z = np.load(os.path.join(processed_dir, f'{dataset}.npz'))
        self.name = dataset
        self.de = z['de']                       # (M, 62, 5)
        self.eye = z['eye']                     # (M, d_e)
        self.eye_valid = z['eye_valid']
        self.y = z['label']
        self.subject = z['subject'].astype(np.int64)
        self.session = z['session'].astype(np.int64)
        self.trial = z['trial'].astype(np.int64)
        self.pos = z['pos'].astype(np.int64)
        self.subjects = sorted(np.unique(self.subject).tolist())
        self.n_classes = int(self.y.max()) + 1
        self.d_e = self.eye.shape[1]
        sess = self.subject * 10 + self.session                 # one group per recording session
        self.de = group_standardize(self.de, sess)
        self.eye = group_standardize(self.eye, sess, valid=self.eye_valid)
        self.raw_dir = os.path.join(processed_dir, f'raw_{dataset}')
        key = (self.subject, self.session, self.trial, self.pos)
        assert np.all(np.lexsort(key[::-1]) == np.arange(len(self.y))), 'rows must be sorted'

    def history_index(self, K):
        """(M, K) row indices of windows t-K..t-1 of the same trial; the first window pads the start."""
        rows = np.arange(len(self.y))
        return np.stack([rows - np.minimum(k, self.pos) for k in range(K, 0, -1)], axis=1)

    def load_raw(self):
        """(M, 62, 512) float16 raw segments in global row order (needs preprocess.py --save_raw)."""
        parts = []
        for s in self.subjects:
            f = os.path.join(self.raw_dir, f'sub{s:02d}.npy')
            if not os.path.exists(f):
                raise FileNotFoundError(f'{f} not found: run python preprocess.py --dataset {self.name} '
                                        f'--raw_root /path/to/raw --save_raw')
            parts.append(np.load(f, mmap_mode='r'))
            assert len(parts[-1]) == (self.subject == s).sum(), f
        return np.concatenate(parts)


@functools.lru_cache(maxsize=4)
def load_processed(processed_dir, dataset):
    """Cached ProcessedData (read-only; FoldData makes its own normalized copies)."""
    return ProcessedData(processed_dir, dataset)


def loso_folds(subjects, n_val=2):
    """Leave-one-subject-out; two validation subjects drawn from the training subjects with a fixed seed per fold."""
    folds = []
    for f, test in enumerate(subjects):
        rest = [s for s in subjects if s != test]
        rng = np.random.RandomState(1000 + f)
        val = sorted(rng.choice(rest, n_val, replace=False).tolist())
        folds.append(dict(fold=f, test=test, val=val, train=[s for s in rest if s not in val]))
    return folds


def clip_ids(data):
    """Identity of the film clip of every window. SEED presents the same 15 clips, in the same order, in each
    of its three sessions, so the clip is the trial index; SEED-IV presents a new set of 24 clips per session."""
    if data.name == 'seed':
        return data.trial.copy()
    return data.session * 100 + data.trial


def stimulus_holdout(data, fold):
    """Boolean mask (all rows of all subjects) of the film clips held out in `fold` for the stimulus control
    (unseen film clips, Table 5; option --clip_out of train_loso.py and train_baselines.py).

    Every subject watches the same clips and each clip carries one emotion, so a classifier can score well by
    recognising the stimulus instead of the emotion. In the control, one clip per emotion (per session on
    SEED-IV, where every session has its own clips) is removed from the training and validation subjects and
    the test subject is evaluated on these clips only; the clip identity is then uninformative about the label.
    The held-out clip rotates with the fold, so different folds hold out different clips."""
    cid = clip_ids(data)
    groups = [np.ones(len(cid), dtype=bool)] if data.name == 'seed' else [data.session == s
                                                                          for s in np.unique(data.session)]
    held = []
    for g in groups:
        for c in np.unique(data.y[g]):
            clips = np.unique(cid[g & (data.y == c)])
            held.append(clips[fold % len(clips)])
    return np.isin(cid, held)


class FoldData:
    """Standardized tensors of one fold on `device` (statistics from the training subjects only).
    holdout: boolean row mask of the stimulus control (stimulus_holdout); these rows are removed from the
    training and validation subjects, and the test subject keeps only them."""

    def __init__(self, data, split, device, K=0, need_raw=False, raw_on_device=True, holdout=None):
        self.data, self.split, self.device, self.K = data, split, device, K
        sub = data.subject
        masks = {k: np.isin(sub, split[k] if k != 'test' else [split['test']]) for k in ['train', 'val', 'test']}
        if holdout is not None:
            holdout = np.asarray(holdout, dtype=bool)
            masks = dict(train=masks['train'] & ~holdout, val=masks['val'] & ~holdout,
                         test=masks['test'] & holdout)
        tr = masks['train']
        mu_g, sd_g = data.de[tr].mean(0), data.de[tr].std(0) + 1e-6
        ev = tr & data.eye_valid
        mu_e, sd_e = data.eye[ev].mean(0), data.eye[ev].std(0) + 1e-6
        de = (data.de - mu_g) / sd_g
        eye = (data.eye - mu_e) / sd_e
        eye[~data.eye_valid] = 0.0              # invalid eye data -> training mean
        t = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)
        self.de, self.eye, self.y = t(de), t(eye), t(data.y, torch.long)
        self.missing = t(~data.eye_valid, torch.bool)     # 1 - m_t
        self.idx = {k: t(np.where(m)[0], torch.long) for k, m in masks.items()}
        self.hist = t(data.history_index(K), torch.long) if K > 0 else None
        self.raw = None
        if need_raw:
            raw = data.load_raw()
            sub_rows = np.where(tr)[0]
            pick = np.random.RandomState(0).choice(sub_rows, min(2000, len(sub_rows)), replace=False)
            x = np.asarray(raw[np.sort(pick)], dtype=np.float32).transpose(1, 0, 2).reshape(raw.shape[1], -1)
            # robust per-channel scale (MAD): a few recordings contain artifacts of several mV
            scale = 1.4826 * np.median(np.abs(x - np.median(x, 1, keepdims=True)), 1) + 1e-6
            self.raw_scale = t(scale)[None, :, None]
            self.raw = torch.as_tensor(np.asarray(raw), device=device if raw_on_device else 'cpu')

    def batch(self, idx, eye=None, need_hist=True, missing=None):
        eye = self.eye if eye is None else eye
        missing = self.missing if missing is None else missing
        b = dict(de=self.de[idx], eye=eye[idx], y=self.y[idx], idx=idx, eye_missing=missing[idx])
        if need_hist and self.hist is not None:
            h = self.hist[idx]
            b['de_hist'], b['eye_hist'] = self.de[h], eye[h]
        if self.raw is not None:
            r = self.raw[idx.to(self.raw.device)].to(self.device, non_blocking=True)
            b['raw'] = (r.float() / self.raw_scale).clamp_(-10, 10)
        return b

    def batches(self, split, bs, shuffle=False, generator=None):
        idx = self.idx[split]
        if shuffle:
            idx = idx[torch.randperm(len(idx), generator=generator).to(idx.device)]
        for i in range(0, len(idx), bs):
            yield idx[i:i + bs]

    # ---- test-time corruption of the eye-movement features (Sec. 4.4, Fig. 8, Table 7) ----
    def eye_missing(self, rows):
        """Eye tensor and missing flags with the eye features of `rows` replaced by the training mean."""
        e, m = self.eye.clone(), self.missing.clone()
        e[rows] = 0.0
        m[rows] = True
        return e, m

    def eye_noisy(self, rows, sigma, generator):
        e = self.eye.clone()
        noise = torch.randn(len(rows), e.shape[1], generator=generator).to(e.device)
        e[rows] = e[rows] + sigma * noise
        return e
