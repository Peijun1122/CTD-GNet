"""Build the window-level feature files used by every experiment (Sec. 4.1).

    python preprocess.py --dataset seed  --raw_root /path/to/raw --save_raw
    python preprocess.py --dataset seed  --raw_root /path/to/raw --verify
    python preprocess.py --dataset seed4 --raw_root /path/to/raw --save_raw

Input: the SEED and SEED-IV downloads of BCMI (https://bcmi.sjtu.edu.cn/home/seed/), extracted as distributed
into --raw_root/SEED and --raw_root/SEED-IV (raw_paths lists the sub-folders that are read).

Output (default <repository>/data/processed, change with --out): {seed,seed4}.npz with one row per 4-s
non-overlapping window, sorted by (subject, session, trial, position), and {seed,seed4}_meta.json.
SEED gives 30312 windows (12 subjects with eye movements), SEED-IV 37575 windows (15 subjects).
DE features are recomputed from the 200 Hz EEG of each window alone (no LDS / moving-average smoothing,
nothing from other windows). Eye-movement features are the official ones, split into trials with the
EEG window counts.
--save_raw additionally writes 4-s EEG segments (128 Hz, float16) per subject to raw_{seed,seed4}/ for
the EEGNet baseline.
--verify (SEED only, after the build) correlates the recomputed DE with the official smoothed DE to check
the subject / session mapping.
"""
import argparse
import json
import os
import pickle
import re

import numpy as np
import scipy.io as sio
from scipy.signal import butter, resample_poly, sosfiltfilt

FS = 200
WIN = 4 * FS
# delta, theta, alpha, beta, gamma. With 0.25-Hz bins, [lo, hi) reproduces the integer-bin bands of
# SEED (1-3, 4-7, 8-13, 14-30, 31-50 Hz) and the bands of SEED-IV (1-4, 4-8, 8-14, 14-31, 31-50 Hz).
BANDS = [(1, 4), (4, 8), (8, 14), (14, 31), (31, 50.01)]

SEED_SUBJECTS = [1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14]       # subjects with eye-tracking data
SEED_TRIAL_LABELS = np.array([1, 0, -1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 0, 1, -1]) + 1
SEED_CLASSES = ['negative', 'neutral', 'positive']
SEED4_TRIAL_LABELS = {
    1: [1, 2, 3, 0, 2, 0, 0, 1, 0, 1, 2, 1, 1, 1, 2, 3, 2, 2, 3, 3, 0, 3, 0, 3],
    2: [2, 1, 3, 0, 0, 2, 0, 2, 3, 3, 2, 3, 2, 0, 1, 1, 2, 1, 0, 3, 0, 1, 3, 1],
    3: [1, 2, 2, 1, 3, 3, 3, 1, 1, 2, 1, 0, 2, 3, 3, 0, 2, 3, 0, 0, 2, 0, 1, 0],
}
SEED4_CLASSES = ['neutral', 'sad', 'fear', 'happy']

RAW_FS = 128
RAW_LEN = 4 * RAW_FS

ROOT = os.path.dirname(os.path.abspath(__file__))           # repository root


def window_de(x):
    """x: (62, T) EEG of one trial -> (T // 800, 62, 5) differential entropy of each 4-s window.

    The band power of each window is estimated from its own Hann-windowed spectrum (Parseval), which
    equals the variance of the band-passed signal; DE = 0.5 * log(2*pi*e*variance)."""
    n = x.shape[1] // WIN
    seg = x[:, :n * WIN].reshape(x.shape[0], n, WIN).transpose(1, 0, 2).astype(np.float64)
    seg = seg - seg.mean(-1, keepdims=True)
    w = np.hanning(WIN)
    power = np.abs(np.fft.rfft(seg * w, axis=-1)) ** 2
    freqs = np.fft.rfftfreq(WIN, 1.0 / FS)
    out = np.empty((n, x.shape[0], len(BANDS)), dtype=np.float32)
    for b, (lo, hi) in enumerate(BANDS):
        m = (freqs >= lo) & (freqs < hi)
        var = 2.0 * power[..., m].sum(-1) / (WIN * (w ** 2).sum())
        out[..., b] = 0.5 * np.log(2 * np.pi * np.e * np.maximum(var, 1e-20))
    return out


_RAW_SOS = butter(4, [1, 50], btype='band', fs=FS, output='sos')


def window_raw(x):
    """x: (62, T) -> (T // 800, 62, 512) band-passed (1-50 Hz), resampled to 128 Hz, demeaned, float16."""
    n = x.shape[1] // WIN
    xf = sosfiltfilt(_RAW_SOS, x.astype(np.float64), axis=1)
    seg = xf[:, :n * WIN].reshape(x.shape[0], n, WIN).transpose(1, 0, 2)
    seg = resample_poly(seg, RAW_FS, FS, axis=-1)
    seg = seg - seg.mean(-1, keepdims=True)
    return np.clip(seg, -65504, 65504).astype(np.float16)     # a few artifact samples exceed float16


def raw_paths(raw_root):
    """Input folders: the BCMI downloads extracted as distributed into raw_root/SEED and raw_root/SEED-IV.

        SEED/SEED/Preprocessed_EEG/<subject>_<yyyymmdd>.mat                          SEED EEG (200 Hz)
        SEED/SEED_Multimodal/Chinese/04-Eye-tracking-feature/eye_tracking_feature/<subject>_<session>
                                                                                      SEED eye features
        SEED/SEED_Multimodal/Chinese/02-EEG-DE-feature/eeg_used_4s/<subject>_<session>.npz
                                                                       official SEED DE (--verify only)
        SEED-IV/eeg_raw_data/<session>/<subject>_<yyyymmdd>.mat                       SEED-IV EEG (200 Hz)
        SEED-IV/eye_feature_smooth/<session>/<subject>_<yyyymmdd>.mat                 SEED-IV eye features"""
    j = os.path.join
    mm = j(raw_root, 'SEED', 'SEED_Multimodal', 'Chinese')
    return dict(seed_eeg=j(raw_root, 'SEED', 'SEED', 'Preprocessed_EEG'),
                seed_eye=j(mm, '04-Eye-tracking-feature', 'eye_tracking_feature'),
                seed_de_official=j(mm, '02-EEG-DE-feature', 'eeg_used_4s'),
                seed4_eeg=j(raw_root, 'SEED-IV', 'eeg_raw_data'),
                seed4_eye=j(raw_root, 'SEED-IV', 'eye_feature_smooth'))


def eeg_trials(mat_path):
    """Return {trial_number: (62, T) array} from a SEED / SEED-IV EEG .mat file."""
    m = sio.loadmat(mat_path)
    out = {}
    for k, v in m.items():
        g = re.fullmatch(r'.+_eeg(\d+)', k)
        if g:
            out[int(g.group(1))] = v
    return dict(sorted(out.items()))


# ----------------------------------------------------------------------------------------------
def seed_session_list(raw_root):
    pre, eye_dir = raw_paths(raw_root)['seed_eeg'], raw_paths(raw_root)['seed_eye']
    sessions = []
    for s in SEED_SUBJECTS:
        files = sorted(f for f in os.listdir(pre) if re.fullmatch(rf'{s}_\d{{8}}\.mat', f))  # by date
        assert len(files) == 3, f'SEED subject {s}: expected 3 sessions, found {files}'
        for sess, f in enumerate(files, 1):
            sessions.append((s, sess, os.path.join(pre, f), os.path.join(eye_dir, f'{s}_{sess}')))
    return sessions


def load_seed_session(eeg_path, eye_path, save_raw):
    trials = eeg_trials(eeg_path)
    assert list(trials) == list(range(1, 16)), eeg_path
    with open(eye_path, 'rb') as fh:
        e = pickle.load(fh)
    eye_all = np.concatenate([e['train_data_eye'], e['test_data_eye']]).astype(np.float32)
    de, raw, counts = [], [], []
    for t, x in trials.items():
        de.append(window_de(x))
        counts.append(len(de[-1]))
        if save_raw:
            raw.append(window_raw(x))
    assert sum(counts) == len(eye_all), f'{eye_path}: {sum(counts)} EEG windows vs {len(eye_all)} eye rows'
    bounds = np.cumsum([0] + counts)
    eye = [eye_all[bounds[i]:bounds[i + 1]] for i in range(15)]
    labels = [np.full(c, SEED_TRIAL_LABELS[i]) for i, c in enumerate(counts)]
    return de, eye, labels, raw


def seed4_session_list(raw_root):
    p = raw_paths(raw_root)
    sessions = []
    for sess in (1, 2, 3):
        d = os.path.join(p['seed4_eeg'], str(sess))
        for f in os.listdir(d):
            if re.fullmatch(r'\d+_\d{8}\.mat', f):
                s = int(f.split('_')[0])
                sessions.append((s, sess, os.path.join(d, f), os.path.join(p['seed4_eye'], str(sess), f)))
    sessions.sort(key=lambda r: (r[0], r[1]))
    assert len(sessions) == 45, f'SEED-IV: expected 45 session files, found {len(sessions)}'
    return sessions


def load_seed4_session(eeg_path, eye_path, sess, save_raw):
    trials = eeg_trials(eeg_path)
    assert list(trials) == list(range(1, 25)), eeg_path
    em = sio.loadmat(eye_path)
    de, eye, labels, raw = [], [], [], []
    for t, x in trials.items():
        d = window_de(x)
        e = em[f'eye_{t}'].T.astype(np.float32)
        n = min(len(d), len(e))
        if len(d) != len(e):
            print(f'  [warn] {os.path.basename(eeg_path)} s{sess} trial {t}: {len(d)} EEG vs {len(e)} eye windows,'
                  f' keeping {n}')
        de.append(d[:n])
        eye.append(e[:n])
        labels.append(np.full(n, SEED4_TRIAL_LABELS[sess][t - 1]))
        if save_raw:
            raw.append(window_raw(x)[:n])
    return de, eye, labels, raw


# ----------------------------------------------------------------------------------------------
def build(dataset, raw_root, out_dir, save_raw):
    os.makedirs(out_dir, exist_ok=True)
    sessions = seed_session_list(raw_root) if dataset == 'seed' else seed4_session_list(raw_root)
    raw_dir = os.path.join(out_dir, f'raw_{dataset}')
    if save_raw:
        os.makedirs(raw_dir, exist_ok=True)
    cols = {k: [] for k in ['de', 'eye', 'label', 'subject', 'session', 'trial', 'pos']}
    raw_buf, cur_subject = [], None

    def flush_raw():
        if save_raw and raw_buf:
            np.save(os.path.join(raw_dir, f'sub{cur_subject:02d}.npy'), np.concatenate(raw_buf))
        raw_buf.clear()

    for s, sess, eeg_path, eye_path in sessions:
        if s != cur_subject:
            flush_raw()
            cur_subject = s
        print(f'[{dataset}] subject {s:2d} session {sess}: {os.path.basename(eeg_path)}', flush=True)
        if dataset == 'seed':
            de, eye, labels, raw = load_seed_session(eeg_path, eye_path, save_raw)
        else:
            de, eye, labels, raw = load_seed4_session(eeg_path, eye_path, sess, save_raw)
        for t, (d, e, y) in enumerate(zip(de, eye, labels), 1):
            n = len(d)
            cols['de'].append(d)
            cols['eye'].append(e)
            cols['label'].append(y)
            cols['subject'].append(np.full(n, s))
            cols['session'].append(np.full(n, sess))
            cols['trial'].append(np.full(n, t))
            cols['pos'].append(np.arange(n))
        raw_buf.extend(raw)
    flush_raw()

    arr = {k: np.concatenate(v) for k, v in cols.items()}
    eye = arr['eye']
    eye_valid = np.isfinite(eye).all(1) & (np.abs(np.nan_to_num(eye)).sum(1) > 0)
    arr['eye'] = np.nan_to_num(eye, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    arr['eye_valid'] = eye_valid
    for k, dt in [('label', np.int64), ('subject', np.int16), ('session', np.int8), ('trial', np.int16),
                  ('pos', np.int16)]:
        arr[k] = arr[k].astype(dt)
    arr['de'] = arr['de'].astype(np.float32)
    path = os.path.join(out_dir, f'{dataset}.npz')
    np.savez_compressed(path, **arr)

    classes = SEED_CLASSES if dataset == 'seed' else SEED4_CLASSES
    meta = dict(dataset=dataset, n_windows=int(len(arr['label'])), d_e=int(eye.shape[1]),
                classes=classes, bands_hz=BANDS, fs=FS, window_s=4, raw_saved=save_raw, raw_fs=RAW_FS,
                subjects=sorted(set(arr['subject'].tolist())),
                windows_per_subject={int(s): int((arr['subject'] == s).sum()) for s in np.unique(arr['subject'])},
                class_counts=np.bincount(arr['label']).tolist(), invalid_eye_windows=int((~eye_valid).sum()))
    with open(os.path.join(out_dir, f'{dataset}_meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps({k: meta[k] for k in ['n_windows', 'd_e', 'class_counts', 'invalid_eye_windows',
                                           'windows_per_subject']}, indent=1))
    print('saved', path)


def verify_seed_mapping(raw_root, out_dir):
    """Correlate the recomputed DE with the smoothed official 4-s DE of the multimodal release.
    The diagonal (same session) must dominate; it checks the subject and session mapping."""
    proc = np.load(os.path.join(out_dir, 'seed.npz'))
    mm = raw_paths(raw_root)['seed_de_official']
    bands = ['delta', 'theta', 'alpha', 'beta', 'gamma']

    def official(s, sess):
        d = np.load(os.path.join(mm, f'{s}_{sess}.npz'), allow_pickle=True)
        tr, te = pickle.loads(d['train_data'].item()), pickle.loads(d['test_data'].item())
        return np.concatenate([np.stack([tr[b] for b in bands], -1), np.stack([te[b] for b in bands], -1)])

    def smooth(x, k=9):
        ker = np.ones(k) / k
        return np.apply_along_axis(lambda v: np.convolve(v, ker, mode='same'), 0, x)

    ok = True
    for s in SEED_SUBJECTS:
        r = np.zeros((3, 3))
        for a in (1, 2, 3):
            ours = smooth(proc['de'][(proc['subject'] == s) & (proc['session'] == a)].reshape(-1, 310))
            for b in (1, 2, 3):
                off = official(s, b).reshape(-1, 310)
                n = min(len(ours), len(off))
                oz = (ours[:n] - ours[:n].mean(0)) / (ours[:n].std(0) + 1e-9)
                fz = (off[:n] - off[:n].mean(0)) / (off[:n].std(0) + 1e-9)
                r[a - 1, b - 1] = (oz * fz).mean()
        good = all(r[i, i] == r[i].max() for i in range(3))
        ok &= good
        print(f'subject {s:2d} {"OK " if good else "BAD"} temporal r (rows: ours, cols: official)\n', np.round(r, 2))
    print('mapping check passed' if ok else 'MAPPING CHECK FAILED')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['seed', 'seed4'], required=True)
    ap.add_argument('--raw_root', required=True,
                    help='folder with SEED/ and SEED-IV/ as distributed by BCMI (see raw_paths)')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'processed'),
                    help='output folder (default: <repository>/data/processed)')
    ap.add_argument('--save_raw', action='store_true', help='also save 4-s raw EEG segments for EEGNet')
    ap.add_argument('--verify', action='store_true', help='SEED only: check the session mapping and stop')
    a = ap.parse_args()
    if a.verify:
        verify_seed_mapping(a.raw_root, a.out)
    else:
        build(a.dataset, a.raw_root, a.out, a.save_raw)
