"""62-channel layout of SEED / SEED-IV, 3-D electrode positions and the physical prior A^phy (Sec. 3.2, Eq. 8).

Usage (library module, imported by the models, train_loso.py and analyze_graphs.py):
    from dataset.electrodes import CHANNELS, physical_prior
    a_phy = physical_prior()            # (62, 62) prior with the 27 hemispheric pairs
"""
import numpy as np

CHANNELS = [
    'FP1', 'FPZ', 'FP2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'FZ', 'F2', 'F4', 'F6', 'F8',
    'FT7', 'FC5', 'FC3', 'FC1', 'FCZ', 'FC2', 'FC4', 'FC6', 'FT8', 'T7', 'C5', 'C3', 'C1', 'CZ',
    'C2', 'C4', 'C6', 'T8', 'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', 'CP4', 'CP6', 'TP8', 'P7',
    'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO5', 'PO3', 'POZ', 'PO4', 'PO6',
    'PO8', 'CB1', 'O1', 'OZ', 'O2', 'CB2',
]
N_CH = len(CHANNELS)

# Positions in mm from MNE's standard_1005 template (head frame). CB1/CB2 are not part of the
# 10-05 system; they sit below O1/O2 over the cerebellum and are approximated by I1/I2.
POS_MM = np.array([
    (-29.4, 83.9, -7.0), (0.1, 88.2, -1.7), (29.9, 84.9, -7.1), (-33.7, 76.8, 21.2),
    (35.7, 77.7, 22.0), (-70.3, 42.5, -11.4), (-64.5, 48.0, 16.9), (-50.2, 53.1, 42.2),
    (-27.5, 56.9, 60.3), (0.3, 58.5, 66.5), (29.5, 57.6, 59.5), (51.8, 54.3, 40.8),
    (67.9, 49.8, 16.4), (73.0, 44.4, -12.0), (-80.8, 14.1, -11.1), (-77.2, 18.6, 24.5),
    (-60.2, 22.7, 55.5), (-34.1, 26.0, 80.0), (0.4, 27.4, 88.7), (34.8, 26.4, 78.8),
    (62.3, 23.7, 55.6), (79.5, 19.9, 24.4), (81.8, 15.4, -11.3), (-84.2, -16.0, -9.3),
    (-80.3, -13.8, 29.2), (-65.4, -11.6, 64.4), (-36.2, -10.0, 89.8), (0.4, -9.2, 100.2),
    (37.7, -9.6, 88.4), (67.1, -10.9, 63.6), (83.5, -12.8, 29.2), (85.1, -15.0, -9.5),
    (-84.8, -46.0, -7.1), (-79.6, -46.6, 30.9), (-63.6, -47.0, 65.6), (-35.5, -47.3, 91.3),
    (0.4, -47.3, 99.4), (38.4, -47.1, 90.7), (66.6, -46.6, 65.6), (83.3, -46.1, 31.2),
    (85.5, -45.5, -7.1), (-72.4, -73.5, -2.5), (-67.3, -76.3, 28.4), (-53.0, -78.8, 55.9),
    (-28.6, -80.5, 75.4), (0.3, -81.1, 82.6), (31.9, -80.5, 76.7), (55.7, -78.6, 56.6),
    (67.9, -75.9, 28.1), (73.1, -73.1, -2.5), (-54.8, -97.5, 2.8), (-48.4, -99.3, 21.6),
    (-36.5, -100.9, 37.2), (0.2, -102.2, 50.6), (36.8, -100.8, 36.4), (49.8, -99.4, 21.7),
    (55.7, -97.6, 2.7), (-29.8, -114.6, -29.2), (-29.4, -112.4, 8.8), (0.1, -114.9, 14.7),
    (29.8, -112.2, 8.8), (29.7, -114.3, -29.3),
], dtype=np.float64)

# The 27 left-right homologous pairs (set P in Eq. 8).
SYM_PAIRS = [
    ('FP1', 'FP2'), ('AF3', 'AF4'), ('F7', 'F8'), ('F5', 'F6'), ('F3', 'F4'), ('F1', 'F2'),
    ('FT7', 'FT8'), ('FC5', 'FC6'), ('FC3', 'FC4'), ('FC1', 'FC2'), ('T7', 'T8'), ('C5', 'C6'),
    ('C3', 'C4'), ('C1', 'C2'), ('TP7', 'TP8'), ('CP5', 'CP6'), ('CP3', 'CP4'), ('CP1', 'CP2'),
    ('P7', 'P8'), ('P5', 'P6'), ('P3', 'P4'), ('P1', 'P2'), ('PO7', 'PO8'), ('PO5', 'PO6'),
    ('PO3', 'PO4'), ('CB1', 'CB2'), ('O1', 'O2'),
]
assert len(SYM_PAIRS) == 27

# Global inter-hemispheric connections used by the RGNN baseline (Zhong et al., 2022).
RGNN_GLOBAL_PAIRS = [('FP1', 'FP2'), ('AF3', 'AF4'), ('F5', 'F6'), ('FC5', 'FC6'), ('C5', 'C6'),
                     ('CP5', 'CP6'), ('P5', 'P6'), ('PO5', 'PO6'), ('O1', 'O2')]

IDX = {c: i for i, c in enumerate(CHANNELS)}


def distance_matrix():
    d = POS_MM[:, None, :] - POS_MM[None, :, :]
    return np.sqrt((d ** 2).sum(-1))


def physical_prior():
    """A^phy_ij = 1 for i=j or symmetric pairs, exp(-d^2 / (2 sigma^2)) otherwise; sigma = median distance."""
    d = distance_matrix()
    sigma = np.median(d[np.triu_indices(N_CH, 1)])
    a = np.exp(-d ** 2 / (2 * sigma ** 2))
    np.fill_diagonal(a, 1.0)
    for l, r in SYM_PAIRS:
        a[IDX[l], IDX[r]] = a[IDX[r], IDX[l]] = 1.0
    return a


def knn_neighbours(k=8):
    """k nearest electrodes of each electrode (used by the LSP distillation baseline)."""
    d = distance_matrix()
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, axis=1)[:, :k]
