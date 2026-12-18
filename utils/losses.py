"""Multi-level topology distillation (Sec. 3.4, Eqs. 15, 17 and 18) and the distillation baselines of Table 3
(vanilla KD = logit_loss, FitNets, RKD, SP, LSP).

Every loss takes the teacher and student output dicts (keys Z, A, H, g, logits). In the bidirectional form
(final configuration, train_loso.py --no_stopgrad) the caller passes the teacher dict as is, so the gradients
reach both networks; in the one-directional form it applies the stop-gradient by passing a detached teacher
dict.

Usage (train_loso.py combines the losses with the weights --lam and the temperature --tau):
    from utils.losses import logit_loss, rel_loss, topo_loss
    loss = l1 * topo_loss(t, s, tau) + l2 * rel_loss(t, s, tau_r) + l3 * logit_loss(t, s, tau)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def row_kl(logp_t, logp_s):
    """Mean over rows (and batch) of KL(p_t || p_s) along the last dimension."""
    return (logp_t.exp() * (logp_t - logp_s)).sum(-1).mean()


def topo_loss(t, s, tau):
    """Eq. 15: (1/N) sum_i KL(A^tau_T,i || A^tau_S,i) + (1/N) ||A_T - A_S||_F^2."""
    n = t['A'].shape[-1]
    kl = row_kl(F.log_softmax(t['Z'] / tau, -1), F.log_softmax(s['Z'] / tau, -1))
    fro = ((t['A'] - s['A']) ** 2).sum((-2, -1)).mean() / n
    return kl + fro


def relation_logits(h, tau_r):
    hn = F.normalize(h, dim=-1)
    return F.log_softmax(hn @ hn.transpose(1, 2) / tau_r, dim=-1)


def rel_loss(t, s, tau_r):
    """Eq. 17: KL between the N x N electrode relation matrices R = rsm(H_bar H_bar^T / tau_r)."""
    return row_kl(relation_logits(t['H'], tau_r), relation_logits(s['H'], tau_r))


def logit_loss(t, s, tau):
    """Eq. 18: tau^2 KL(softmax(P_T / tau) || softmax(P_S / tau))."""
    return tau ** 2 * row_kl(F.log_softmax(t['logits'] / tau, -1), F.log_softmax(s['logits'] / tau, -1))


# ---------------------------------------------------------------- distillation baselines
class FitNetsLoss(nn.Module):
    """Node-wise hint loss with a projection from the student width to the teacher width."""

    def __init__(self, d_s, d_t):
        super().__init__()
        self.proj = nn.Linear(d_s, d_t)

    def forward(self, t, s):
        return F.mse_loss(self.proj(s['H']), t['H'])


def _pdist(e):
    d = torch.cdist(e, e)
    return d / (d[d > 0].mean() + 1e-8)


def rkd_loss(t, s, w_dist=25.0, w_angle=50.0):
    """Relational KD (Park et al., 2019) on graph embeddings across the batch, with the weights of Park et al."""
    et, es = t['g'], s['g']
    dist = F.smooth_l1_loss(_pdist(es), _pdist(et))

    def angles(e):
        v = F.normalize(e[None, :, :] - e[:, None, :], p=2, dim=2)
        return torch.bmm(v, v.transpose(1, 2)).flatten()
    return w_dist * dist + w_angle * F.smooth_l1_loss(angles(es), angles(et))


def sp_loss(t, s, beta=3000.0):
    """Similarity-preserving KD (Tung & Mori, 2019) on graph embeddings, with the weight beta of Tung and Mori."""
    b = t['g'].shape[0]
    gt = F.normalize(t['g'] @ t['g'].T, p=2, dim=1)
    gs = F.normalize(s['g'] @ s['g'].T, p=2, dim=1)
    return beta * ((gt - gs) ** 2).sum() / b ** 2


class LSPLoss(nn.Module):
    """Local structure preservation (Yang et al., 2020): for every electrode, the distribution over its
    k nearest electrodes of exp(-||h_i - h_j||^2 / tau) is matched between teacher and student."""

    def __init__(self, neighbours, tau=0.1):
        super().__init__()
        self.register_buffer('nbr', torch.as_tensor(neighbours, dtype=torch.long))
        self.tau = tau

    def _log_ls(self, h):
        h = F.normalize(h, dim=-1)
        d = ((h[:, :, None, :] - h[:, self.nbr, :]) ** 2).sum(-1)       # (B, N, k)
        return F.log_softmax(-d / self.tau, dim=-1)

    def forward(self, t, s):
        return row_kl(self._log_ls(t['H']), self._log_ls(s['H']))
