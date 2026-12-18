"""Temporal context bank of the teacher (Sec. 3.2, Eqs. 1-2).

The tokens of the K preceding windows are encoded by a GRU (kind='gru', final configuration, Eq. 2) or by a
causal temporal convolutional network (kind='tcn', base configuration); the validation protocol selects
between the two (Sec. 4.1). The layer normalization of Eq. 2 is applied by the teacher (models/ctd_gnet.py).

Usage:
    from models.context_bank import TemporalContextBank
    tcb = TemporalContextBank(d_e, kind='gru')
    c = tcb(de_hist, eye_hist)                  # (B, K, 62, 5), (B, K, d_e) -> (B, d_c)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Conv1d):
    def __init__(self, c_in, c_out, kernel, dilation):
        super().__init__(c_in, c_out, kernel, dilation=dilation)
        self.left = (kernel - 1) * dilation

    def forward(self, x):                                   # x: (B, C, K)
        return super().forward(F.pad(x, (self.left, 0)))


class TCNBlock(nn.Module):
    """Z^(l) = ReLU(LN(CConv_{k, 2^(l-1)}(Z^(l-1))) + Z^(l-1) W_r)."""

    def __init__(self, c_in, c_out, kernel, dilation):
        super().__init__()
        self.conv = CausalConv1d(c_in, c_out, kernel, dilation)
        self.ln = nn.LayerNorm(c_out)
        self.res = nn.Conv1d(c_in, c_out, 1)

    def forward(self, z):
        h = self.ln(self.conv(z).transpose(1, 2)).transpose(1, 2)
        return F.relu(h + self.res(z))


class TemporalContextBank(nn.Module):
    """Tokens r = [x_e, phi_g(vec X_g)] of the K preceding windows -> context vector c_t (last position)."""

    def __init__(self, d_e, d_s=32, d_c=64, levels=2, kernel=3, kind='tcn', n_nodes=62, d_g=5):
        super().__init__()
        self.phi_g = nn.Linear(n_nodes * d_g, d_s)
        self.kind = kind
        d_in = d_e + d_s
        if kind == 'tcn':
            self.blocks = nn.ModuleList(
                [TCNBlock(d_in if l == 0 else d_c, d_c, kernel, 2 ** l) for l in range(levels)])
        elif kind == 'gru':
            self.gru = nn.GRU(d_in, d_c, batch_first=True)
        else:
            raise ValueError(kind)

    def forward(self, de_hist, eye_hist):                   # (B, K, N, d_g), (B, K, d_e)
        r = torch.cat([eye_hist, self.phi_g(de_hist.flatten(2))], dim=-1)
        if self.kind == 'gru':
            return self.gru(r)[1][-1]
        z = r.transpose(1, 2)
        for blk in self.blocks:
            z = blk(z)
        return z[:, :, -1]
