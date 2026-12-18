"""Residual graph convolution backbone (Sec. 3.2, Eq. 10) with mean/max readout, shared in form by the
teacher and the student (Sec. 3.3).

Usage:
    from models.gnn_backbone import GCNBackbone
    h, g, logits = GCNBackbone(d_h=64, n_layers=3, n_classes=4)(e, a)     # e: (B, N, d_h), a: (B, N, N)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GCNBackbone(nn.Module):
    """H^(l) = LN(H^(l-1) + Drop(GELU(A H^(l-1) W^(l)))); logits = MLP([mean(H), max(H)])."""

    def __init__(self, d_h, n_layers, n_classes, dropout=0.3, with_head=True):
        super().__init__()
        self.w = nn.ModuleList([nn.Linear(d_h, d_h, bias=False) for _ in range(n_layers)])
        self.ln = nn.ModuleList([nn.LayerNorm(d_h) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(2 * d_h, d_h), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(d_h, n_classes)) if with_head else None

    def forward(self, e, a):
        h = e
        for w, ln in zip(self.w, self.ln):
            h = ln(h + self.drop(F.gelu(a @ w(h))))
        g = torch.cat([h.mean(1), h.amax(1)], dim=-1)
        return h, g, self.head(g) if self.head is not None else None
