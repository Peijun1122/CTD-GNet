"""Dual-prompt graph generator of the teacher (Sec. 3.2, Eqs. 3 and 5-9) and its self-prompted student form
(Sec. 3.3, Eqs. 12-14). The physical prior of Eq. 8 is computed in dataset/electrodes.py and passed in as
log A^phy; the gated node pathway of Eq. 4 is in models/ctd_gnet.py.

Usage:
    from models.graph_generator import PromptGraphGenerator
    gen = PromptGraphGenerator(62, 5, d_h, d_k, log_prior, q_cue_dim=d_c, k_cue_dim=d_e)
    e = gen.embed(x)                            # x: (B, 62, 5) DE features
    z, a = gen.graph(e, q_cue=c, k_cue=eye)     # topology logits Z and adjacency A = rsm(Z)
"""
import math

import torch
import torch.nn as nn


class PromptGraphGenerator(nn.Module):
    """E = X W_in + p;  Q = LN(E) W_q + Pi^q;  K = LN(E) W_k + Pi^k;  Z = Q K^T / sqrt(d_k) + log A^phy;
    A = rsm(Z).

    Pi^q_i = u^q_i * (q_cue W_qc) and Pi^k_j = u^k_j * (k_cue W_kc) are electrode-specific prompts; a cue
    dimension of 0 leaves out that prompt. The node embeddings pass a LayerNorm (LN above) before W_q and W_k;
    the prompts are added after the projections. static=True replaces the attention by one learnable adjacency
    shared by all windows (ablation 'static learnable adjacency').
    """

    def __init__(self, n_nodes, d_in, d_h, d_k, log_prior, q_cue_dim=0, k_cue_dim=0, static=False):
        super().__init__()
        self.d_k, self.static = d_k, static
        self.ln_e = nn.LayerNorm(d_h)
        self.w_in = nn.Linear(d_in, d_h)
        self.p = nn.Parameter(torch.randn(n_nodes, d_h) * 0.02)
        self.register_buffer('log_prior', torch.as_tensor(log_prior, dtype=torch.float32))
        if static:
            self.theta = nn.Parameter(torch.zeros(n_nodes, n_nodes))
            return
        self.w_q = nn.Linear(d_h, d_k, bias=False)
        self.w_k = nn.Linear(d_h, d_k, bias=False)
        self.w_qc = nn.Linear(q_cue_dim, d_k) if q_cue_dim else None
        self.w_kc = nn.Linear(k_cue_dim, d_k) if k_cue_dim else None
        for name, on in [('u_q', q_cue_dim), ('u_k', k_cue_dim)]:
            if on:
                setattr(self, name, nn.Parameter(torch.randn(n_nodes, d_k)))

    def embed(self, x):                                      # x: (B, N, d_in)
        return self.w_in(x) + self.p

    def graph(self, e, q_cue=None, k_cue=None):
        if self.static:
            z = self.theta.expand(e.shape[0], -1, -1) + self.log_prior
        else:
            en = self.ln_e(e)
            q, k = self.w_q(en), self.w_k(en)
            if self.w_qc is not None and q_cue is not None:
                q = q + self.u_q * self.w_qc(q_cue)[:, None, :]
            if self.w_kc is not None and k_cue is not None:
                k = k + self.u_k * self.w_kc(k_cue)[:, None, :]
            z = q @ k.transpose(1, 2) / math.sqrt(self.d_k) + self.log_prior
        return z, torch.softmax(z, dim=-1)
