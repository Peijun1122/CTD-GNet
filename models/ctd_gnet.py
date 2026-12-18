"""CTD-GNet: context-aware teacher (EEG + eye + K past windows, Sec. 3.2) and self-prompted EEG-only
student (Sec. 3.3), trained jointly by train_loso.py with the distillation losses of utils/losses.py (Sec. 3.4).

The eye movements reach the teacher through the electrode-specific key prompts of the graph generator (edge
route, always on unless disabled by the variant or eye_prompt=False) and through two optional components:
  node_path='gated'  eye movements also modulate every node embedding through a gated, electrode-specific
                     FiLM-style term (GatedNodePath, Eq. 4);
  eye_branch=True    the graph readout is fused with an eye-movement encoder by a gated multimodal unit
                     (GMUFusion, Eq. 11; Arevalo et al., 2017) before the classifier.
The final configuration of the paper uses variant='gru', node_path='gated', eye_branch=True, aux_heads=True,
ctx_readout=True and eye_pool=True (launch.py builds it from FINAL_TEACHER and the selected architecture).

Usage:
    from models.ctd_gnet import CTDGNet
    model = CTDGNet(d_e, n_classes, teacher_variant='gru', node_path='gated', eye_branch=True,
                    aux_heads=True, ctx_readout=True, eye_pool=True)
    t, s = model.teacher(batch), model.student(batch)     # dicts with Z, A, H, g, logits
"""
import numpy as np
import torch
import torch.nn as nn

from dataset.electrodes import N_CH, physical_prior
from models.context_bank import TemporalContextBank
from models.gnn_backbone import GCNBackbone
from models.graph_generator import PromptGraphGenerator

# Structural variants of the teacher (option --variant of train_loso.py). 'full' uses the TCN context encoder
# (base configuration) and 'gru' the GRU context encoder (final configuration); both are candidates of the
# architecture selection of launch.py. 'no_ctx', 'no_prompts' and 'static' remove a component from the base
# configuration and are run by the ablation phase of launch.py (Table 6, lower block).
TEACHER_VARIANTS = {
    'full': 'full teacher',
    'no_ctx': 'w/o temporal context',
    'no_prompts': 'w/o both prompts',
    'static': 'static learnable adjacency',
    'gru': 'GRU instead of TCN',
}


def log_prior():
    """log A^phy of Eq. 8, the physical prior added to the attention scores."""
    return np.log(physical_prior())


class GatedNodePath(nn.Module):
    """Gated node pathway (Eq. 4): e_i <- e_i + g_i * (u_i * c),  c = LN(x_e W_n),
    g_i = sigmoid(LN(e_i) W_ge + c W_gc).

    u_i is an electrode-specific embedding (as the edge prompts) and the gate g_i depends on the electrode
    and on the sample, so the network can admit or block the eye input node by node."""

    def __init__(self, d_e, d_h, n_nodes):
        super().__init__()
        self.w_n = nn.Sequential(nn.Linear(d_e, d_h), nn.LayerNorm(d_h))
        self.u = nn.Parameter(torch.randn(n_nodes, d_h) * 0.1)
        self.ln = nn.LayerNorm(d_h)
        self.g_e = nn.Linear(d_h, d_h)
        self.g_c = nn.Linear(d_h, d_h, bias=False)

    def forward(self, e, eye):                              # e: (B, N, d_h), eye: (B, d_e)
        c = self.w_n(eye)
        g = torch.sigmoid(self.g_e(self.ln(e)) + self.g_c(c)[:, None, :])
        return e + g * (self.u * c[:, None, :]), g


class GMUFusion(nn.Module):
    """Gated multimodal unit of the teacher readout (Eq. 11): h = z * tanh(W_g g) + (1 - z) * tanh(W_e h_e),
    z = sigmoid(W_z [g, h_e]), with g the graph readout and h_e an MLP encoding of the eye movements;
    logits = MLP(h). With d_ctx > 0 (ctx_readout, final configuration) the context vector is a third input
    and the gates are a softmax over the three inputs, as in Eq. 11.

    aux=True adds a linear classifier on each unimodal representation (eye: h_e, EEG graph: g). Trained with
    their own cross-entropy (L_aux of Eq. 19), they keep both pathways discriminative, so the fused model cannot
    settle on the modality that is easiest to fit on the training subjects (cf. Gradient-Blending, Wang et al.,
    2020)."""

    def __init__(self, d_graph, d_e, d_r, n_classes, dropout, aux=False, d_ctx=0):
        super().__init__()
        self.eye_enc = nn.Sequential(nn.Linear(d_e, d_r), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_r, d_r))
        self.w_g, self.w_e = nn.Linear(d_graph, d_r), nn.Linear(d_r, d_r)
        # d_ctx > 0: the context vector of the temporal context bank is a third input; the gates of the three
        # inputs are a softmax per dimension (the multi-input form of the GMU)
        self.w_c = nn.Linear(d_ctx, d_r) if d_ctx else None
        self.w_z = nn.Linear(d_graph + d_r + d_ctx, d_r * (3 if d_ctx else 1))
        self.d_r = d_r
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_r, d_r), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(d_r, n_classes))
        self.eye_head = nn.Linear(d_r, n_classes) if aux else None
        self.graph_head = nn.Linear(d_graph, n_classes) if aux else None

    def forward(self, g, eye, c=None):
        """-> fused logits, gate z of the graph pathway, eye-only logits, graph-only logits (the last two None
        without aux)."""
        he = self.eye_enc(eye)
        if self.w_c is None:
            z = torch.sigmoid(self.w_z(torch.cat([g, he], -1)))
            h = z * torch.tanh(self.w_g(g)) + (1 - z) * torch.tanh(self.w_e(he))
        else:
            zz = torch.softmax(self.w_z(torch.cat([g, he, c], -1)).view(len(g), 3, self.d_r), dim=1)
            h = (zz[:, 0] * torch.tanh(self.w_g(g)) + zz[:, 1] * torch.tanh(self.w_e(he))
                 + zz[:, 2] * torch.tanh(self.w_c(c)))
            z = zz[:, 0]
        aux = (self.eye_head(he), self.graph_head(g)) if self.eye_head is not None else (None, None)
        return (self.head(h), z) + aux


class Teacher(nn.Module):
    """Context-aware teacher (Sec. 3.2): context bank, gated node pathway, dual-prompt graph generator, GCN
    backbone and GMU readout. `variant` selects a structural variant (TEACHER_VARIANTS).

    Route switches; the routes are all on by default, and the review phase of launch.py turns some of them off
    (Table 6: eye movements only in the graph / only in the readout):
    eye_prompt   eye movements in the keys of the graph generator (edge route);
    ctx_eye      eye movements in the tokens of the context bank (context route);
    readout_eye  eye movements in the GMU readout (readout route; zeros are fed when off)."""

    def __init__(self, d_e, n_classes, variant='full', d_h=64, d_k=32, n_layers=3, d_s=32, d_c=64,
                 tcn_levels=2, kernel=3, dropout=0.3, d_g=5, node_path='none', eye_branch=False,
                 d_r=64, aux_heads=False, ctx_readout=False, eye_pool=False, eye_prompt=True,
                 ctx_eye=True, readout_eye=True):
        super().__init__()
        self.ctx_eye, self.readout_eye = ctx_eye, readout_eye
        assert eye_branch or not aux_heads, 'aux_heads needs eye_branch'
        assert eye_branch or not ctx_readout, 'ctx_readout needs eye_branch'
        # eye_pool: the eye cue of window t is the mean of the eye features of windows t-K..t (the history of the
        # context bank), which averages out window-level tracker noise
        self.eye_pool = eye_pool
        assert variant in TEACHER_VARIANTS, variant
        assert node_path in ('none', 'gated'), node_path
        self.variant = variant
        self.use_ctx = variant not in ('no_ctx', 'no_prompts', 'static')
        self.use_eye_prompt = variant not in ('no_prompts', 'static') and eye_prompt
        kind = 'gru' if variant == 'gru' else 'tcn'
        if self.use_ctx:
            self.tcb = TemporalContextBank(d_e, d_s, d_c, tcn_levels, kernel, kind=kind, n_nodes=N_CH, d_g=d_g)
            self.ln_c = nn.LayerNorm(d_c)
        self.gen = PromptGraphGenerator(
            N_CH, d_g, d_h, d_k, log_prior(),
            q_cue_dim=d_c if self.use_ctx else 0,
            k_cue_dim=d_e if self.use_eye_prompt else 0,
            static=variant == 'static')
        self.node_path = GatedNodePath(d_e, d_h, N_CH) if node_path == 'gated' else None
        self.ctx_readout = ctx_readout and self.use_ctx
        self.fusion = GMUFusion(2 * d_h, d_e, d_r, n_classes, dropout, aux=aux_heads,
                                d_ctx=d_c if self.ctx_readout else 0) if eye_branch else None
        self.backbone = GCNBackbone(d_h, n_layers, n_classes, dropout, with_head=not eye_branch)

    @property
    def needs_history(self):
        return self.use_ctx

    def forward(self, b):
        c = None
        if self.use_ctx:
            eh = b['eye_hist'] if self.ctx_eye else torch.zeros_like(b['eye_hist'])
            c = self.ln_c(self.tcb(b['de_hist'], eh))
        eye = b['eye']
        if self.eye_pool and 'eye_hist' in b:
            eye = torch.cat([b['eye_hist'], eye[:, None]], 1).mean(1)
        e = self.gen.embed(b['de'])
        out = {}
        if self.node_path is not None:
            e, _ = self.node_path(e, eye)
        z, a = self.gen.graph(e, q_cue=c, k_cue=eye if self.use_eye_prompt else None)
        h, g, logits = self.backbone(e, a)
        if self.fusion is not None:
            logits, zg, l_eye, l_graph = self.fusion(g, eye if self.readout_eye else torch.zeros_like(eye),
                                                     c if self.ctx_readout else None)
            out['gmu_graph'] = zg.mean(-1)                  # (B,): weight of the graph pathway in the GMU
            if l_eye is not None:
                out['logits_eye'], out['logits_graph'] = l_eye, l_graph
        return dict(E=e, Z=z, A=a, H=h, g=g, logits=logits, **out)


class Student(nn.Module):
    """Self-prompted student (Sec. 3.3, Eqs. 12-14): the generator form of the teacher; both prompts come from
    one cue s^t = phi_s(E^S) = LN(vec(E^S) W_s + b_s) of the current EEG window (N * d_h x d_s weights, ~85% of
    the student)."""

    def __init__(self, n_classes, d_h=32, d_k=16, n_layers=2, d_s=32, dropout=0.3, d_g=5):
        super().__init__()
        self.gen = PromptGraphGenerator(N_CH, d_g, d_h, d_k, log_prior(), q_cue_dim=d_s, k_cue_dim=d_s)
        self.phi_s = nn.Sequential(nn.Linear(N_CH * d_h, d_s), nn.LayerNorm(d_s))
        self.backbone = GCNBackbone(d_h, n_layers, n_classes, dropout)

    def forward(self, b):
        e = self.gen.embed(b['de'])
        s = self.phi_s(e.flatten(1))
        z, a = self.gen.graph(e, q_cue=s, k_cue=s)
        h, g, logits = self.backbone(e, a)
        return dict(E=e, Z=z, A=a, H=h, g=g, logits=logits)


class CTDGNet(nn.Module):
    """Container of the teacher and the student; train_loso.py runs both and adds the distillation losses."""

    def __init__(self, d_e, n_classes, teacher_variant='full',
                 t_dh=64, t_dk=32, t_layers=3, s_dh=32, s_dk=16, s_layers=2, d_s=32, d_c=64,
                 tcn_levels=2, kernel=3, dropout=0.3, node_path='none', eye_branch=False, d_r=64,
                 aux_heads=False, ctx_readout=False, eye_pool=False, eye_prompt=True, ctx_eye=True, readout_eye=True):
        super().__init__()
        self.teacher = Teacher(d_e, n_classes, teacher_variant, t_dh, t_dk, t_layers, d_s, d_c,
                               tcn_levels, kernel, dropout, node_path=node_path,
                               eye_branch=eye_branch, d_r=d_r, aux_heads=aux_heads, ctx_readout=ctx_readout,
                               eye_pool=eye_pool, eye_prompt=eye_prompt, ctx_eye=ctx_eye, readout_eye=readout_eye)
        self.student = Student(n_classes, s_dh, s_dk, s_layers, d_s, dropout)
