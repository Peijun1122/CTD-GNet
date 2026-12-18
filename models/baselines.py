"""Re-implemented neural baselines (Sec. 4.1; compared in Sec. 4.2 and 4.4). Every model maps a batch dict
to dict(logits=..., aux=...), where aux is an auxiliary loss added by the training loop of train_baselines.py.
The SVM and random-forest baselines are scikit-learn models in train_baselines.py.

Usage (through train_baselines.py, which builds the models with build_baseline):
    python train_baselines.py --dataset seed4 --method mmin
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset.electrodes import IDX, N_CH, RGNN_GLOBAL_PAIRS, distance_matrix


def mlp(dims, dropout, act=nn.ReLU):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers += [act(), nn.Dropout(dropout)]
    return nn.Sequential(*layers)


def _out(logits, aux=0.0):
    return dict(logits=logits, aux=aux)


# ------------------------------------------------------------------------------------ EEG only
class DGCNN(nn.Module):
    """Song et al. (2020): one learnable adjacency, Chebyshev graph convolution of order k_adj."""

    def __init__(self, n_classes, d_in=5, hidden=32, k_adj=2, dropout=0.3):
        super().__init__()
        self.w_adj = nn.Parameter(torch.empty(N_CH, N_CH))
        nn.init.xavier_normal_(self.w_adj)
        self.bn = nn.BatchNorm1d(d_in)
        self.theta = nn.ModuleList([nn.Linear(d_in, hidden, bias=False) for _ in range(k_adj)])
        self.fc = nn.Sequential(nn.Linear(N_CH * hidden, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, n_classes))

    def forward(self, b):
        x = self.bn(b['de'].transpose(1, 2)).transpose(1, 2)
        a = F.relu(self.w_adj)
        d = a.sum(1).clamp_min(1e-6) ** -0.5
        lap = d[:, None] * a * d[None, :]
        sup, h = [torch.eye(N_CH, device=x.device), lap], 0
        for k in range(2, len(self.theta)):
            sup.append(2 * lap @ sup[-1] - sup[-2])
        for k, th in enumerate(self.theta):
            h = h + sup[k] @ th(x)
        return _out(self.fc(F.relu(h).flatten(1)))


class RGNN(nn.Module):
    """Zhong et al. (2022): symmetric learnable adjacency initialised from electrode distances plus global
    inter-hemispheric connections, simple graph convolution of K hops, sum pooling, L1 sparsity on edges.
    EmotionDL (soft labels) is applied in the training loop; NodeDAT is omitted because it uses the
    unlabeled test subject during training."""

    def __init__(self, n_classes, d_in=5, hidden=64, hops=2, dropout=0.5, l1=1e-4, delta=5.0):
        super().__init__()
        d_cm = distance_matrix() / 10.0
        a = np.minimum(1.0, delta / np.maximum(d_cm ** 2, 1e-6))
        np.fill_diagonal(a, 1.0)
        for l, r in RGNN_GLOBAL_PAIRS:
            a[IDX[l], IDX[r]] -= 1.0
            a[IDX[r], IDX[l]] -= 1.0
        self.register_buffer('tril', torch.tril_indices(N_CH, N_CH))
        self.edge = nn.Parameter(torch.as_tensor(a, dtype=torch.float32)[self.tril[0], self.tril[1]])
        self.hops, self.l1 = hops, l1
        self.lin = nn.Linear(d_in, hidden)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, n_classes)

    def adjacency(self):
        a = torch.zeros(N_CH, N_CH, device=self.edge.device)
        a = a.index_put((self.tril[0], self.tril[1]), self.edge)
        return a + a.T - torch.diag(torch.diag(a))

    def forward(self, b):
        a = self.adjacency()
        d = a.abs().sum(1).clamp_min(1e-6) ** -0.5
        a_hat = d[:, None] * a * d[None, :]
        h = b['de']
        for _ in range(self.hops):
            h = a_hat @ h
        h = F.relu(self.lin(h)).sum(1)
        return _out(self.fc(self.drop(h)), self.l1 * self.edge.abs().sum())


def emotion_soft_labels(n_classes, eps=0.2):
    """EmotionDL-style label distributions: probability eps moves to emotions adjacent to the true one.
    SEED (neg, neu, pos): neg-neu-pos chain. SEED-IV (neu, sad, fear, happy): neutral is adjacent to all,
    sad and fear are adjacent."""
    adj = {3: {0: [1], 1: [0, 2], 2: [1]}, 4: {0: [1, 2, 3], 1: [0, 2], 2: [0, 1], 3: [0]}}[n_classes]
    q = np.zeros((n_classes, n_classes), dtype=np.float32)
    for c, nb in adj.items():
        q[c, c] = 1 - eps
        q[c, nb] = eps / len(nb)
    return torch.as_tensor(q)


class EEGNet(nn.Module):
    """Lawhern et al. (2018), EEGNet-8,2 on 4-s segments at 128 Hz."""

    def __init__(self, n_classes, chans=N_CH, samples=512, f1=8, depth=2, f2=16, kern=64, dropout=0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, f1, (1, kern), padding=(0, kern // 2), bias=False), nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f1 * depth, (chans, 1), groups=f1, bias=False), nn.BatchNorm2d(f1 * depth), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
            nn.Conv2d(f1 * depth, f1 * depth, (1, 16), padding=(0, 8), groups=f1 * depth, bias=False),
            nn.Conv2d(f1 * depth, f2, 1, bias=False), nn.BatchNorm2d(f2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(dropout), nn.Flatten())
        with torch.no_grad():
            n = self.net(torch.zeros(1, 1, chans, samples)).shape[1]
        self.fc = nn.Linear(n, n_classes)

    def forward(self, b):
        return _out(self.fc(self.net(b['raw'][:, None])))


# ------------------------------------------------------------------------------------ eye only
class EyeMLP(nn.Module):
    def __init__(self, d_e, n_classes, hidden=128, dropout=0.3):
        super().__init__()
        self.net = mlp([d_e, hidden, hidden // 2, n_classes], dropout)

    def forward(self, b):
        return _out(self.net(b['eye']))


# ------------------------------------------------------------------------------------ fusion
class ConcatMLP(nn.Module):
    def __init__(self, d_e, n_classes, hidden=256, dropout=0.3):
        super().__init__()
        self.net = mlp([N_CH * 5 + d_e, hidden, hidden // 2, n_classes], dropout)

    def forward(self, b):
        return _out(self.net(torch.cat([b['de'].flatten(1), b['eye']], 1)))


class BDAE(nn.Module):
    """Bimodal deep autoencoder (Liu et al., 2016): modality encoders, a shared layer and mirrored decoders.
    Stage 'pretrain' minimises the reconstruction of both modalities (one modality is zeroed in half of
    the samples); stage 'finetune' trains a linear classifier on the shared code together with the encoders."""

    def __init__(self, d_e, n_classes, dropout=0.3):
        super().__init__()
        dg = N_CH * 5
        self.enc_g, self.enc_e = mlp([dg, 256, 128], 0), mlp([d_e, 64, 32], 0)
        self.shared = nn.Sequential(nn.ReLU(), nn.Linear(160, 64), nn.ReLU())
        self.unshare = nn.Sequential(nn.Linear(64, 160), nn.ReLU())
        self.dec_g, self.dec_e = mlp([128, 256, dg], 0), mlp([32, 64, d_e], 0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(64, n_classes))
        self.stage = 'finetune'

    def code(self, xg, xe):
        return self.shared(torch.cat([self.enc_g(xg), self.enc_e(xe)], 1))

    def forward(self, b):
        xg, xe = b['de'].flatten(1), b['eye']
        if self.stage == 'pretrain':
            if self.training:
                drop = torch.rand(len(xg), device=xg.device)
                xg_in = xg * (drop >= 0.25)[:, None]
                xe_in = xe * ((drop < 0.25) | (drop >= 0.5))[:, None]
            else:
                xg_in, xe_in = xg, xe
            u = self.unshare(self.code(xg_in, xe_in))
            rec = F.mse_loss(self.dec_g(u[:, :128]), xg) + F.mse_loss(self.dec_e(u[:, 128:]), xe)
            return dict(logits=None, aux=rec)
        return _out(self.head(self.code(xg, xe)))


def cca_loss(h1, h2, r=1e-3, eps=1e-9):
    """Negative total canonical correlation (Andrew et al., 2013)."""
    h1, h2 = h1.double(), h2.double()
    m = h1.shape[0]
    h1, h2 = h1 - h1.mean(0), h2 - h2.mean(0)
    s12 = h1.T @ h2 / (m - 1)
    s11 = h1.T @ h1 / (m - 1) + r * torch.eye(h1.shape[1], device=h1.device, dtype=h1.dtype)
    s22 = h2.T @ h2 / (m - 1) + r * torch.eye(h2.shape[1], device=h2.device, dtype=h2.dtype)

    def inv_sqrt(s):
        d, v = torch.linalg.eigh(s)
        return v @ torch.diag(d.clamp_min(eps) ** -0.5) @ v.T
    t = inv_sqrt(s11) @ s12 @ inv_sqrt(s22)
    return -torch.linalg.svdvals(t).sum().float()


class DCCA(nn.Module):
    """Deep CCA fusion (Liu et al., 2022): stage 'pretrain' maximises the correlation of the two projected
    modalities; stage 'finetune' trains a classifier on their weighted sum with the encoders frozen."""

    def __init__(self, d_e, n_classes, out_dim=20, dropout=0.3):
        super().__init__()
        self.f_g = mlp([N_CH * 5, 256, 128, out_dim], 0.0, act=nn.Sigmoid)
        self.f_e = mlp([d_e, 64, 32, out_dim], 0.0, act=nn.Sigmoid)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.head = mlp([out_dim, 32, n_classes], dropout)
        self.stage = 'finetune'

    def forward(self, b):
        hg, he = self.f_g(b['de'].flatten(1)), self.f_e(b['eye'])
        if self.stage == 'pretrain':
            return dict(logits=None, aux=cca_loss(hg, he))
        a = torch.sigmoid(self.alpha)
        return _out(self.head(a * hg.detach() + (1 - a) * he.detach()))


class CrossAttention(nn.Module):
    """Bidirectional cross-modal attention in the style of MulT (Tsai et al., 2019) between 62 electrode
    tokens and one eye-movement token, followed by self-attention over all tokens.
    moddrop>0 replaces the eye input of each training sample by the training mean with that probability."""

    def __init__(self, d_e, n_classes, d=64, heads=4, layers=2, dropout=0.3, moddrop=0.0):
        super().__init__()
        self.tok_g, self.tok_e = nn.Linear(5, d), nn.Linear(d_e, d)
        self.pos = nn.Parameter(torch.randn(N_CH, d) * 0.02)
        self.moddrop = moddrop
        self.g2e = nn.ModuleList([nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
                                  for _ in range(layers)])
        self.e2g = nn.ModuleList([nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
                                  for _ in range(layers)])
        self.ln = nn.ModuleList([nn.LayerNorm(d) for _ in range(4 * layers)])
        self.ff_g = nn.ModuleList([mlp([d, 2 * d, d], dropout, nn.GELU) for _ in range(layers)])
        self.ff_e = nn.ModuleList([mlp([d, 2 * d, d], dropout, nn.GELU) for _ in range(layers)])
        self.self_attn = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, n_classes))

    def forward(self, b):
        eye = b['eye']
        if self.training and self.moddrop > 0:
            keep = (torch.rand(len(eye), device=eye.device) >= self.moddrop).float()[:, None]
            eye = eye * keep
        g = self.tok_g(b['de']) + self.pos
        e = self.tok_e(eye)[:, None, :]
        for i in range(len(self.g2e)):
            ln = self.ln[4 * i:4 * i + 4]
            g_q, e_q = ln[0](g), ln[1](e)
            g = g + self.g2e[i](g_q, e_q, e_q, need_weights=False)[0]
            e = e + self.e2g[i](e_q, g_q, g_q, need_weights=False)[0]
            g = g + self.ff_g[i](ln[2](g))
            e = e + self.ff_e[i](ln[3](e))
        h = self.self_attn(torch.cat([g, e], 1))
        return _out(self.out(h.mean(1)))


class DCCAAM(DCCA):
    """DCCA with attention-based fusion (DCCA-AM; Liu et al., 2022): the same correlation-maximising
    transforms as DCCA, fused by attention weights alpha_m = softmax_m(v^T tanh(W h_m)) instead of a fixed
    weighted sum. Stage 'pretrain' maximises the canonical correlation; stage 'finetune' trains the attention,
    the classifier and the transforms with the cross-entropy."""

    def __init__(self, d_e, n_classes, out_dim=20, dropout=0.3, d_att=16):
        super().__init__(d_e, n_classes, out_dim, dropout)
        self.att = nn.Sequential(nn.Linear(out_dim, d_att), nn.Tanh(), nn.Linear(d_att, 1, bias=False))

    def forward(self, b):
        hg, he = self.f_g(b['de'].flatten(1)), self.f_e(b['eye'])
        if self.stage == 'pretrain':
            return dict(logits=None, aux=cca_loss(hg, he))
        h = torch.stack([hg, he], 1)                            # (B, 2, out_dim)
        alpha = torch.softmax(self.att(h), dim=1)
        return _out(self.head((alpha * h).sum(1)))


class TFN(nn.Module):
    """Tensor fusion network (Zadeh et al., 2017): modality sub-networks, outer product of [h_g, 1] and
    [h_e, 1] (unimodal and bimodal interactions), and post-fusion layers."""

    def __init__(self, d_e, n_classes, d_g_h=32, d_e_h=32, post=128, dropout=0.3):
        super().__init__()
        self.sub_g = nn.Sequential(mlp([N_CH * 5, 128, d_g_h], dropout), nn.ReLU())
        self.sub_e = nn.Sequential(mlp([d_e, 64, d_e_h], dropout), nn.ReLU())
        self.post = nn.Sequential(nn.Dropout(dropout), mlp([(d_g_h + 1) * (d_e_h + 1), post, post, n_classes], dropout))

    def forward(self, b):
        hg, he = self.sub_g(b['de'].flatten(1)), self.sub_e(b['eye'])
        one = torch.ones(len(hg), 1, device=hg.device)
        z = torch.bmm(torch.cat([hg, one], 1)[:, :, None], torch.cat([he, one], 1)[:, None, :])
        return _out(self.post(z.flatten(1)))


class LMF(nn.Module):
    """Low-rank multimodal fusion (Liu et al., 2018): the TFN tensor product computed with rank-r
    modality-specific factors, h = sum_i w_i (W_g^(i) [h_g, 1]) * (W_e^(i) [h_e, 1]) + b."""

    def __init__(self, d_e, n_classes, d_g_h=32, d_e_h=32, rank=4, d_out=64, dropout=0.3):
        super().__init__()
        self.sub_g = nn.Sequential(mlp([N_CH * 5, 128, d_g_h], dropout), nn.ReLU())
        self.sub_e = nn.Sequential(mlp([d_e, 64, d_e_h], dropout), nn.ReLU())
        self.f_g = nn.Parameter(nn.init.xavier_normal_(torch.empty(rank, d_g_h + 1, d_out)))
        self.f_e = nn.Parameter(nn.init.xavier_normal_(torch.empty(rank, d_e_h + 1, d_out)))
        self.w = nn.Parameter(nn.init.xavier_normal_(torch.empty(1, rank)))
        self.bias = nn.Parameter(torch.zeros(d_out))
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_out, n_classes))

    def forward(self, b):
        hg, he = self.sub_g(b['de'].flatten(1)), self.sub_e(b['eye'])
        one = torch.ones(len(hg), 1, device=hg.device)
        zg = torch.einsum('bi,rio->rbo', torch.cat([hg, one], 1), self.f_g)
        ze = torch.einsum('bi,rio->rbo', torch.cat([he, one], 1), self.f_e)
        h = torch.einsum('r,rbo->bo', self.w[0], zg * ze) + self.bias
        return _out(self.head(h))


def cmd_loss(x1, x2, n_moments=5):
    """Central moment discrepancy (Zellinger et al., 2017) as used by MISA."""
    m1, m2 = x1.mean(0), x2.mean(0)
    s1, s2 = x1 - m1, x2 - m2
    loss = (m1 - m2).norm(p=2)
    for k in range(2, n_moments + 1):
        loss = loss + ((s1 ** k).mean(0) - (s2 ** k).mean(0)).norm(p=2)
    return loss


def diff_loss(a, b):
    """Soft orthogonality ||A^T B||_F^2 of the centred, row-normalised representations (MISA)."""
    a, b = F.normalize(a - a.mean(0), dim=1), F.normalize(b - b.mean(0), dim=1)
    return ((a.T @ b) ** 2).mean()


class MISA(nn.Module):
    """Modality-invariant and -specific representations (Hazarika et al., 2020). Each modality is encoded,
    projected by a shared encoder (invariant) and a private encoder (specific); the four representations are
    fused by a transformer layer. Auxiliary losses (defaults of the MISA reference implementation): CMD
    similarity of the invariant parts (weight 1.0), orthogonality between invariant / specific parts (0.3),
    reconstruction (1.0)."""

    def __init__(self, d_e, n_classes, d=64, heads=4, dropout=0.3, w_sim=1.0, w_diff=0.3, w_rec=1.0):
        super().__init__()
        self.enc_g = nn.Sequential(nn.Linear(N_CH * 5, 128), nn.ReLU(), nn.Linear(128, d), nn.LayerNorm(d))
        self.enc_e = nn.Sequential(nn.Linear(d_e, 64), nn.ReLU(), nn.Linear(64, d), nn.LayerNorm(d))
        self.shared = nn.Sequential(nn.Linear(d, d), nn.Sigmoid())
        self.priv_g, self.priv_e = (nn.Sequential(nn.Linear(d, d), nn.Sigmoid()),
                                    nn.Sequential(nn.Linear(d, d), nn.Sigmoid()))
        self.rec_g, self.rec_e = nn.Linear(d, d), nn.Linear(d, d)
        self.fuse = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True)
        self.head = nn.Sequential(nn.Linear(4 * d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, n_classes))
        self.w = (w_sim, w_diff, w_rec)

    def forward(self, b):
        ug, ue = self.enc_g(b['de'].flatten(1)), self.enc_e(b['eye'])
        cg, ce = self.shared(ug), self.shared(ue)
        pg, pe = self.priv_g(ug), self.priv_e(ue)
        h = self.fuse(torch.stack([pg, pe, cg, ce], 1))
        logits = self.head(h.flatten(1))
        aux = 0.0
        if self.training:
            sim = cmd_loss(cg, ce)
            diff = diff_loss(pg, cg) + diff_loss(pe, ce) + diff_loss(pg, pe)
            rec = F.mse_loss(self.rec_g(cg + pg), ug.detach()) + F.mse_loss(self.rec_e(ce + pe), ue.detach())
            aux = self.w[0] * sim + self.w[1] * diff + self.w[2] * rec
        return _out(logits, aux)


class BimodalLSTM(nn.Module):
    """Bimodal LSTM (Tang et al., 2017): one LSTM per modality over the feature sequence of the K preceding
    windows and the current one; the final hidden states are concatenated and classified."""

    needs_history = True

    def __init__(self, d_e, n_classes, h_g=128, h_e=64, dropout=0.3):
        super().__init__()
        self.lstm_g = nn.LSTM(N_CH * 5, h_g, batch_first=True)
        self.lstm_e = nn.LSTM(d_e, h_e, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), mlp([h_g + h_e, 64, n_classes], dropout))

    def forward(self, b):
        sg = torch.cat([b['de_hist'].flatten(2), b['de'].flatten(1)[:, None]], 1)
        se = torch.cat([b['eye_hist'], b['eye'][:, None]], 1)
        hg = self.lstm_g(sg)[1][0][-1]
        he = self.lstm_e(se)[1][0][-1]
        return _out(self.head(torch.cat([hg, he], 1)))


class CRA(nn.Module):
    """Cascade of residual autoencoders (MMIN)."""

    def __init__(self, dim, n_blocks=2, hidden=(128, 64)):
        super().__init__()
        self.blocks = nn.ModuleList([mlp([dim, *hidden, *hidden[::-1][1:], dim], 0.0) for _ in range(n_blocks)])

    def forward(self, x):
        out, inp = 0, x
        for blk in self.blocks:
            out = out + blk(inp)
            inp = x + out
        return out


class MMIN(nn.Module):
    """Missing modality imagination network (Zhao et al., 2021) for EEG + eye.
    Stage 'pretrain': encoders and classifier on both modalities. Stage 'mmin': a forward CRA imagines the
    full joint representation from [h_eeg, h_eye or 0], a backward CRA maps it back (cycle); the classifier
    uses the imagined eye representation for windows whose eye data are missing."""

    def __init__(self, d_e, n_classes, hg=128, he=64, dropout=0.3, p_missing=0.5):
        super().__init__()
        self.hg, self.he, self.p_missing = hg, he, p_missing
        self.enc_g = nn.Sequential(mlp([N_CH * 5, 256, hg], dropout), nn.ReLU())
        self.enc_e = nn.Sequential(mlp([d_e, 64, he], dropout), nn.ReLU())
        self.cls = mlp([hg + he, 64, n_classes], dropout)
        self.cra_f, self.cra_b = CRA(hg + he), CRA(hg + he)
        self.target = None          # frozen copy of the pretrained encoders, set before stage 'mmin'
        self.stage = 'pretrain'

    def forward(self, b):
        xg, xe = b['de'].flatten(1), b['eye']
        h_g, h_e = self.enc_g(xg), self.enc_e(xe)
        if self.stage == 'pretrain':
            return _out(self.cls(torch.cat([h_g, h_e], 1)))
        miss = b['eye_missing'].clone()
        if self.training:
            miss |= torch.rand(len(xg), device=xg.device) < self.p_missing
        m = miss.float()[:, None]
        x = torch.cat([h_g, h_e * (1 - m)], 1)
        imag = self.cra_f(x)
        joint = torch.cat([h_g, m * imag[:, self.hg:] + (1 - m) * h_e], 1)
        aux = 0.0
        if self.training:
            with torch.no_grad():
                tgt = torch.cat([self.target[0](xg), self.target[1](xe)], 1)
            aux = F.mse_loss(imag, tgt) + F.mse_loss(self.cra_b(imag), x.detach())
        return _out(self.cls(joint), aux)
