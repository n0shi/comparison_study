"""EAV: two graph models of the EEG literature on the same DE input (eav_results.md,
rules D). Input x["eeg"]: (B, 30 channels, 5 s x bands), as every EEG-only run.

DGCNN (Song et al., IEEE TAFFC 2018): a learned adjacency, Chebyshev-style graph
convolution of order layers + 1, then two linear layers over all electrodes.
RGNN (Zhong et al., IEEE TAFFC 2020), its core: a symmetric adjacency started
from the electrode distances with negative left-right links, `layers` simple
graph convolution hops, sum pooling, L1 on the adjacency. Its node-wise domain
adversary (it reads the test data) and label-distribution learning are left out.
"""
from __future__ import annotations

import numpy as np

import eav_graphs as eg

RGNN_DELTA = 0.04    # A_ij = min(1, delta / d_ij^2) on the unit head; 20 % of the links start at 0.1 or more, as in the paper
RGNN_L1 = 1e-4


def make_anchor(name: str, n_feat: int, hp: dict):
    import torch
    import torch.nn as nn
    d, layers = hp["hidden"], hp["layers"]

    class DGCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.feat_drop = nn.Dropout(hp["feat_dropout"])
            self.bn = nn.BatchNorm1d(n_feat)
            self.adj = nn.Parameter(torch.empty(30, 30))
            nn.init.xavier_normal_(self.adj)
            self.weights = nn.ModuleList([nn.Linear(n_feat, d, bias=False) for _ in range(layers + 1)])
            self.fc = nn.Linear(30 * d, 64)
            self.drop = nn.Dropout(hp["dropout"])
            self.out = nn.Linear(64, 5)

        def forward(self, x, ei, ea):
            h = self.bn(self.feat_drop(x["eeg"]).transpose(1, 2)).transpose(1, 2)
            a = torch.relu(self.adj)
            r = (a.sum(1) + 1e-10).pow(-0.5)
            lap = r[:, None] * a * r[None, :]
            support, y = torch.eye(30, device=h.device), 0
            for w in self.weights:
                y = y + w(support @ h)
                support = support @ lap
            self.z = torch.relu(self.fc(self.drop(torch.relu(y).flatten(1))))
            return self.out(self.z)

    class RGNN(nn.Module):
        def __init__(self):
            super().__init__()
            xy = torch.from_numpy(eg.XY)
            dist = torch.cdist(xy, xy)
            a = torch.clamp(RGNN_DELTA / dist.pow(2).clamp(min=1e-6), max=1.0)
            for left, right in eg.HOMOLOGUES:
                i, j = eg.CHANNELS.index(left), eg.CHANNELS.index(right)
                a[i, j] -= 1.0
                a[j, i] -= 1.0
            self.adj = nn.Parameter(a)
            self.feat_drop = nn.Dropout(hp["feat_dropout"])
            self.lin = nn.Linear(n_feat, d)
            self.drop = nn.Dropout(hp["dropout"])
            self.out = nn.Linear(d, 5)

        def forward(self, x, ei, ea):
            a = (self.adj + self.adj.T) / 2
            r = (a.abs().sum(1) + 1e-10).pow(-0.5)
            s = r[:, None] * a * r[None, :]
            h = self.feat_drop(x["eeg"])
            for _ in range(layers):
                h = s @ h
            self.z = torch.relu(self.lin(h)).sum(1)
            return self.out(self.drop(self.z))

        def penalty(self):
            return RGNN_L1 * self.adj.abs().sum()

    assert name in eg.ANCHORS, name
    np.testing.assert_equal(eg.N_NODES["eeg"], 30)
    return DGCNN() if name == "DGCNN" else RGNN()
