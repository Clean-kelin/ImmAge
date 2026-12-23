"""Small, ragged single-organ baselines; no outer-test evaluation in this module."""
import numpy as np
import torch
from torch import nn


def pseudo_cells(matrix, rng, n_pseudo=100, size=15):
    if matrix.shape[0] < size:
        raise ValueError('Insufficient cells for sampling without replacement')
    draws=np.stack([rng.choice(matrix.shape[0],size,replace=False) for _ in range(n_pseudo)])
    x=np.stack([np.asarray(matrix[idx].mean(axis=0)).ravel() for idx in draws]).astype('float32')
    return x,draws


def bag_indices(types, rng, cap=256):
    return np.concatenate([rng.choice(idx,min(cap,len(idx)),replace=False)
        for ct in np.unique(types) for idx in [np.flatnonzero(types==ct)]])


class Attention(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.v=nn.Linear(width,16);self.u=nn.Linear(width,16);self.w=nn.Linear(16,1,bias=False)
    def forward(self,h):
        weights=torch.softmax(self.w(torch.tanh(self.v(h))*torch.sigmoid(self.u(h))).squeeze(-1),dim=0)
        return (weights[:,None]*h).sum(0),weights


class AgeMIL(nn.Module):
    def __init__(self,genes,hierarchical=False,dropout=.1):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(genes,64),nn.GELU(),nn.Dropout(dropout),nn.Linear(64,32),nn.GELU())
        self.cell_pool=Attention(32)
        self.trunk=nn.Sequential(nn.Linear(32,16),nn.GELU())
        self.head=nn.Linear(16,1)
        self.hierarchical=hierarchical
        # Construct after shared modules so matched seeds initialize them identically.
        if hierarchical:self.type_pool=Attention(32)
    def forward(self,x,types):
        h=self.encoder(x)
        if self.hierarchical:
            tokens=torch.stack([self.cell_pool(h[types==ct])[0] for ct in torch.unique(types)])
            pooled,_=self.type_pool(tokens)
        else:
            pooled,_=self.cell_pool(h)
        return self.head(self.trunk(pooled)).squeeze(-1)
