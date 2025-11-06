from __future__ import annotations

from typing import Any, Dict, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

from metarl.ssl.features import features_from_obs


class GRUPolicy(nn.Module):
    def __init__(self, action_n: int = 5, feat_dim: Optional[int] = None, hidden: int = 64, lr: float = 1e-3):
        super().__init__()
        self.action_n = int(action_n)
        self.hidden_size = int(hidden)
        self.lr = float(lr)
        # Lazy init when first obs arrives if feat_dim is None
        self._feat_dim = int(feat_dim) if feat_dim is not None else None
        self.encoder: Optional[nn.Linear] = None
        self.gru: Optional[nn.GRU] = None
        self.head: Optional[nn.Linear] = None
        self._opt: Optional[Adam] = None
        self._h: Optional[torch.Tensor] = None  # (1, 1, hidden)

    def _ensure(self, feat_dim: int):
        if self._feat_dim is None:
            self._feat_dim = int(feat_dim)
        if self.encoder is None:
            self.encoder = nn.Linear(self._feat_dim, self.hidden_size)
        if self.gru is None:
            self.gru = nn.GRU(self.hidden_size, self.hidden_size, batch_first=True)
        if self.head is None:
            self.head = nn.Linear(self.hidden_size, self.action_n)
        if self._opt is None:
            params = list(self.parameters())
            if params:
                self._opt = Adam(params, lr=self.lr)

    def reset_state(self):
        self._h = None

    def dist(self, obs: Dict[str, Any]) -> List[float]:
        x = torch.tensor([features_from_obs(obs)], dtype=torch.float32)  # (1, F)
        self._ensure(x.shape[1])
        assert self.encoder is not None and self.gru is not None and self.head is not None
        # Align feature dimension with encoder expectation
        if x.shape[1] != self.encoder.in_features:
            fin = self.encoder.in_features
            fcur = x.shape[1]
            if fcur < fin:
                pad = torch.zeros((x.shape[0], fin - fcur), dtype=x.dtype)
                x = torch.cat([x, pad], dim=1)
            else:
                x = x[:, :fin]
        with torch.no_grad():
            z = torch.relu(self.encoder(x))  # (1, H)
            z = z.unsqueeze(1)  # (1, 1, H)
            if self._h is None:
                y, h = self.gru(z)
            else:
                y, h = self.gru(z, self._h)
            self._h = h  # keep for next step
            logits = self.head(y.squeeze(1))  # (1, A)
            p = F.softmax(logits, dim=-1)
        return p.squeeze(0).tolist()

    def act(self, obs: Dict[str, Any], valid_actions: Optional[List[int]] = None, deterministic: bool = False) -> int:
        x = torch.tensor([features_from_obs(obs)], dtype=torch.float32)
        self._ensure(x.shape[1])
        assert self.encoder is not None and self.gru is not None and self.head is not None
        # Align feature dimension with encoder expectation
        if x.shape[1] != self.encoder.in_features:
            fin = self.encoder.in_features
            fcur = x.shape[1]
            if fcur < fin:
                pad = torch.zeros((x.shape[0], fin - fcur), dtype=x.dtype)
                x = torch.cat([x, pad], dim=1)
            else:
                x = x[:, :fin]
        with torch.no_grad():
            z = torch.relu(self.encoder(x)).unsqueeze(1)
            if self._h is None:
                y, h = self.gru(z)
            else:
                y, h = self.gru(z, self._h)
            self._h = h
            logits = self.head(y.squeeze(1))
            if valid_actions is not None:
                mask = torch.full_like(logits, -1e9)
                for a in valid_actions:
                    if 0 <= a < self.action_n:
                        mask[:, a] = 0.0
                logits = logits + mask
            p = F.softmax(logits, dim=-1)
            if deterministic:
                a = torch.argmax(p).item()
            else:
                a = torch.multinomial(p, num_samples=1).item()
        return int(a)

    def bc_update_sequences(self, batches: List[Dict[str, Any]]) -> float:
        if not batches:
            return 0.0
        # Build padded batch
        seqs_x: List[torch.Tensor] = []  # (T, F)
        seqs_y: List[torch.Tensor] = []  # (T,)
        maxT = 0
        feat_dim = None
        for item in batches:
            xseq = [features_from_obs(o) for o in item['obs']]
            yseq = [int(a) for a in item['act']]
            tx = torch.tensor(xseq, dtype=torch.float32)
            ty = torch.tensor(yseq, dtype=torch.long)
            seqs_x.append(tx)
            seqs_y.append(ty)
            maxT = max(maxT, tx.shape[0])
            feat_dim = len(xseq[0]) if feat_dim is None else feat_dim
        self._ensure(int(feat_dim or 1))
        assert self.encoder is not None and self.gru is not None and self.head is not None
        # Pad to same length and create mask
        pad_x = []
        pad_y = []
        for tx, ty in zip(seqs_x, seqs_y):
            T = tx.shape[0]
            if T < maxT:
                pad = torch.zeros((maxT - T, tx.shape[1]), dtype=torch.float32)
                tx = torch.cat([tx, pad], dim=0)
                py = torch.full((maxT - T,), -100, dtype=torch.long)
                ty = torch.cat([ty, py], dim=0)
            pad_x.append(tx)
            pad_y.append(ty)
        X = torch.stack(pad_x, dim=0)  # (B, T, F)
        Y = torch.stack(pad_y, dim=0)  # (B, T)
        # Align features to encoder expectation across the time dimension
        assert self.encoder is not None and self.gru is not None and self.head is not None
        if X.shape[-1] != self.encoder.in_features:
            fin = self.encoder.in_features
            fcur = X.shape[-1]
            if fcur < fin:
                pad = torch.zeros((X.shape[0], X.shape[1], fin - fcur), dtype=X.dtype)
                X = torch.cat([X, pad], dim=2)
            else:
                X = X[:, :, :fin]
        # Forward
        Z = torch.relu(self.encoder(X))  # (B, T, H)
        y, _ = self.gru(Z)               # (B, T, H)
        logits = self.head(y)            # (B, T, A)
        loss = F.cross_entropy(logits.view(-1, self.action_n), Y.view(-1), ignore_index=-100)
        if self._opt is None:
            self._opt = Adam(self.parameters(), lr=self.lr)
        self._opt.zero_grad()
        loss.backward()
        self._opt.step()
        return float(loss.item())

    def state_dict_json(self) -> Dict[str, Any]:
        st: Dict[str, Any] = {
            'action_n': self.action_n,
            'hidden': self.hidden_size,
            'lr': self.lr,
            'feat_dim': self._feat_dim or 0,
        }
        for name, p in self.state_dict().items():
            st[name] = p.detach().cpu().tolist()
        return st

    def load_state_json(self, st: Dict[str, Any]):
        self.action_n = int(st.get('action_n', self.action_n))
        self.hidden_size = int(st.get('hidden', self.hidden_size))
        self.lr = float(st.get('lr', self.lr))
        feat_dim = int(st.get('feat_dim', self._feat_dim or 0))
        self._feat_dim = feat_dim if feat_dim > 0 else None
        self._ensure(int(self._feat_dim or 1))
        with torch.no_grad():
            for name, p in self.state_dict().items():
                if name in st:
                    try:
                        arr = torch.tensor(st[name], dtype=p.dtype)
                        p.copy_(arr)
                    except Exception:
                        pass
