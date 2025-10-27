from typing import List, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam


class WorldModel:
    """Linear dynamics in embedding space conditioned on action (torch).

    Predicts next-state embedding z' from current embedding z and action one-hot.
    """

    def __init__(self, embed_dim: int = 8, action_n: int = 5, lr: float = 1e-3):
        self.embed_dim = embed_dim
        self.action_n = action_n
        self.lr = lr
        self.linear = nn.Linear(embed_dim + action_n, embed_dim)
        self._opt = Adam(self.linear.parameters(), lr=self.lr)

    def _onehot(self, a: int) -> torch.Tensor:
        oh = torch.zeros(self.action_n, dtype=torch.float32)
        if 0 <= a < self.action_n:
            oh[a] = 1.0
        return oh

    def predict(self, z: List[float], a: int) -> List[float]:
        with torch.no_grad():
            zt = torch.tensor(z, dtype=torch.float32)
            x = torch.cat([zt, self._onehot(a)], dim=0)
            out = self.linear(x)
        return out.tolist()

    def update(self, transitions: List[Dict[str, any]], encode_fn) -> Dict[str, float]:
        if not transitions:
            return {"loss": 0.0}
        # Build batch
        X = []
        Y = []
        for t in transitions:
            z = torch.tensor(encode_fn(t["obs"]), dtype=torch.float32)
            zn = torch.tensor(encode_fn(t["next"]), dtype=torch.float32)
            a = int(t.get("act", 0))
            x = torch.cat([z, self._onehot(a)], dim=0)
            X.append(x)
            Y.append(zn)
        x = torch.stack(X, dim=0)
        y = torch.stack(Y, dim=0)
        self._opt.zero_grad()
        pred = self.linear(x)
        loss = F.mse_loss(pred, y)
        loss.backward()
        self._opt.step()
        return {"loss": float(loss.item())}
