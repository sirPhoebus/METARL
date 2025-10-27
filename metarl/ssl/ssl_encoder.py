from typing import List, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from .features import features_from_obs


class SSLEncoder:
    """Contrastive encoder (linear projection) with InfoNCE loss (SimCLR-style)."""

    def __init__(self, embed_dim: int = 8, lr: float = 1e-3, temperature: float = 0.1):
        self.embed_dim = embed_dim
        self.temperature = temperature
        self.linear: nn.Linear | None = None
        self._opt: Adam | None = None
        self.lr = lr

    def _ensure_linear(self, feat_dim: int):
        if self.linear is None:
            self.linear = nn.Linear(feat_dim, self.embed_dim)
            self._opt = Adam(self.linear.parameters(), lr=self.lr)

    def encode(self, obs: Dict) -> List[float]:
        x = features_from_obs(obs)
        self._ensure_linear(len(x))
        assert self.linear is not None
        with torch.no_grad():
            z = self.linear(torch.tensor(x, dtype=torch.float32))
            z = F.normalize(z, dim=0)
        return z.tolist()

    def _batch_encode(self, obs_list: List[Dict]) -> torch.Tensor:
        X = [features_from_obs(o) for o in obs_list]
        x = torch.tensor(X, dtype=torch.float32)
        self._ensure_linear(x.shape[1])
        assert self.linear is not None
        z = self.linear(x)
        z = F.normalize(z, dim=1)
        return z

    def _augment(self, obs: Dict) -> Dict:
        # No-op augmentation placeholder (features are symbolic); hook for future
        return obs

    def update(self, obs_only_batch: List[Dict]):
        if not obs_only_batch:
            return {"loss": 0.0}
        # Build pairs (obs, aug(obs))
        obs1 = obs_only_batch
        obs2 = [self._augment(o) for o in obs_only_batch]
        z1 = self._batch_encode(obs1)
        z2 = self._batch_encode(obs2)
        assert self._opt is not None
        self._opt.zero_grad()
        # Compute similarity matrix
        sim = (z1 @ z2.t()) / self.temperature  # BxB
        targets = torch.arange(sim.shape[0], dtype=torch.long)
        loss = F.cross_entropy(sim, targets)
        loss.backward()
        self._opt.step()
        return {"loss": float(loss.item())}

    def update_with_labels(self, labeled: List[Dict]):
        if not labeled:
            return {"loss": 0.0}
        # group by label
        by_label: Dict[str, List[int]] = {}
        obs_list: List[Dict] = []
        for i, item in enumerate(labeled):
            obs_list.append(item["obs"])
            lbl = str(item.get("label", ""))
            by_label.setdefault(lbl, []).append(i)
        z = self._batch_encode(obs_list)
        assert self._opt is not None
        self._opt.zero_grad()
        # Build positives across first two examples per label
        loss = 0.0
        pairs = 0
        for lbl, idxs in by_label.items():
            if len(idxs) < 2:
                continue
            i, j = idxs[0], idxs[1]
            zi, zj = z[i], z[j]
            # similarity to all negatives (other samples)
            logits = (zi @ z.t()) / self.temperature
            target = torch.tensor(i, dtype=torch.long)
            loss = loss + F.cross_entropy(logits.unsqueeze(0), target.unsqueeze(0))
            pairs += 1
        if pairs > 0:
            loss = loss / pairs
            loss.backward()
            self._opt.step()
            return {"loss": float(loss.item())}
        return {"loss": 0.0}
