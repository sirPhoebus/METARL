from typing import Any, Dict, List, Tuple, Optional
import math
import random
from metarl.ssl.features import features_from_obs
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam


class Policy:
    def __init__(self, action_n: int = 5, lr: float = 0.05, rl_lr: float = 0.01, gamma: float = 0.99, hidden: Optional[int] = None, entropy_coeff: float = 0.0):
        self.action_n = action_n
        self.lr = lr
        self.rl_lr = rl_lr
        self.gamma = gamma
        self.entropy_coeff = float(entropy_coeff)
        # Architecture: linear (default) or 1-hidden-layer MLP when hidden is not None and > 0
        self.hidden: Optional[int] = int(hidden) if (hidden is not None and int(hidden) > 0) else None
        self.linear: nn.Linear | None = None
        self.net: nn.Sequential | None = None
        self._opt: Adam | None = None

    # ----- Feature extraction -----
    def _features(self, obs: Dict[str, Any]) -> List[float]:
        return features_from_obs(obs)

    def _ensure_net(self, feat_dim: int):
        # Lazily initialize the chosen head
        if self.hidden is not None:
            if self.net is None:
                self.net = nn.Sequential(
                    nn.Linear(feat_dim, self.hidden),
                    nn.ReLU(),
                    nn.Linear(self.hidden, self.action_n),
                )
                self._opt = Adam(self.net.parameters(), lr=self.lr)
        else:
            if self.linear is None:
                self.linear = nn.Linear(feat_dim, self.action_n)
                self._opt = Adam(self.linear.parameters(), lr=self.lr)

    def _logits(self, x: List[float]) -> List[float]:
        self._ensure_net(len(x))
        with torch.no_grad():
            tx = torch.tensor(x, dtype=torch.float32)
            if self.net is not None:
                logits = self.net(tx)
            else:
                assert self.linear is not None
                logits = self.linear(tx)
        return logits.tolist()

    def _softmax(self, z: List[float]) -> List[float]:
        m = max(z)
        exps = [math.exp(zi - m) for zi in z]
        s = sum(exps)
        if s <= 0:
            return [1.0 / self.action_n] * self.action_n
        return [e / s for e in exps]

    def dist(self, obs: Dict[str, Any]) -> List[float]:
        x = self._features(obs)
        self._ensure_net(len(x))
        with torch.no_grad():
            tx = torch.tensor(x, dtype=torch.float32)
            if self.net is not None:
                logits = self.net(tx)
            else:
                assert self.linear is not None
                logits = self.linear(tx)
            p = F.softmax(logits, dim=-1)
        return p.tolist()

    def act(self, obs: Dict[str, Any], valid_actions: List[int] | None = None, deterministic: bool = False) -> int:
        x = self._features(obs)
        self._ensure_net(len(x))
        with torch.no_grad():
            tx = torch.tensor(x, dtype=torch.float32)
            if self.net is not None:
                logits = self.net(tx)
            else:
                assert self.linear is not None
                logits = self.linear(tx)
            if valid_actions is not None:
                mask = torch.full_like(logits, -1e9)
                for a in valid_actions:
                    if 0 <= a < self.action_n:
                        mask[a] = 0.0
                logits = logits + mask
            p = F.softmax(logits, dim=-1)
            if deterministic:
                a = torch.argmax(p).item()
            else:
                a = torch.multinomial(p, num_samples=1).item()
        return int(a)

    def entropy(self, obs: Dict[str, Any]) -> float:
        p = self.dist(obs)
        ent = -sum(pi * math.log(pi + 1e-12) for pi in p)
        return ent / math.log(self.action_n)

    # ----- Updates -----
    def bc_update(self, batch: List[Dict[str, Any]]) -> float:
        if not batch:
            return 0.0
        # Build tensor batch
        X: List[List[float]] = []
        Y: List[int] = []
        for item in batch:
            X.append(self._features(item["obs"]))
            Y.append(int(item["act"]))
        x = torch.tensor(X, dtype=torch.float32)
        y = torch.tensor(Y, dtype=torch.long)
        self._ensure_net(x.shape[1])
        assert self._opt is not None
        self._opt.zero_grad()
        if self.net is not None:
            logits = self.net(x)
        else:
            assert self.linear is not None
            logits = self.linear(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        self._opt.step()
        return float(loss.item())

    def rl_update(self, replay, encoder):  # placeholder
        return 0.0

    # ----- Policy gradient (REINFORCE) -----
    def reinforce_update(self, traj: List[Dict[str, Any]]) -> float:
        if not traj:
            return 0.0
        # compute discounted returns
        G: List[float] = [0.0] * len(traj)
        g = 0.0
        for t in range(len(traj) - 1, -1, -1):
            g = float(traj[t].get("rew", 0.0)) + self.gamma * g
            G[t] = g
        # baseline = mean return
        b = sum(G) / max(1, len(G))
        # Build tensors
        X: List[List[float]] = []
        A: List[int] = []
        ADV: List[float] = []
        for t, step in enumerate(traj):
            X.append(self._features(step["obs"]))
            A.append(int(step["act"]))
            ADV.append(G[t] - b)
        x = torch.tensor(X, dtype=torch.float32)
        a = torch.tensor(A, dtype=torch.long)
        adv = torch.tensor(ADV, dtype=torch.float32)
        self._ensure_net(x.shape[1])
        assert self._opt is not None
        self._opt.zero_grad()
        if self.net is not None:
            logits = self.net(x)
        else:
            assert self.linear is not None
            logits = self.linear(x)
        logp = F.log_softmax(logits, dim=-1)
        p = F.softmax(logits, dim=-1)
        taken_logp = logp.gather(1, a.view(-1, 1)).squeeze(1)
        pg_loss = -(taken_logp * adv.detach()).mean()
        ent = -(p * logp).sum(dim=-1).mean()
        loss = pg_loss - float(self.entropy_coeff) * ent
        loss.backward()
        # Use RL lr for policy gradient step
        for g in self._opt.param_groups:
            g['lr'] = self.rl_lr
        self._opt.step()
        # restore supervised lr
        for g in self._opt.param_groups:
            g['lr'] = self.lr
        return float(loss.item())

    # ----- Serialization -----
    def state_dict(self) -> Dict[str, Any]:
        state: Dict[str, Any] = {"action_n": self.action_n, "lr": self.lr, "rl_lr": self.rl_lr, "gamma": self.gamma, "entropy_coeff": self.entropy_coeff}
        if self.net is not None:
            state["arch"] = "mlp"
            state["hidden"] = int(self.hidden or 0)
            # Save weights explicitly to remain JSON-serializable
            l0: nn.Linear = self.net[0]  # type: ignore[index]
            l2: nn.Linear = self.net[2]  # type: ignore[index]
            state["net.0.weight"] = l0.weight.detach().tolist()
            state["net.0.bias"] = l0.bias.detach().tolist()
            state["net.2.weight"] = l2.weight.detach().tolist()
            state["net.2.bias"] = l2.bias.detach().tolist()
        elif self.linear is not None:
            state["arch"] = "linear"
            state["linear.weight"] = self.linear.weight.detach().tolist()
            state["linear.bias"] = self.linear.bias.detach().tolist()
        return state

    def load_state(self, state: Dict[str, Any]):
        self.action_n = int(state.get("action_n", self.action_n))
        self.lr = float(state.get("lr", self.lr))
        self.rl_lr = float(state.get("rl_lr", self.rl_lr))
        self.gamma = float(state.get("gamma", self.gamma))
        self.entropy_coeff = float(state.get("entropy_coeff", self.entropy_coeff))
        arch = state.get("arch")
        # Prefer explicit arch if present
        if arch == "mlp" or (state.get("net.0.weight") is not None):
            # Build MLP with saved hidden size if available
            hidden = int(state.get("hidden", self.hidden or 32))
            w0 = state.get("net.0.weight")
            b0 = state.get("net.0.bias")
            w2 = state.get("net.2.weight")
            b2 = state.get("net.2.bias")
            if w0 is not None and b0 is not None and w2 is not None and b2 is not None:
                feat_dim = len(w0[0])
                self.hidden = hidden
                self._ensure_net(feat_dim)
                assert self.net is not None
                l0: nn.Linear = self.net[0]  # type: ignore[index]
                l2: nn.Linear = self.net[2]  # type: ignore[index]
                with torch.no_grad():
                    l0.weight.copy_(torch.tensor(w0, dtype=torch.float32))
                    l0.bias.copy_(torch.tensor(b0, dtype=torch.float32))
                    l2.weight.copy_(torch.tensor(w2, dtype=torch.float32))
                    l2.bias.copy_(torch.tensor(b2, dtype=torch.float32))
                return
        # Fallback: linear weights
        w = state.get("linear.weight")
        b = state.get("linear.bias")
        if w is not None and b is not None:
            self.hidden = None
            self._ensure_net(len(w[0]))
            assert self.linear is not None
            with torch.no_grad():
                self.linear.weight.copy_(torch.tensor(w, dtype=torch.float32))
                self.linear.bias.copy_(torch.tensor(b, dtype=torch.float32))
