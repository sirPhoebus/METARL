from typing import Dict, Any, List
import math
import json
import os


class Orchestrator:
    """Simple LinUCB contextual bandit for strategy selection.

    Maintains A_inv and b for each action using Sherman-Morrison updates.
    """

    ACTIONS = [
        "BC",
        "RL+Curiosity",
        "SSL-only",
        "Ask-Teacher",
        "Curriculum Advance",
        "Curriculum Regress",
    ]

    def __init__(self, alpha: float = 2.0, d: int = 9, lam: float = 1.0):
        self.alpha = alpha
        self.d = d
        self.lam = lam
        # Per-action A_inv (dxd) and b (dx1)
        self.A_inv = {a: self._identity(d, 1.0 / lam) for a in self.ACTIONS}
        self.b = {a: [0.0] * d for a in self.ACTIONS}
        self._last_action = None
        self._state_path = os.path.join("metarl", "model_registry", "orchestrator.json")

    def _identity(self, n: int, scale: float = 1.0) -> List[List[float]]:
        return [[(scale if i == j else 0.0) for j in range(n)] for i in range(n)]

    def _matvec(self, M: List[List[float]], v: List[float]) -> List[float]:
        return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]

    def _dot(self, a: List[float], b: List[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def _outer(self, v: List[float], u: List[float]) -> List[List[float]]:
        return [[v[i] * u[j] for j in range(len(u))] for i in range(len(v))]

    def _mat_sub(self, A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
        n, m = len(A), len(A[0])
        return [[A[i][j] - B[i][j] for j in range(m)] for i in range(n)]

    def _sherman_morrison(self, A_inv: List[List[float]], x: List[float]) -> List[List[float]]:
        # A' = A + x x^T  => A_inv' = A_inv - (A_inv x x^T A_inv) / (1 + x^T A_inv x)
        Ainv_x = self._matvec(A_inv, x)
        denom = 1.0 + self._dot(x, Ainv_x)
        num = self._outer(Ainv_x, Ainv_x)
        correction = [[num[i][j] / denom for j in range(len(x))] for i in range(len(x))]
        return self._mat_sub(A_inv, correction)

    def _ctx_to_x(self, ctx: Dict[str, Any]) -> List[float]:
        # Feature vector: [bias, competence, level, steps_scaled, novelty, delta_rate, slope, interpret, consistency]
        bias = 1.0
        comp = float(ctx.get("competence", 0.0))
        level = float(ctx.get("level", 0))
        steps = float(ctx.get("global_step", 0))
        steps_scaled = steps / 100.0
        novelty = float(ctx.get("semantic_novelty", 0.0))
        delta_rate = float(ctx.get("delta_event_rate", 0.0))
        slope = float(ctx.get("competence_slope", 0.0))
        interpret = float(ctx.get("interpretability", 0.0))
        consistency = float(ctx.get("consistency", 0.0))
        x = [bias, comp, level, steps_scaled, novelty, delta_rate, slope, interpret, consistency]
        if len(x) != self.d:
            # Truncate or pad
            x = (x + [0.0] * self.d)[: self.d]
        return x

    def pick(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        x = self._ctx_to_x(ctx)
        best_a, best_p = None, -float("inf")
        for a in self.ACTIONS:
            theta = self._matvec(self.A_inv[a], self.b[a])  # A_inv b
            mean = self._dot(theta, x)
            # UCB term: sqrt(x^T A_inv x)
            Ainv_x = self._matvec(self.A_inv[a], x)
            ucb = math.sqrt(max(0.0, self._dot(x, Ainv_x)))
            p = mean + self.alpha * ucb
            if p > best_p:
                best_p, best_a = p, a
        self._last_action = best_a
        level = ctx.get("level", 0)
        return {"strategy": best_a, "level": level}

    def learn(self, ctx: Dict[str, Any], reward: float, costs: Dict[str, Any], safety: Dict[str, Any]):
        if self._last_action is None:
            return
        x = self._ctx_to_x(ctx)
        # Update A_inv and b with reward
        a = self._last_action
        self.A_inv[a] = self._sherman_morrison(self.A_inv[a], x)
        # b <- b + r x
        self.b[a] = [self.b[a][i] + reward * x[i] for i in range(self.d)]

    # ---- Persistence ----
    def state_dict(self) -> Dict[str, Any]:
        return {
            "alpha": self.alpha,
            "d": self.d,
            "lam": self.lam,
            "A_inv": self.A_inv,
            "b": self.b,
        }

    def load_state(self, state: Dict[str, Any]):
        self.alpha = float(state.get("alpha", self.alpha))
        saved_d = int(state.get("d", self.d))
        self.lam = float(state.get("lam", self.lam))
        A_inv = state.get("A_inv")
        b = state.get("b")
        if A_inv and b and saved_d == self.d:
            self.A_inv = A_inv
            self.b = b
        else:
            # Reinitialize for new dimensionality, best-effort to reuse
            self.A_inv = {a: self._identity(self.d, 1.0 / self.lam) for a in self.ACTIONS}
            self.b = {a: [0.0] * self.d for a in self.ACTIONS}

    def load_from_disk(self) -> bool:
        try:
            with open(self._state_path, "r", encoding="utf-8") as f:
                self.load_state(json.load(f))
            return True
        except Exception:
            return False

    def save_to_disk(self) -> None:
        os.makedirs(os.path.dirname(self._state_path), exist_ok=True)
        with open(self._state_path, "w", encoding="utf-8") as f:
            json.dump(self.state_dict(), f)
