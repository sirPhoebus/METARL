import numpy as np
from itertools import combinations
from typing import Sequence, Optional, Dict, Any

try:
    import torch
except ImportError:
    torch = None


def _to_1d(series: np.ndarray) -> np.ndarray:
    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        return arr.mean(axis=1)
    return arr.reshape(arr.shape[0], -1).mean(axis=1)


def _discretize(series: np.ndarray, bins: int) -> np.ndarray:
    data = _to_1d(series)
    if data.size == 0:
        return np.zeros(0, dtype=np.int32)
    if bins <= 1:
        return np.zeros_like(data, dtype=np.int32)
    quantiles = np.linspace(0.0, 1.0, bins + 1)[1:-1]
    edges = np.quantile(data, quantiles)
    edges = np.unique(edges)
    if edges.size == 0:
        edges = np.linspace(data.min(), data.max(), bins + 1)[1:-1]
    if edges.size == 0:
        return np.zeros_like(data, dtype=np.int32)
    return np.digitize(data, edges, right=False).astype(np.int32)


def _entropy_from_counts(counts: np.ndarray) -> float:
    total = counts.sum()
    if total <= 0:
        return 0.0
    probs = counts[counts > 0] / total
    return float(-np.sum(probs * np.log(probs)))


def _entropy(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    bins = int(values.max()) + 2
    counts, _ = np.histogram(values, bins=bins)
    return _entropy_from_counts(counts)


def _joint_entropy(x: np.ndarray, y: np.ndarray) -> float:
    if x.size == 0 or y.size == 0:
        return 0.0
    bins_x = int(x.max()) + 2
    bins_y = int(y.max()) + 2
    counts, _, _ = np.histogram2d(x, y, bins=[bins_x, bins_y])
    return _entropy_from_counts(counts)


def _mutual_information(x: np.ndarray, y: np.ndarray) -> float:
    if x.size == 0 or y.size == 0:
        return 0.0
    hx = _entropy(x)
    hy = _entropy(y)
    hxy = _joint_entropy(x, y)
    mi = hx + hy - hxy
    if mi < 0:
        mi = 0.0
    return mi


def _encode_joint(values: Sequence[np.ndarray], base: int) -> np.ndarray:
    stacked = np.vstack(values).astype(np.int32)
    if stacked.size == 0:
        return np.zeros(0, dtype=np.int32)
    clipped = np.clip(stacked, 0, base - 1)
    dims = [base] * clipped.shape[0]
    return np.ravel_multi_index(clipped, dims=dims)


def _pair_synergy(x_now: np.ndarray, y_now: np.ndarray, x_future: np.ndarray, y_future: np.ndarray, bins: int) -> float:
    if x_now.size == 0 or y_now.size == 0:
        return 0.0
    source_joint = _encode_joint([x_now, y_now], bins)
    target_joint = _encode_joint([x_future, y_future], bins)
    i_joint = _mutual_information(source_joint, target_joint)
    i_x = _mutual_information(x_now, target_joint)
    i_y = _mutual_information(y_now, target_joint)
    redundancy = min(i_x, i_y)
    synergy = i_joint - i_x - i_y + redundancy
    if synergy < 0:
        synergy = 0.0
    return synergy


def _coalition_gain(sources: Sequence[np.ndarray], target: np.ndarray, bins: int) -> float:
    if not sources:
        return 0.0
    joint = _encode_joint(sources, bins)
    best = 0.0
    for r in range(1, len(sources)):
        for subset in combinations(range(len(sources)), r):
            subset_joint = _encode_joint([sources[i] for i in subset], bins)
            score = _mutual_information(subset_joint, target)
            if score > best:
                best = score
    full = _mutual_information(joint, target)
    gain = full - best
    if gain < 0:
        gain = 0.0
    return gain


def practical_synergy(macro: np.ndarray, parts: Sequence[np.ndarray], lag: int = 1, bins: int = 2) -> Optional[float]:
    macro_disc = _discretize(macro, bins)
    if macro_disc.size <= lag:
        return None
    target = macro_disc[lag:]
    source_macro = macro_disc[:-lag]
    total = _mutual_information(source_macro, target)
    for part in parts:
        part_disc = _discretize(part, bins)
        if part_disc.size <= lag:
            continue
        total -= _mutual_information(part_disc[:-lag], target)
    return total


def emergence_capacity(parts: Sequence[np.ndarray], lag: int = 1, bins: int = 2) -> Optional[float]:
    disc_parts = [ _discretize(p, bins) for p in parts ]
    candidates = []
    for i, j in combinations(range(len(disc_parts)), 2):
        xi = disc_parts[i]
        xj = disc_parts[j]
        if xi.size <= lag or xj.size <= lag:
            continue
        xi_now = xi[:-lag]
        xj_now = xj[:-lag]
        xi_future = xi[lag:]
        xj_future = xj[lag:]
        syn = _pair_synergy(xi_now, xj_now, xi_future, xj_future, bins)
        candidates.append(syn)
    if not candidates:
        return None
    return float(np.median(candidates))


def coalition_synergy(parts: Sequence[np.ndarray], macro: np.ndarray, lag: int = 1, bins: int = 2) -> Optional[float]:
    if not parts:
        return None
    target = _discretize(macro, bins)
    if target.size <= lag:
        return None
    target_future = target[lag:]
    disc_parts = []
    for part in parts:
        disc = _discretize(part, bins)
        if disc.size <= lag:
            return None
        disc_parts.append(disc[:-lag])
    gains = []
    for combo in combinations(range(len(disc_parts)), min(3, len(disc_parts))):
        sources = [disc_parts[i] for i in combo]
        gain = _coalition_gain(sources, target_future, bins)
        gains.append(gain)
    if not gains:
        return None
    return float(np.median(gains))


class EmergenceTracker:
    def __init__(self, lag: int = 1, bins: int = 2):
        self.lag = lag
        self.bins = bins
        self._plan: list[np.ndarray] = []
        self._reason: list[np.ndarray] = []
        self._comm: list[np.ndarray] = []

    def reset(self) -> None:
        self._plan.clear()
        self._reason.clear()
        self._comm.clear()

    def update(self, plan_vector: Any, reason_vector: Any, comm_signal: Any) -> None:
        plan_np = self._to_numpy(plan_vector)
        reason_np = self._to_numpy(reason_vector)
        comm_np = self._to_numpy(comm_signal)
        if plan_np.size > 0:
            self._append_rows(self._plan, plan_np)
        if reason_np.size > 0:
            self._append_rows(self._reason, reason_np)
        if comm_np.size > 0:
            self._append_rows(self._comm, comm_np)

    def metrics(self) -> Dict[str, float]:
        if not self._comm or len(self._plan) == 0 or len(self._reason) == 0:
            return {}
        macro = np.stack(self._comm, axis=0)
        parts = [np.stack(self._plan, axis=0), np.stack(self._reason, axis=0)]
        results: Dict[str, float] = {}
        ps = practical_synergy(macro, parts, lag=self.lag, bins=self.bins)
        if ps is not None:
            results['practical_synergy'] = ps
        if len(parts) >= 2:
            cap = emergence_capacity(parts, lag=self.lag, bins=self.bins)
            if cap is not None:
                results['emergence_capacity'] = cap
        coal = coalition_synergy(parts, macro, lag=self.lag, bins=self.bins)
        if coal is not None:
            results['coalition_synergy'] = coal
        return results

    @staticmethod
    def _append_rows(storage: list[np.ndarray], arr: np.ndarray) -> None:
        if arr.ndim == 1:
            storage.append(arr.copy())
            return
        for row in arr:
            storage.append(np.asarray(row, dtype=np.float64))

    @staticmethod
    def _to_numpy(data: Any) -> np.ndarray:
        if data is None:
            return np.zeros(0, dtype=np.float64)
        if torch is not None and isinstance(data, torch.Tensor):  # pragma: no branch
            return data.detach().cpu().numpy()
        arr = np.asarray(data)
        if arr.ndim == 0:
            return arr.reshape(1)
        return arr
