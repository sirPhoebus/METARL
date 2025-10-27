class Curriculum:
    LEVEL_TASK = {
        0: "tier0_gridworld",
        1: "tier1_keydoor",
    }

    def __init__(self, max_level: int = 1, window: int = 5, up_thresh: float = 0.8, down_thresh: float = 0.2):
        self.level = 0
        self.max_level = max_level
        self.window = window
        self.up_thresh = up_thresh
        self.down_thresh = down_thresh
        self._recent: list[float] = []
        # Sub-curriculum per level
        self.sub_phase: dict[int, int] = {1: 0}

    def sample(self, level: int = None):
        lvl = self.level if level is None else level
        name = self.LEVEL_TASK.get(lvl, "tier0_gridworld")
        return {"name": name, "level": lvl}

    def update(self, success_rate: float):
        self._recent.append(float(success_rate))
        if len(self._recent) > self.window:
            self._recent.pop(0)
        if len(self._recent) >= self.window:
            avg = sum(self._recent) / self.window
            if avg >= self.up_thresh and self.level < self.max_level:
                self.level += 1
                self._recent.clear()
            elif avg <= self.down_thresh and self.level > 0:
                self.level = max(0, self.level - 1)
                self._recent.clear()
        # Sub-phase progression for level 1 (KeyDoor)
        if self.level == 1 and len(self._recent) >= self.window:
            avg = sum(self._recent) / self.window
            phase = self.sub_phase.get(1, 0)
            if avg >= self.up_thresh and phase < 3:
                self.sub_phase[1] = phase + 1
                self._recent.clear()
            elif avg <= self.down_thresh and phase > 0:
                self.sub_phase[1] = phase - 1
                self._recent.clear()

    def advance(self, domain=None):
        self.level = min(self.max_level, self.level + 1)

    def regress(self, domain=None):
        self.level = max(0, self.level - 1)

    def get_level_config(self, level: int) -> dict:
        if level != 1:
            return {}
        phase = self.sub_phase.get(1, 0)
        # Phase definitions for KeyDoor
        # 0: near key, no walls; 1: normal start; 2: walls light; 3: walls heavier
        if phase == 0:
            return {"near_key": True, "wall_density": 0.0}
        if phase == 1:
            return {"near_key": False, "wall_density": 0.0}
        if phase == 2:
            return {"near_key": False, "wall_density": 0.08}
        if phase >= 3:
            return {"near_key": False, "wall_density": 0.15}
        return {}
