from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch

try:
    import deepmind_lab as lab
except Exception as e:  # pragma: no cover
    lab = None  # Allows import of this module without DMLab installed

from .adapter import GameAdapter


@dataclass
class DMLabConfig:
    level: str = 'nav_maze_random_goal_01'
    width: int = 84
    height: int = 84
    frame_skip: int = 4
    seed: Optional[int] = 0
    grayscale: bool = True
    num_stack: int = 4
    include_last_action: bool = True
    include_velocity: bool = True


class DeepMindLabAdapter(GameAdapter):
    """Adapter that exposes a DeepMind Lab environment via the GameAdapter API.

    Observation: RGB frame downscaled by DMLab to (H, W, 3), flattened and normalized to [0,1].
    Actions: a small discrete set mapped onto DMLab's action_spec controls.
    """

    def __init__(self, cfg: Optional[DMLabConfig] = None):
        if lab is None:
            raise RuntimeError('deepmind_lab is not installed in this environment.')
        self.cfg = cfg or DMLabConfig()
        # Request RGB and optionally velocities
        self._obs_keys = ['RGB_INTERLEAVED']
        if self.cfg.include_velocity:
            for k in ('VEL.TRANS', 'VEL.ROT'):
                if k not in self._obs_keys:
                    self._obs_keys.append(k)
        self._env = lab.Lab(
            self.cfg.level,
            self._obs_keys,
            dict(width=str(self.cfg.width), height=str(self.cfg.height))
        )
        # Build action map from action_spec
        self._spec = self._env.action_spec()
        self._neutral = np.zeros(len(self._spec), dtype=np.intc)
        self._actions, self._action_arrays = self._build_discrete_actions()
        self._last_obs = None
        self._last_action_onehot = torch.zeros(len(self._actions), dtype=torch.float32)
        from collections import deque
        self._frames = deque(maxlen=max(1, self.cfg.num_stack))
        self._last_vel_trans = np.zeros(3, dtype=np.float32)
        self._last_vel_rot = np.zeros(3, dtype=np.float32)

    @property
    def stimulus_dim(self) -> int:
        c = 1 if self.cfg.grayscale else 3
        base = self.cfg.width * self.cfg.height * c * max(1, self.cfg.num_stack)
        la = len(self._actions) if self.cfg.include_last_action else 0
        vel = 6 if self.cfg.include_velocity else 0
        return base + la + vel

    @property
    def actions(self) -> List[str]:
        return list(self._actions)

    def reset(self) -> torch.Tensor:
        seed = self.cfg.seed if self.cfg.seed is not None else None
        if seed is not None:
            self._env.reset(seed=seed)
        else:
            self._env.reset()
        self._last_obs = self._get_obs()
        # Initialize frame stack with the first processed frame
        self._frames.clear()
        f = self._process_frame(self._last_obs)
        for _ in range(max(1, self.cfg.num_stack)):
            self._frames.append(f)
        self._last_action_onehot.zero_()
        self._last_vel_trans[:] = 0
        self._last_vel_rot[:] = 0
        return self._stacked_stimulus()

    def observe(self) -> torch.Tensor:
        if self._last_obs is None:
            return self.reset()
        return self._stacked_stimulus()

    def act(self, action_index: int) -> Tuple[torch.Tensor, float, bool, dict]:
        arr = self._action_arrays[action_index]
        reward = self._env.step(arr, num_steps=int(self.cfg.frame_skip))
        running = self._env.is_running()
        if running:
            self._last_obs = self._get_obs()
            # Update stack
            f = self._process_frame(self._last_obs)
            self._frames.append(f)
        done = not running
        info: Dict = {}
        # Update last action one-hot
        if self.cfg.include_last_action:
            self._last_action_onehot.zero_()
            if 0 <= action_index < len(self._actions):
                self._last_action_onehot[action_index] = 1.0
        return self._stacked_stimulus(), float(reward), bool(done), info

    def to_stimulus(self, obs: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(obs, np.ndarray):
            x = torch.from_numpy(obs)
        else:
            x = obs
        # Expect HxWx3 uint8
        if x.dtype != torch.float32:
            x = x.to(torch.float32)
        x = x / 255.0
        if self.cfg.grayscale:
            # Convert HxWx3 to HxW using standard luma weights
            if x.numel() == self.cfg.width * self.cfg.height * 3:
                x = x.view(self.cfg.height, self.cfg.width, 3)
            w = torch.tensor([0.299, 0.587, 0.114], dtype=x.dtype, device=x.device)
            g = (x * w).sum(dim=-1)
            return g.flatten()
        return x.flatten()

    def _process_frame(self, frame: np.ndarray) -> torch.Tensor:
        return self.to_stimulus(frame)

    def _stacked_stimulus(self) -> torch.Tensor:
        # Concatenate stacked frames and optional last-action one-hot
        if len(self._frames) == 0 and self._last_obs is not None:
            self._frames.append(self._process_frame(self._last_obs))
        frames = list(self._frames)
        # Pad if necessary
        while len(frames) < max(1, self.cfg.num_stack):
            frames.insert(0, torch.zeros_like(frames[0]))
        x = torch.cat(frames, dim=0)
        if self.cfg.include_last_action:
            x = torch.cat([x, self._last_action_onehot.to(x.dtype)], dim=0)
        if self.cfg.include_velocity:
            v = torch.from_numpy(np.concatenate([self._last_vel_trans, self._last_vel_rot], axis=0))
            x = torch.cat([x, v.to(x.dtype)], dim=0)
        return x

    def _get_obs(self) -> np.ndarray:
        o = self._env.observations()
        rgb = o['RGB_INTERLEAVED']  # HxWx3 uint8
        if self.cfg.include_velocity:
            self._last_vel_trans = np.array(o.get('VEL.TRANS', np.zeros(3, dtype=np.float32)), dtype=np.float32)
            self._last_vel_rot = np.array(o.get('VEL.ROT', np.zeros(3, dtype=np.float32)), dtype=np.float32)
        return rgb

    # Convenience accessor for visualization/recording
    def get_last_rgb(self) -> Optional[np.ndarray]:
        return None if self._last_obs is None else np.array(self._last_obs, copy=False)

    def get_velocity(self) -> np.ndarray:
        return np.concatenate([self._last_vel_trans, self._last_vel_rot], axis=0).astype(np.float32)

    def _build_discrete_actions(self) -> Tuple[List[str], List[np.ndarray]]:
        """Define a small discrete action set composed from DMLab controls.

        We inspect action_spec entries by name and build +/- unit steps for movement and look.
        """
        names = [a['name'] for a in self._spec]

        def zero() -> np.ndarray:
            return np.copy(self._neutral)

        # Helper to set a control by name to a value
        def set_ctrl(arr: np.ndarray, ctrl_name: str, val: int):
            if ctrl_name in names:
                idx = names.index(ctrl_name)
                lo, hi = self._spec[idx]['min'], self._spec[idx]['max']
                v = int(np.clip(val, lo, hi))
                arr[idx] = v

        action_list: List[str] = []
        arrays: List[np.ndarray] = []

        # Common control names in DMLab
        MOVE = 'MOVE_FORWARD_BACK' if 'MOVE_FORWARD_BACK' in names else ('MOVE_BACK_FORWARD' if 'MOVE_BACK_FORWARD' in names else None)
        STRAFE = 'STRAFE_LEFT_RIGHT' if 'STRAFE_LEFT_RIGHT' in names else None
        LOOK_X = 'LOOK_LEFT_RIGHT' if 'LOOK_LEFT_RIGHT' in names else None
        LOOK_Y = 'LOOK_UP_DOWN' if 'LOOK_UP_DOWN' in names else None
        JUMP = 'JUMP' if 'JUMP' in names else None

        # No-op
        a = zero(); action_list.append('NOOP'); arrays.append(a)
        # Forward / Back
        if MOVE is not None:
            a = zero(); set_ctrl(a, MOVE, +1); action_list.append('FORWARD'); arrays.append(a)
            a = zero(); set_ctrl(a, MOVE, -1); action_list.append('BACK'); arrays.append(a)
        # Strafe
        if STRAFE is not None:
            a = zero(); set_ctrl(a, STRAFE, -1); action_list.append('LEFT'); arrays.append(a)
            a = zero(); set_ctrl(a, STRAFE, +1); action_list.append('RIGHT'); arrays.append(a)
        # Look (small increments)
        if LOOK_X is not None:
            a = zero(); set_ctrl(a, LOOK_X, +20); action_list.append('TURN_RIGHT'); arrays.append(a)
            a = zero(); set_ctrl(a, LOOK_X, -20); action_list.append('TURN_LEFT'); arrays.append(a)
        if LOOK_Y is not None:
            a = zero(); set_ctrl(a, LOOK_Y, +10); action_list.append('LOOK_UP'); arrays.append(a)
            a = zero(); set_ctrl(a, LOOK_Y, -10); action_list.append('LOOK_DOWN'); arrays.append(a)
        if JUMP is not None:
            a = zero(); set_ctrl(a, JUMP, 1); action_list.append('JUMP'); arrays.append(a)

        # Composite arc motions for smoother navigation
        if MOVE is not None and LOOK_X is not None:
            a = zero(); set_ctrl(a, MOVE, +1); set_ctrl(a, LOOK_X, +15); action_list.append('FORWARD_TURN_RIGHT'); arrays.append(a)
            a = zero(); set_ctrl(a, MOVE, +1); set_ctrl(a, LOOK_X, -15); action_list.append('FORWARD_TURN_LEFT'); arrays.append(a)

        # Ensure at least some actions exist
        if len(action_list) == 1:  # only NOOP
            # Fallback: create a generic forward if possible, else a noop repeated
            a = zero();
            if len(self._spec) > 0:
                a[0] = 1
                action_list.append('ACT0_POS'); arrays.append(a)
            else:
                action_list.append('NOOP2'); arrays.append(zero())

        return action_list, arrays
