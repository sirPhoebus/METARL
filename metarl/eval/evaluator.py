from typing import Any, Dict
import os
import time
import shutil
from metarl.logging.recorder import EpisodeRecorder


class Evaluator:
    def run(
        self,
        policy,
        env_ctor_or_env: Any,
        n_episodes: int = 5,
        *,
        record_failures: bool = False,
        record_dir: str | None = None,
        tag: str | None = None,
        max_steps: int = 1000,
        deterministic: bool = True,
    ) -> Dict[str, Any]:
        """Run simple evaluation on the provided env.

        env_ctor_or_env: either an environment instance with reset/step, or a callable that returns a new one.
        """
        success = 0
        # Prepare recording base dir if requested
        base_dir = None
        if record_failures:
            if record_dir is None:
                ts = time.strftime("%Y%m%d_%H%M%S")
                base_dir = os.path.join("runs", f"generalization_{ts}")
            else:
                base_dir = record_dir
            os.makedirs(base_dir, exist_ok=True)

        for ep in range(n_episodes):
            env = env_ctor_or_env() if callable(env_ctor_or_env) else env_ctor_or_env
            s = env.reset()
            done = s["done"]
            steps = 0
            final_rew = 0.0

            rec = None
            if record_failures and base_dir is not None:
                # Each episode gets its own recorder under base_dir
                rec = EpisodeRecorder(base_dir, ep, tag=(tag or "eval"))
                # Record initial frame if available
                rec.add_frame(s.get("frame"), caption="t=0 init")

            while not done:
                mask = None
                if isinstance(s, dict) and isinstance(s.get("info"), dict):
                    mask = s["info"].get("valid_actions")
                a = policy.act(s["obs"], valid_actions=mask, deterministic=deterministic)
                ns = env.step(a)
                final_rew = ns.get("reward", 0.0)

                if rec is not None:
                    pos = None
                    try:
                        pos = ns.get("obs", {}).get("pos")
                    except Exception:
                        pos = None
                    blocked = None
                    try:
                        blocked = ns.get("info", {}).get("blocked")
                    except Exception:
                        blocked = None
                    cap = f"a={a} r={final_rew:.2f} pos={pos}"
                    if blocked:
                        cap += " blocked=1"
                    rec.add_frame(ns.get("frame"), caption=cap)

                s = ns
                done = ns["done"]
                steps += 1
                if steps > max_steps:  # guard
                    break

            # Success if reached goal (via env attributes) or got positive terminal reward
            reached_goal = False
            if hasattr(env, "goal") and hasattr(env, "pos"):
                reached_goal = (getattr(env, "pos") == getattr(env, "goal"))
            ep_success = (reached_goal or final_rew > 0.0)
            success += 1 if ep_success else 0

            # Handle recordings: keep only failing episodes
            if rec is not None:
                try:
                    if ep_success:
                        # Remove successful episode folder to keep only failures
                        if os.path.isdir(rec.ep_dir):
                            shutil.rmtree(rec.ep_dir, ignore_errors=True)
                    else:
                        rec.finalize()
                except Exception:
                    pass

        return {"success_rate": success / max(1, n_episodes), **({"record_dir": base_dir} if record_failures else {})}
