from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import dataclass
from typing import Optional, Any, Dict, List, Tuple

# Ensure project root is on sys.path when run as a script (python bridge/ws_server.py)
_HERE = os.path.dirname(__file__)
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

try:
    import websockets  # type: ignore
except Exception as e:  # pragma: no cover
    raise SystemExit(
        "The 'websockets' package is required. Install with: pip install websockets"
    )

from memory.belief_map import BeliefMap
from planning.map_planner import MapPlanner
from safety.guardrails import ActionGuard


ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT", "WAIT", "INTERACT"]


@dataclass
class Session:
    grid_size: int
    num_keys: int
    fog_of_war: bool
    belief: BeliefMap
    planner: MapPlanner
    guard: ActionGuard

    @staticmethod
    def from_hello(hello: Dict[str, Any]) -> "Session":
        n = int(hello.get("grid_size", 20))
        k = int(hello.get("num_keys", 0))
        fow = bool(hello.get("fog_of_war", False))
        belief = BeliefMap(n=n, num_keys=k)
        planner = MapPlanner(belief)
        guard = ActionGuard()
        return Session(n, k, fow, belief, planner, guard)

    def reset(self):
        self.belief = BeliefMap(n=self.grid_size, num_keys=self.num_keys)
        self.planner = MapPlanner(self.belief)
        self.guard = ActionGuard()

    def _agent_pos_from_obs(self, obs: List[float]) -> Tuple[int, int]:
        # First N*N one-hot chunk is agent position
        N = self.grid_size * self.grid_size
        mx = -1.0
        arg = 0
        for i in range(N):
            v = obs[i]
            if v > mx:
                mx = v
                arg = i
        return (arg % self.grid_size, arg // self.grid_size)

    def decide_action(self, obs: List[float]) -> Dict[str, Any]:
        # Update belief from masked obs
        try:
            self.belief.update_from_obs(obs)
        except Exception:
            # best effort even if shape mismatch
            pass
        # Compute agent pos
        agent_pos = self._agent_pos_from_obs(obs)
        # Ask the planner
        a_idx = self.planner.next_action(agent_pos)
        # Guardrails: avoid immediate reversals; fall back to WAIT if vetoed
        if not self.guard.allowed(a_idx):
            a_idx = 4
        self.guard.record(a_idx)
        obj = getattr(self.planner, 'last_obj', None)
        return {
            "type": "act",
            "action": int(a_idx),
            "action_name": ACTIONS[int(a_idx)],
            "explain": {"objective": obj or "", "notes": ""},
        }


async def handle_client(ws: "websockets.WebSocketServerProtocol"):
    session: Optional[Session] = None
    try:
        peer = getattr(ws, 'remote_address', None)
        print(f"[ws] client connected: {peer}")
        async for msg in ws:
            try:
                data = json.loads(msg)
            except Exception:
                await ws.send(json.dumps({"type": "error", "error": "invalid_json"}))
                continue
            mtype = data.get("type")
            print(f"[ws] <- {mtype}")

            if mtype == "hello":
                session = Session.from_hello(data)
                await ws.send(json.dumps({
                    "type": "hello_ack",
                    "actions": ACTIONS,
                    "ok": True,
                }))
                print("[ws] -> hello_ack")
                continue

            if session is None:
                await ws.send(json.dumps({"type": "error", "error": "no_session_send_hello_first"}))
                continue

            if mtype == "reset":
                session.reset()
                await ws.send(json.dumps({"type": "reset_ack", "ok": True}))
                print("[ws] -> reset_ack")
                continue

            if mtype == "observe_step":
                obs = data.get("obs")
                if not isinstance(obs, list):
                    await ws.send(json.dumps({"type": "error", "error": "obs_missing_or_wrong_type"}))
                    continue
                # Debug: print obs length occasionally
                if (data.get("t") or 0) % 50 == 0:
                    print(f"[ws] observe_step t={data.get('t')} len(obs)={len(obs)}")
                reply = session.decide_action(obs)
                await ws.send(json.dumps(reply))
                # print action for tracing
                try:
                    print(f"[ws] -> act {reply['action_name']}")
                except Exception:
                    pass
                # Optionally reset internal session state if done
                if bool(data.get("done", False)):
                    session.reset()
                continue

            if mtype == "goodbye":
                await ws.send(json.dumps({"type": "goodbye_ack"}))
                try:
                    await ws.close()
                finally:
                    break

            await ws.send(json.dumps({"type": "error", "error": f"unknown_type:{mtype}"}))

    except websockets.ConnectionClosedOK:
        print("[ws] client closed (OK)")
    except websockets.ConnectionClosedError:
        print("[ws] client closed (Error)")


async def main(host: str = "localhost", port: int = 8765):
    print(f"[ws] Listening on ws://{host}:{port}")
    async with websockets.serve(handle_client, host, port, ping_interval=20, ping_timeout=20):
        await asyncio.Future()  # run forever


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
