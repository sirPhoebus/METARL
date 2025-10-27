import threading
import time
import os
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

# Ensure repo root is on sys.path whether launched from root or elsewhere
THIS_DIR = os.path.dirname(__file__)
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from flask import Flask, request, jsonify, Response

from metarl.policy.policy import Policy
from metarl.envs.gridworld import GridWorld
from metarl.envs.keydoor import KeyDoor
from metarl.imitation.teacher import Teacher


app = Flask(__name__)


class RunState:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.frames: List[Tuple[str, str]] = []  # (frame_b64, caption)
        self.step = 0
        self.done = True
        self.thread: Optional[threading.Thread] = None
        self.env_cfg: Dict[str, Any] = {}


RUN = RunState()


def make_env(cfg: Dict[str, Any]):
    env_type = cfg.get("env", "KeyDoor")
    size = int(cfg.get("size", 5))
    max_steps = int(cfg.get("max_steps", max(50, size * size * 2)))
    if env_type == "GridWorld":
        start = tuple(cfg.get("start", (0, 0)))
        env = GridWorld(size=size, max_steps=max_steps, start=start)
        return env
    else:
        start = tuple(cfg.get("start", (0, 0)))
        key_pos = tuple(cfg.get("key_pos", (1, 1)))
        door_pos = tuple(cfg.get("door_pos", (size - 2, size - 2)))
        walls_in: List[List[int]] | List[Tuple[int, int]] | Set[Tuple[int, int]] = cfg.get("walls", [])  # type: ignore[assignment]
        walls: Set[Tuple[int, int]] = set()
        for w in walls_in:
            if isinstance(w, (list, tuple)) and len(w) == 2:
                walls.add((int(w[0]), int(w[1])))
        env = KeyDoor(size=size, max_steps=max_steps, key_pos=key_pos, door_pos=door_pos, start=start, walls=walls)
        return env


def _manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return abs(int(a[0]) - int(b[0])) + abs(int(a[1]) - int(b[1]))


def runner(policy: Policy, cfg: Dict[str, Any]):
    env = make_env(cfg)
    s = env.reset()
    with RUN.lock:
        RUN.frames = [(s.get("frame", ""), "t=0 init")]
        RUN.step = 0
        RUN.done = False
    steps = 0
    # animate ~5 fps
    delay = float(cfg.get("delay", 0.2))
    epsilon = float(cfg.get("epsilon", 0.0))
    explore = bool(cfg.get("explore", False))
    teacher_assist = bool(cfg.get("teacher_assist", False))
    stuck_horizon = int(cfg.get("stuck_steps", 10))
    visited: Set[Tuple[int, int, bool]] = set()  # (x,y,has_key)
    stuck_count = 0
    last_prog_metric: Optional[int] = None
    teacher = Teacher() if teacher_assist else None
    force_pickup = bool(cfg.get("force_pickup", True))
    while True:
        with RUN.lock:
            if not RUN.running:
                break
        if s.get("done"):
            with RUN.lock:
                RUN.done = True
            break
        valid = s.get("info", {}).get("valid_actions") if isinstance(s.get("info"), dict) else None
        # Exploration/assistance policy
        a = None
        try:
            pos = tuple(s.get("obs", {}).get("pos", (0, 0)))  # type: ignore[assignment]
            has_key = bool(s.get("obs", {}).get("has_key", False))
            # If on key and not holding it, optionally force pickup for responsiveness
            if env.__class__.__name__ == "KeyDoor" and force_pickup:
                kpos = tuple(s.get("obs", {}).get("key_pos", pos))  # type: ignore[assignment]
                if (not has_key) and (tuple(pos) == tuple(kpos)) and (valid and 4 in valid):
                    a = 4
                    # fall through to step
            # Progress metric: Manhattan to key (if no key) else to goal
            if env.__class__.__name__ == "KeyDoor":
                tgt = tuple(s.get("obs", {}).get("key_pos", pos)) if not has_key else tuple(s.get("obs", {}).get("goal", pos))  # type: ignore[assignment]
            else:
                tgt = tuple(s.get("obs", {}).get("goal", pos))  # type: ignore[assignment]
            metric = _manhattan(pos, tgt)
            if last_prog_metric is None:
                last_prog_metric = metric
                stuck_count = 0
            else:
                if metric < last_prog_metric:
                    stuck_count = 0
                else:
                    stuck_count += 1
                last_prog_metric = metric
            visited.add((int(pos[0]), int(pos[1]), has_key))
        except Exception:
            pass

        import random as _r
        # Teacher assist if stuck
        if teacher is not None and stuck_count >= stuck_horizon:
            try:
                a = int(teacher.act_for_obs(env, s["obs"]))  # type: ignore[arg-type]
            except Exception:
                a = None

        # Epsilon-greedy novelty exploration
        if a is None and explore and _r.random() < max(0.0, min(1.0, epsilon)) and valid:
            # Prefer actions that lead to unvisited (x,y,has_key)
            cand = []
            for act in valid:
                if act in (0,1,2,3):
                    dx, dy = env.ACTIONS.get(act, (0,0))  # type: ignore[attr-defined]
                    # Predict next pos (bounds handled by envs)
                    nx = max(0, min(env.size-1, env.pos[0] + dx))  # type: ignore[attr-defined]
                    ny = max(0, min(env.size-1, env.pos[1] + dy))  # type: ignore[attr-defined]
                    key_state = bool(s.get("obs", {}).get("has_key", False))
                    if (nx, ny, key_state) not in visited:
                        cand.append(act)
            if not cand:
                cand = list(valid)
            if cand:
                a = int(_r.choice(cand))

        if a is None:
            a = policy.act(s["obs"], valid_actions=valid)
        ns = env.step(a)
        cap = f"a={a} r={ns.get('reward',0):.2f} pos={ns.get('obs',{}).get('pos')}"
        if isinstance(ns.get("info"), dict) and ns["info"].get("blocked"):
            cap += " blocked=1"
        with RUN.lock:
            RUN.frames.append((ns.get("frame", ""), cap))
            RUN.step += 1
            RUN.done = bool(ns.get("done"))
        s = ns
        steps += 1
        if steps > int(cfg.get("max_steps", 400)):
            with RUN.lock:
                RUN.done = True
            break
        time.sleep(delay)
    with RUN.lock:
        RUN.running = False


@app.get("/")
def index() -> Response:
    html = """
<!DOCTYPE html>
<html>
  <head>
    <meta charset="utf-8" />
    <title>Live Agent Test App</title>
    <style>
      body { font-family: sans-serif; margin: 20px; }
      #controls { display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }
      #grid { margin-top: 16px; }
      .tool { margin-right: 8px; }
      #canvasWrap { position: relative; display: inline-block; }
      #overlay { position: absolute; left: 0; top: 0; pointer-events: none; }
      #status { margin-top: 10px; font-size: 12px; color: #666; }
    </style>
  </head>
  <body>
    <h2>Live Agent Test App</h2>
    <div id="controls">
      <label>Environment:
        <select id="env" title="Choose 'GridWorld' (no key/door) or 'KeyDoor' (with key and door)">
          <option value="KeyDoor">KeyDoor (key + door)</option>
          <option value="GridWorld">GridWorld (no key/door)</option>
        </select>
      </label>
      <label>Size: <input type="number" id="size" min="4" max="20" value="5" /></label>
      <label>Tool:
        <select id="tool">
          <option value="wall">Wall</option>
          <option value="erase">Erase</option>
          <option value="start">Start Pos</option>
          <option value="key">Key Pos</option>
          <option value="door">Door Pos</option>
        </select>
      </label>
      <label>Epsilon: <input type="number" id="epsilon" min="0" max="1" step="0.05" value="0.15" class="tool"/></label>
      <label><input type="checkbox" id="explore" checked/> Explore</label>
      <label><input type="checkbox" id="assist"/> Assist if stuck</label>
      <label><input type="checkbox" id="forcePick" checked/> Force pickup on key</label>
      <label>Stuck steps: <input type="number" id="stuck" min="3" max="50" step="1" value="10"/></label>
      <button id="resetBtn">Reset Grid</button>
      <button id="startBtn">Start</button>
      <button id="stopBtn">Stop</button>
    </div>
    <div id="grid">
      <div id="canvasWrap">
        <img id="frame" alt="frame" />
        <canvas id="overlay"></canvas>
      </div>
    </div>
    <div id="status"></div>
    <script>
      const tile = 24;
      let size = parseInt(document.getElementById('size').value, 10);
      let env = document.getElementById('env').value;
      let tool = document.getElementById('tool').value;
      let start = [0,0];
      let keyPos = [1,1];
      let doorPos = [3,3];
      let walls = new Set(); // key: "x,y"
      let running = false;
      let seq = 0;

      const frameImg = document.getElementById('frame');
      const overlay = document.getElementById('overlay');

      function keyXY(x,y){ return `${x},${y}` }

      function drawOverlay(){
        overlay.width = size * tile;
        overlay.height = size * tile;
        const ctx = overlay.getContext('2d');
        ctx.clearRect(0,0,overlay.width, overlay.height);
        // draw selection markers
        ctx.strokeStyle = 'rgba(0,0,0,0.15)';
        for (let i=0;i<=size;i++){
          ctx.beginPath(); ctx.moveTo(0, i*tile); ctx.lineTo(size*tile, i*tile); ctx.stroke();
          ctx.beginPath(); ctx.moveTo(i*tile, 0); ctx.lineTo(i*tile, size*tile); ctx.stroke();
        }
        // walls (black squares with 1px gap)
        ctx.fillStyle = 'rgba(0,0,0,0.6)';
        walls.forEach(w => {
          const [x,y] = w.split(',').map(n=>parseInt(n,10));
          ctx.fillRect(y*tile+1, x*tile+1, tile-2, tile-2);
        });
        // start/key/door markers
        // start (blue outline)
        ctx.strokeStyle = 'rgba(30,90,220,0.9)'; ctx.lineWidth = 2;
        ctx.strokeRect(start[1]*tile+2, start[0]*tile+2, tile-4, tile-4);
        if (env === 'KeyDoor'){
          // key (yellow outline)
          ctx.strokeStyle = 'rgba(240,200,0,0.9)';
          ctx.strokeRect(keyPos[1]*tile+4, keyPos[0]*tile+4, tile-8, tile-8);
          // door (black outline)
          ctx.strokeStyle = 'rgba(0,0,0,0.9)';
          ctx.strokeRect(doorPos[1]*tile+4, doorPos[0]*tile+4, tile-8, tile-8);
        }
      }

      function refreshPreview(){
        fetch('/preview', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({
          env, size, start, key_pos:keyPos, door_pos:doorPos, walls: Array.from(walls).map(s=>s.split(',').map(Number))
        })}).then(r=>r.json()).then(j=>{
          frameImg.src = j.frame;
          drawOverlay();
        });
      }

      function canvasXY(ev){
        const rect = frameImg.getBoundingClientRect();
        const cx = ev.clientX - rect.left; const cy = ev.clientY - rect.top;
        const y = Math.floor(cx / tile); // note: render swaps x/y for pixels
        const x = Math.floor(cy / tile);
        return [x,y];
      }

      frameImg.addEventListener('click', (ev)=>{
        const [x,y] = canvasXY(ev);
        if (x<0||y<0||x>=size||y>=size) return;
        if (tool === 'start') start = [x,y];
        else if (tool === 'key') keyPos = [x,y];
        else if (tool === 'door') doorPos = [x,y];
        else if (tool === 'wall') walls.add(keyXY(x,y));
        else if (tool === 'erase') walls.delete(keyXY(x,y));
        refreshPreview();
      });

      document.getElementById('resetBtn').addEventListener('click', ()=>{
        walls.clear(); start=[0,0]; keyPos=[1,1]; doorPos=[Math.max(0,size-2), Math.max(0,size-2)];
        refreshPreview();
      });
      document.getElementById('startBtn').addEventListener('click', ()=>{
        running = true; seq = 0;
        document.getElementById('status').textContent = 'Running...';
        const epsilon = parseFloat(document.getElementById('epsilon').value)||0;
        const explore = document.getElementById('explore').checked;
        const assist = document.getElementById('assist').checked;
        const stuck = parseInt(document.getElementById('stuck').value,10)||10;
        const force_pickup = document.getElementById('forcePick').checked;
        fetch('/start', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({
          env, size, start, key_pos:keyPos, door_pos:doorPos, walls: Array.from(walls).map(s=>s.split(',').map(Number)), delay: 0.2,
          epsilon, explore, teacher_assist: assist, stuck_steps: stuck, force_pickup
        })}).then(()=>{
          poll();
        });
      });
      document.getElementById('stopBtn').addEventListener('click', ()=>{
        running = false; fetch('/stop', {method:'POST'});
      });
      function syncToolAvailability(){
        const toolSel = document.getElementById('tool');
        // Enable/disable key/door tools if env is KeyDoor
        for (let i=0;i<toolSel.options.length;i++){
          const opt = toolSel.options[i];
          if (opt.value === 'key' || opt.value === 'door'){
            opt.disabled = (env !== 'KeyDoor');
          }
        }
        // If current selection is disabled, fallback to 'wall'
        if (toolSel.selectedOptions[0] && toolSel.selectedOptions[0].disabled){
          toolSel.value = 'wall';
          tool = 'wall';
        }
        // Show/hide force-pickup checkbox
        const fp = document.getElementById('forcePick');
        if (fp){ fp.parentElement.style.display = (env === 'KeyDoor') ? 'inline-block' : 'none'; }
      }
      document.getElementById('env').addEventListener('change', (e)=>{ env = e.target.value; syncToolAvailability(); refreshPreview(); });
      syncToolAvailability();
      document.getElementById('size').addEventListener('change', (e)=>{ size = parseInt(e.target.value,10)||5; refreshPreview(); });
      document.getElementById('tool').addEventListener('change', (e)=>{ tool = e.target.value; });

      function poll(){
        if (!running) return;
        fetch(`/next_frame?seq=${seq}`).then(r=>r.json()).then(j=>{
          if (j.seq !== seq){
            frameImg.src = j.frame; seq = j.seq;
            document.getElementById('status').textContent = j.caption + (j.done? ' (done)': '');
          }
          if (j.done){ running=false; return; }
          setTimeout(poll, 150);
        }).catch(()=> setTimeout(poll, 300));
      }

      refreshPreview();
    </script>
  </body>
  </html>
    """
    return Response(html, mimetype="text/html")


@app.post("/preview")
def preview():
    cfg = request.get_json(force=True)
    env = make_env(cfg)
    s = env.reset()
    return jsonify({"frame": s.get("frame", "")})


@app.post("/start")
def start_run():
    cfg = request.get_json(force=True)
    with RUN.lock:
        if RUN.running:
            return jsonify({"status": "already_running"})
        RUN.running = True
        RUN.env_cfg = cfg
        RUN.frames = []
        RUN.done = False
        RUN.step = 0
    policy = Policy()
    # try to load from disk if available
    try:
        import json, os
        if os.path.exists("metarl_policy.json"):
            with open("metarl_policy.json", "r") as f:
                policy.load_state(json.load(f))
    except Exception:
        pass
    th = threading.Thread(target=runner, args=(policy, cfg), daemon=True)
    with RUN.lock:
        RUN.thread = th
    th.start()
    return jsonify({"status": "started"})


@app.get("/next_frame")
def next_frame():
    seq = int(request.args.get("seq", 0))
    with RUN.lock:
        n = len(RUN.frames)
        done = RUN.done
        if n == 0:
            return jsonify({"seq": seq, "frame": "", "done": True, "caption": ""})
        # return latest if client behind
        if seq >= n - 1:
            idx = n - 1
        else:
            idx = seq + 1
        frame, cap = RUN.frames[idx]
    return jsonify({"seq": idx, "frame": frame, "done": done, "caption": cap})


@app.post("/stop")
def stop():
    with RUN.lock:
        RUN.running = False
    return jsonify({"status": "stopping"})


def main():
    app.run(host="127.0.0.1", port=5000, debug=False)


if __name__ == "__main__":
    main()
