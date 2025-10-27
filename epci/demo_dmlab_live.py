import os
import time
import argparse
from typing import Optional

import numpy as np

try:
    import cv2
except Exception:
    cv2 = None

from agent import make_dmlab_agent


def main():
    if cv2 is None:
        print("OpenCV not installed. Install with: pip install opencv-python")
        return

    parser = argparse.ArgumentParser()
    parser.add_argument('--level', type=str, default='nav_maze_random_goal_01')
    parser.add_argument('--width', type=int, default=84)
    parser.add_argument('--height', type=int, default=84)
    parser.add_argument('--frame-skip', type=int, default=4)
    parser.add_argument('--ckpt', type=str, default='')
    parser.add_argument('--warmup', type=str, default='FORWARD:12,TURN_RIGHT:4', help='Comma list NAME:count for startup macro')
    parser.add_argument('--unstick', action='store_true', help='Enable unstick reflex when stuck')
    parser.add_argument('--hints', type=str, default='', help='Comma-separated intent tokens, e.g. EXPLORE,UNSTICK')
    parser.add_argument('--hint-steps', type=int, default=50)
    parser.add_argument('--hint-decay', type=float, default=0.98)
    args = parser.parse_args()

    agent = make_dmlab_agent(level=args.level, width=args.width, height=args.height, frame_skip=args.frame_skip)

    # Resolve checkpoint
    script_dir = os.path.dirname(os.path.abspath(__file__))
    search = []
    if args.ckpt:
        # If relative, try relative to script dir first, then CWD
        if os.path.isabs(args.ckpt):
            search = [args.ckpt]
        else:
            search = [os.path.join(script_dir, args.ckpt), os.path.join(os.getcwd(), args.ckpt)]
    else:
        search = [
            os.path.join(script_dir, 'checkpoints', 'dmlab_policy_best.pt'),
            os.path.join(script_dir, 'checkpoints', 'dmlab_policy_a2c.pt'),
            os.path.join(script_dir, 'checkpoints', 'dmlab_policy_bc.pt'),
            os.path.join(os.getcwd(), 'checkpoints', 'dmlab_policy_best.pt'),
            os.path.join(os.getcwd(), 'checkpoints', 'dmlab_policy_a2c.pt'),
            os.path.join(os.getcwd(), 'checkpoints', 'dmlab_policy_bc.pt'),
        ]
    for path in search:
        if os.path.exists(path):
            try:
                agent.orchestrator.load_policy(path, map_location='cpu')
                print('Loaded policy:', path)
                break
            except Exception as e:
                print('Could not load policy:', path, e)

    obs = agent.adapter.reset()
    total_reward = 0.0
    steps = 0
    window = 'DMLab Live'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    # Prepare warmup macro sequence
    name_to_idx = {n: i for i, n in enumerate(agent.adapter.actions)}
    warmup_seq = []
    if args.warmup:
        for token in args.warmup.split(','):
            if not token:
                continue
            try:
                name, count = token.split(':')
                idx = name_to_idx.get(name.strip(), 0)
                warmup_seq += [idx] * max(0, int(count))
            except ValueError:
                idx = name_to_idx.get(token.strip(), 0)
                warmup_seq.append(idx)

    # Prepare hints
    hint_tokens = [h.strip() for h in args.hints.split(',') if h.strip()] if args.hints else []
    hint_scale = 1.0
    hint_remain = max(0, int(args.hint_steps))

    try:
        stuck_ctr = 0
        while True:
            # Build policy input with optional hints
            obs_in = obs
            if hint_tokens and hint_remain > 0:
                try:
                    hv = agent.orchestrator.comm.symbols_to_vector([hint_tokens], dim=obs.numel()).to(obs.dtype)
                    obs_in = torch.clamp(obs + hint_scale * hv, 0.0, 1.0)
                    hint_scale *= float(args.hint_decay)
                    hint_remain -= 1
                except Exception:
                    pass

            # Action selection: warmup -> unstick -> policy/sample
            a_idx = None
            if steps < len(warmup_seq):
                a_idx = warmup_seq[steps]
            else:
                # Stuck check (simple): low velocity for consecutive frames
                try:
                    import numpy as _np
                    vel = agent.adapter.get_velocity()
                    vmag = float(_np.linalg.norm(vel[:3]))
                except Exception:
                    vmag = 0.0
                if args.unstick and vmag < 0.01:
                    stuck_ctr += 1
                else:
                    stuck_ctr = max(0, stuck_ctr - 1)
                if args.unstick and stuck_ctr >= 12:
                    # Unstick macro: turn then forward
                    ridx = name_to_idx.get('TURN_RIGHT', name_to_idx.get('TURN_LEFT', 0))
                    fidx = name_to_idx.get('FORWARD', 0)
                    for _ in range(10):
                        obs, _, done, _ = agent.adapter.act(ridx)
                        steps += 1
                        if done:
                            break
                    for _ in range(12):
                        obs, _, done, _ = agent.adapter.act(fidx)
                        steps += 1
                        if done:
                            break
                    stuck_ctr = 0
                    continue
                # Policy/sample
                has_policy = getattr(agent.orchestrator, 'policy', None) is not None
                a_idx = int(agent.orchestrator.act(obs_in.unsqueeze(0), greedy=has_policy, temperature=0.8).item())
            action_name = agent.adapter.actions[a_idx] if 0 <= a_idx < len(agent.adapter.actions) else str(a_idx)
            obs, rew, done, _ = agent.adapter.act(a_idx)
            total_reward += rew
            steps += 1

            rgb = agent.adapter.get_last_rgb()
            if rgb is not None:
                # Convert RGB->BGR for OpenCV
                frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                # Overlay HUD text
                # Stuck heuristic: low motion and low frame diff
                try:
                    import numpy as _np
                    vel = agent.adapter.get_velocity()
                    vmag = float(_np.linalg.norm(vel[:3]))
                except Exception:
                    vmag = 0.0
                hud = f"step:{steps} r:+{rew:.2f} total:{total_reward:.2f} act:{action_name} v:{vmag:.2f}"
                cv2.putText(frame, hud, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
                if vmag < 0.01:
                    cv2.putText(frame, 'POSSIBLE STUCK', (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA)
                cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or done:
                break
    finally:
        cv2.destroyAllWindows()
        print(f"Episode finished: steps={steps}, total_reward={total_reward:.2f}")


if __name__ == '__main__':
    main()
