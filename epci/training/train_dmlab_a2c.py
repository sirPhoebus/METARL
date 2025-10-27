import os
import sys
import argparse
from typing import List

import torch
import torch.optim as optim

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agent import make_dmlab_agent


def intrinsic_frame_diff(prev_obs: torch.Tensor, obs: torch.Tensor) -> float:
    if prev_obs is None or prev_obs.numel() == 0:
        return 0.0
    # L1 difference normalized
    d = torch.mean(torch.abs(obs - prev_obs)).item()
    return d


def main():
    parser = argparse.ArgumentParser(description='A2C RL on DeepMind Lab (simple)')
    parser.add_argument('--level', type=str, default='nav_maze_random_goal_01')
    parser.add_argument('--width', type=int, default=84)
    parser.add_argument('--height', type=int, default=84)
    parser.add_argument('--frame-skip', type=int, default=4)
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--max-steps', type=int, default=300)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--intrinsic-scale', type=float, default=0.1)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--save', type=str, default='checkpoints/dmlab_policy_a2c.pt')
    parser.add_argument('--warmup', type=str, default='FORWARD:12,TURN_RIGHT:4')
    parser.add_argument('--hints', type=str, default='EXPLORE,UNSTICK')
    parser.add_argument('--hint-steps', type=int, default=50)
    parser.add_argument('--hint-decay', type=float, default=0.98)
    parser.add_argument('--unstick', action='store_true')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.save), exist_ok=True)

    agent = make_dmlab_agent(args.level, args.width, args.height, args.frame_skip)
    orch = agent.orchestrator
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    orch.to(device)
    orch.train()

    opt = optim.Adam(orch.parameters(), lr=args.lr)

    # Optional recording setup
    out_dir = os.path.join(os.getcwd(), 'dmlab_runs')
    os.makedirs(out_dir, exist_ok=True)
    try:
        import imageio
        have_writer = True
    except Exception:
        imageio = None
        have_writer = False

    best_env_return = float('-inf')
    best_ckpt = os.path.join(os.path.dirname(args.save), 'dmlab_policy_best.pt')

    # Prepare warmup macro mapping
    name_to_idx = None
    # Hints
    hint_tokens = [h.strip() for h in args.hints.split(',') if h.strip()] if args.hints else []

    for ep in range(1, args.episodes + 1):
        obs = agent.adapter.reset()
        prev_obs = None
        states: List[torch.Tensor] = []
        actions: List[int] = []
        rewards: List[float] = []
        env_rewards: List[float] = []
        # Warmup seq per episode
        if name_to_idx is None:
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
        hint_scale = 1.0
        hint_remain = max(0, int(args.hint_steps))
        # Rollout
        stuck_counter = 0
        prev_rgb = None
        for t in range(args.max_steps):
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

            states.append(obs.clone())
            # Warmup / Unstick / Policy
            if t < len(warmup_seq):
                a = warmup_seq[t]
            else:
                with torch.no_grad():
                    a = int(orch.act(obs_in.unsqueeze(0).to(device), greedy=False, temperature=0.8).item())
            actions.append(a)
            obs_next, rew, done, _ = agent.adapter.act(a)
            # Intrinsic: frame diff on stacked stimulus
            intr = args.intrinsic_scale * intrinsic_frame_diff(prev_obs, obs_next)
            # Progress shaping using velocity magnitude if available
            try:
                import numpy as _np
                vel = agent.adapter.get_velocity()
                vmag = float(_np.linalg.norm(vel[:3]))
            except Exception:
                vmag = 0.0
            progress = 0.02 * vmag
            # Stall penalty via low frame diff on raw RGB
            rgb = agent.adapter.get_last_rgb()
            stall_pen = 0.0
            if rgb is not None:
                if prev_rgb is not None:
                    # Use mean absolute diff normalized
                    d = abs(rgb.astype('float32') - prev_rgb.astype('float32')).mean() / 255.0
                    if d < 0.01 and vmag < 0.01:
                        stuck_counter += 1
                    else:
                        stuck_counter = max(0, stuck_counter - 1)
                prev_rgb = rgb
            if stuck_counter >= 12:
                stall_pen = 0.02
            rewards.append(rew + intr + progress - stall_pen)
            env_rewards.append(rew)
            prev_obs = obs
            obs = obs_next
            if done:
                break

        if not states:
            continue

        # Compute returns and losses
        S = torch.stack(states).to(device)
        A = torch.tensor(actions, dtype=torch.long, device=device)
        R = torch.tensor(rewards, dtype=torch.float32, device=device)

        # Returns
        T = R.size(0)
        G = torch.zeros(T, device=device)
        g = 0.0
        for t in reversed(range(T)):
            g = R[t].item() + args.gamma * g
            G[t] = g

        logits = orch.policy_logits(S)
        values = orch.value_estimate(S)
        logp = torch.log_softmax(logits, dim=-1)
        chosen_logp = logp[torch.arange(T), A]
        adv = G.detach() - values.detach()
        policy_loss = -(chosen_logp * adv).mean()
        value_loss = torch.mean((values - G) ** 2)
        ent = -(torch.softmax(logits, dim=-1) * logp).sum(dim=-1).mean()
        loss = policy_loss + 0.5 * value_loss - 0.01 * ent

        opt.zero_grad()
        loss.backward()
        opt.step()

        if ep % 5 == 0:
            print(f'ep {ep:03d} | loss {loss.item():.4f} | return {G[0].item():.2f} | steps {T}')

        # Track best (undiscounted env reward)
        env_total = float(sum(env_rewards))
        if env_total > best_env_return:
            best_env_return = env_total
            orch.save_policy(best_ckpt)
            print(f'New best env return {best_env_return:.2f} at ep {ep}, saved: {best_ckpt}')

        # Periodic snapshot video every 20 episodes
        if have_writer and ep % 20 == 0:
            mp4_path = os.path.join(out_dir, f'ep_{ep:04d}.mp4')
            try:
                writer = imageio.get_writer(mp4_path, fps=15)
                _ = agent.adapter.reset()
                cum = 0.0
                for t in range(min(200, args.max_steps)):
                    a = int(orch.act(agent.adapter.observe().unsqueeze(0).to(device), greedy=True).item())
                    _, r, done, _ = agent.adapter.act(a)
                    cum += r
                    rgb = agent.adapter.get_last_rgb()
                    if rgb is not None:
                        # Pad to multiples of 16 to avoid warnings
                        h, w, _ = rgb.shape
                        pad_h = (16 - (h % 16)) % 16
                        pad_w = (16 - (w % 16)) % 16
                        if pad_h or pad_w:
                            import numpy as _np
                            rgb = _np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode='edge')
                        writer.append_data(rgb)
                    if done:
                        break
                writer.close()
                print(f'Snapshot saved: {mp4_path} (return {cum:.2f})')
            except Exception as e:
                print('Snapshot failed:', e)

    orch.save_policy(args.save)
    print('Saved policy checkpoint:', args.save)


if __name__ == '__main__':
    main()
