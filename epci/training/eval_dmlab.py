import os
import sys
import argparse
from collections import Counter

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agent import make_dmlab_agent


def main():
    parser = argparse.ArgumentParser(description='Evaluate DMLab policy over N episodes')
    parser.add_argument('--level', type=str, default='nav_maze_random_goal_01')
    parser.add_argument('--width', type=int, default=84)
    parser.add_argument('--height', type=int, default=84)
    parser.add_argument('--frame-skip', type=int, default=4)
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--max-steps', type=int, default=300)
    parser.add_argument('--ckpt', type=str, default='checkpoints/dmlab_policy_a2c.pt')
    args = parser.parse_args()

    agent = make_dmlab_agent(args.level, args.width, args.height, args.frame_skip)
    if os.path.exists(args.ckpt):
        agent.orchestrator.load_policy(args.ckpt, map_location='cpu')
        print('Loaded policy:', args.ckpt)
    else:
        print('Checkpoint not found, evaluating untrained policy.')

    returns = []
    steps = []
    action_counts = Counter()

    for ep in range(args.episodes):
        obs = agent.adapter.reset()
        total = 0.0
        for t in range(args.max_steps):
            a = int(agent.orchestrator.act(obs.unsqueeze(0), greedy=True).item())
            action_counts[agent.adapter.actions[a]] += 1
            obs, rew, done, _ = agent.adapter.act(a)
            total += rew
            if done:
                break
        returns.append(total)
        steps.append(t + 1)
        print(f'Episode {ep+1}: return={total:.2f}, steps={t+1}')

    print('Mean return:', sum(returns) / max(1, len(returns)))
    print('Mean steps:', sum(steps) / max(1, len(steps)))
    print('Top actions:', action_counts.most_common(10))


if __name__ == '__main__':
    main()

