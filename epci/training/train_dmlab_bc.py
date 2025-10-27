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


def scripted_policy(obs: torch.Tensor, step: int) -> int:
    """Very simple heuristic: go forward; every 10th step, turn a little."""
    # The adapter maps actions starting with NOOP, then FORWARD/BACK, etc.
    # We will choose FORWARD if available (index 1), else fall back to first non-NOOP.
    # Every 10 steps, pick TURN_RIGHT if present.
    del obs
    if step % 10 == 0:
        # TURN_RIGHT index heuristic: look for name substring
        return -2  # use negative sentinel; the trainer will resolve by name
    return 1


def main():
    parser = argparse.ArgumentParser(description='Behavior Cloning on DeepMind Lab (scripted policy)')
    parser.add_argument('--level', type=str, default='nav_maze_random_goal_01')
    parser.add_argument('--width', type=int, default=84)
    parser.add_argument('--height', type=int, default=84)
    parser.add_argument('--frame-skip', type=int, default=4)
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--max-steps', type=int, default=300)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--save', type=str, default='checkpoints/dmlab_policy_bc.pt')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.save), exist_ok=True)

    agent = make_dmlab_agent(args.level, args.width, args.height, args.frame_skip)
    orch = agent.orchestrator
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    orch.to(device)
    orch.train()

    # Collect a dataset
    X: List[torch.Tensor] = []
    Y: List[int] = []
    for ep in range(args.episodes):
        obs = agent.adapter.reset()
        for t in range(args.max_steps):
            # Resolve scripted action to actual index
            act = scripted_policy(obs, t)
            if act < 0:
                # Find TURN_RIGHT in adapter.actions
                names = agent.adapter.actions
                try:
                    act = names.index('TURN_RIGHT')
                except ValueError:
                    act = 1 if len(names) > 1 else 0
            X.append(obs.clone())
            Y.append(int(act))
            obs, _, done, _ = agent.adapter.act(int(act))
            if done:
                break
    if not X:
        print('No data collected; check environment setup.')
        return

    X = torch.stack(X).to(device)
    Y = torch.tensor(Y, dtype=torch.long, device=device)

    opt = optim.Adam(orch.parameters(), lr=args.lr)
    # Mini-batch training
    dataset_size = X.size(0)
    for epoch in range(5):
        perm = torch.randperm(dataset_size, device=device)
        losses = []
        for i in range(0, dataset_size, args.batch_size):
            idx = perm[i:i+args.batch_size]
            xb = X[idx]
            yb = Y[idx]
            loss = orch.policy_loss(xb, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(f'Epoch {epoch+1} | loss {sum(losses)/max(1,len(losses)):.4f}')

    orch.save_policy(args.save)
    print('Saved policy checkpoint:', args.save)


if __name__ == '__main__':
    main()
