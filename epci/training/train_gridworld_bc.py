import os
import sys
import argparse
import json
import torch
import torch.optim as optim

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agent import make_gridworld_agent


def main():
    parser = argparse.ArgumentParser(description='Behavior cloning in Gridworld using greedy oracle')
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument('--max-steps', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--size', type=int, default=4)
    parser.add_argument('--save-dataset', type=str, default='', help='Optional path to save sampled (state,action) JSONL dataset')
    args = parser.parse_args()

    agent = make_gridworld_agent(size=args.size)
    orch = agent.orchestrator
    orch.train()
    orch.set_batch_size(64)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    orch.to(device)

    opt = optim.Adam(orch.parameters(), lr=args.lr)

    # Collect simple dataset on the fly and train
    losses = []
    for ep in range(1, args.episodes + 1):
        obs = agent.adapter.reset()
        states = []
        actions = []
        for t in range(args.max_steps):
            states.append(agent.adapter.to_stimulus(obs).unsqueeze(0))
            a_idx = agent.adapter.greedy_direction_action()
            actions.append(a_idx)
            obs, rew, done, _ = agent.adapter.act(a_idx)
            if done:
                break
        if not states:
            continue
        X = torch.cat(states, dim=0).to(device)
        y = torch.tensor(actions, dtype=torch.long).to(device)

        loss = orch.policy_loss(X, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

        if ep % 20 == 0:
            print(f"ep {ep:03d} | loss {sum(losses[-20:])/len(losses[-20:]):.4f}")
            # Optionally save a slice of dataset
            if args.save_dataset:
                path = args.save_dataset
                with open(path, 'a', encoding='utf-8') as f:
                    for s, a in zip(X.cpu(), y.cpu()):
                        f.write(json.dumps({
                            'stimulus': [float(v) for v in s.tolist()],
                            'action': int(a.item())
                        }) + "\n")

    # Quick evaluation
    orch.eval()
    agent.orchestrator = orch
    result = agent.run_episode(max_steps=args.max_steps, render=True)
    print("Eval episode:", result)


if __name__ == '__main__':
    main()
