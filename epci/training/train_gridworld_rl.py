import os
import sys
import argparse
import torch
import torch.optim as optim

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agent import make_gridworld_agent


def main():
    parser = argparse.ArgumentParser(description='Simple RL (A2C-ish) with intrinsic reward in Gridworld')
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument('--max-steps', type=int, default=50)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--intrinsic-scale', type=float, default=0.1)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--shaping', type=float, default=0.1, help='Shaping reward when standing on goal tile')
    parser.add_argument('--size', type=int, default=4)
    args = parser.parse_args()

    agent = make_gridworld_agent(size=args.size)
    orch = agent.orchestrator
    wm = agent.world
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    orch.to(device)
    orch.train()

    opt = optim.Adam(orch.parameters(), lr=args.lr)
    wm_opt = optim.Adam(wm.parameters(), lr=1e-3) if wm is not None else None

    for ep in range(1, args.episodes + 1):
        obs = agent.adapter.reset()
        states = []
        actions = []
        rewards = []
        intrinsics = []
        dones = []

        for t in range(args.max_steps):
            s = agent.adapter.to_stimulus(obs)
            agent.retriever.observe(s)
            with torch.no_grad():
                a = orch.act(s.unsqueeze(0).to(device), greedy=False, temperature=0.8).item()
            next_obs, rew, done, _ = agent.adapter.act(a)
            # Intrinsic: novelty wrt retriever EMA
            intr = agent.retriever.novelty(agent.adapter.to_stimulus(next_obs)) * args.intrinsic_scale
            # Shaping: small reward when on goal tile (before interacting)
            # Compute from observation overlap (agent one-hot vs goal one-hot)
            v = agent.adapter.to_stimulus(next_obs)
            half = v.numel() // 2
            on_goal = float(torch.dot(v[:half], v[half:]).item())
            shape = args.shaping * on_goal
            states.append(s)
            actions.append(a)
            rewards.append(rew + intr + shape)
            intrinsics.append(intr)
            dones.append(done)
            if wm is not None and wm_opt is not None:
                loss_wm = wm.step_train(
                    s.unsqueeze(0),
                    torch.tensor([a]),
                    agent.adapter.to_stimulus(next_obs).unsqueeze(0),
                    torch.tensor([rew], dtype=torch.float32),
                    torch.tensor([float(done)], dtype=torch.float32),
                )
            obs = next_obs
            if done:
                break

        # Compute returns and train policy/value
        T = len(states)
        if T == 0:
            continue
        S = torch.stack(states).to(device)
        A = torch.tensor(actions, dtype=torch.long).to(device)
        R = torch.tensor(rewards, dtype=torch.float32).to(device)
        # Returns
        G = torch.zeros(T, device=device)
        g = 0.0
        for t in reversed(range(T)):
            g = R[t].item() + args.gamma * g
            G[t] = g
        # Values and logits
        logits = orch.policy_logits(S)
        values = orch.value_estimate(S)
        # Policy loss (advantage)
        logp = torch.log_softmax(logits, dim=-1)
        chosen_logp = logp[torch.arange(T), A]
        adv = G.detach() - values.detach()
        policy_loss = -(chosen_logp * adv).mean()
        # Value loss
        value_loss = torch.mean((values - G) ** 2)
        # Entropy bonus
        ent = -(torch.softmax(logits, dim=-1) * logp).sum(dim=-1).mean()
        loss = policy_loss + 0.5 * value_loss - 0.01 * ent
        opt.zero_grad()
        loss.backward()
        opt.step()

        if ep % 20 == 0:
            print(f"ep {ep:03d} | loss {loss.item():.4f} | return {G[0].item():.2f} | steps {T}")

    # Evaluate
    orch.eval()
    result = agent.run_episode(max_steps=args.max_steps, render=True)
    print("Eval:", result)


if __name__ == '__main__':
    main()
