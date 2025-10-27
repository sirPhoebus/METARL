import os
import argparse
from agent import make_dmlab_agent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--level', type=str, default='nav_maze_random_goal_01')
    parser.add_argument('--width', type=int, default=84)
    parser.add_argument('--height', type=int, default=84)
    parser.add_argument('--frame-skip', type=int, default=4)
    parser.add_argument('--ckpt', type=str, default='')
    args = parser.parse_args()

    agent = make_dmlab_agent(level=args.level, width=args.width, height=args.height, frame_skip=args.frame_skip)
    # Auto-load best policy if available, or a provided --ckpt
    script_dir = os.path.dirname(os.path.abspath(__file__))
    search = []
    if args.ckpt:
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
    # Use sampling to avoid getting stuck on NOOP with an untrained policy
    result = agent.run_episode(max_steps=200, render=False, greedy_policy=False, temperature=0.8)
    print("Episode result:", result)


if __name__ == "__main__":
    main()
