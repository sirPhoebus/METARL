import os
import argparse
from typing import Optional

import numpy as np

from agent import make_dmlab_agent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--level', type=str, default='nav_maze_random_goal_01')
    parser.add_argument('--width', type=int, default=84)
    parser.add_argument('--height', type=int, default=84)
    parser.add_argument('--frame-skip', type=int, default=4)
    parser.add_argument('--steps', type=int, default=200)
    args = parser.parse_args()

    out_dir = os.path.join(os.getcwd(), 'dmlab_runs')
    os.makedirs(out_dir, exist_ok=True)

    agent = make_dmlab_agent(level=args.level, width=args.width, height=args.height, frame_skip=args.frame_skip)

    # Try to set up an MP4 writer; fall back to PNG sequence
    writer = None
    mp4_path = os.path.join(out_dir, 'episode.mp4')
    png_dir = os.path.join(out_dir, 'frames')
    use_png = False
    try:
        import imageio
        writer = imageio.get_writer(mp4_path, fps=15)
    except Exception:
        use_png = True
        os.makedirs(png_dir, exist_ok=True)

    obs = agent.adapter.reset()
    total_reward = 0.0
    steps = int(args.steps)

    for t in range(steps):
        # Sample policy to avoid getting stuck on NOOP when untrained
        a_idx = int(agent.orchestrator.act(obs.unsqueeze(0), greedy=False, temperature=0.9).item())
        obs, rew, done, _ = agent.adapter.act(a_idx)
        total_reward += rew

        # Fetch RGB frame and write
        rgb = agent.adapter.get_last_rgb()
        if rgb is not None:
            frame = np.ascontiguousarray(rgb)  # HxWx3 uint8
            # Pad to multiples of 16 for compatibility
            h, w, _ = frame.shape
            pad_h = (16 - (h % 16)) % 16
            pad_w = (16 - (w % 16)) % 16
            if pad_h or pad_w:
                frame = np.pad(frame, ((0, pad_h), (0, pad_w), (0, 0)), mode='edge')
            if writer is not None:
                writer.append_data(frame)
            else:
                import imageio.v3 as iio
                iio.imwrite(os.path.join(png_dir, f"frame_{t:04d}.png"), frame)

        if done:
            break

    if writer is not None:
        writer.close()

    print('Episode reward:', total_reward)
    if writer is not None:
        print('Saved video to:', mp4_path)
    else:
        print('Saved PNG frames to:', png_dir)


if __name__ == '__main__':
    main()
