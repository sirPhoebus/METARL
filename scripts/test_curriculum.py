import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from metarl.curriculum.scheduler import Curriculum


def run():
    cur = Curriculum(max_level=1, window=3, up_thresh=0.7, down_thresh=0.3)
    print(f"start level={cur.level}")
    # advance after 3 good episodes
    for s in [1.0, 1.0, 1.0]:
        cur.update(s)
    print(f"after good seq level={cur.level}")
    # regress after 3 poor episodes
    for s in [0.0, 0.0, 0.0]:
        cur.update(s)
    print(f"after poor seq level={cur.level}")


if __name__ == "__main__":
    run()
