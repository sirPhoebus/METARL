import json
import os


def main():
    root = os.path.join("metarl", "model_registry")
    best = os.path.join(root, "best_policy.json")
    active = os.path.join(root, "active_policy.json")
    if not os.path.exists(best):
        print("No best_policy.json found.")
        return
    with open(best, "r", encoding="utf-8") as f:
        state = json.load(f)
    with open(active, "w", encoding="utf-8") as f:
        json.dump(state, f)
    print(f"Rolled back active policy to best: {best}")


if __name__ == "__main__":
    main()

