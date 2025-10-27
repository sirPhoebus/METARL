from agent import make_gridworld_agent


def main():
    agent = make_gridworld_agent(size=4)
    result = agent.run_episode(max_steps=50, render=True)
    print("Episode result:", result)


if __name__ == "__main__":
    main()

