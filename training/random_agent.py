
import pandas as pd

from environments.cleaning_env import DataCleaningEnv


df = pd.read_csv(
    "datasets/original/customers.csv"
)

env = DataCleaningEnv(
    dataset=df,
    max_columns=10,
    max_steps=30
)

observation, info = env.reset(seed=42)

print("Observation shape:", observation.shape)
print("Action space:", env.action_space)

print(
    "Initial quality:",
    info["quality_score"]
)

terminated = False
truncated = False

while not terminated and not truncated:

    action = env.action_space.sample()

    observation, reward, terminated, truncated, info = (
        env.step(action)
    )

    print(
        f"Step {info['step']} | "
        f"Action: {info['operation']} | "
        f"Column: {info['column']} | "
        f"Reward: {reward:.3f} | "
        f"Quality: {info['quality_score']:.3f}"
    )

print("\nEpisode complete.")

print("Final quality:", info["quality_score"])
print("Total reward:", info["total_reward"])

env.current_dataset.to_csv(
    "results/cleaned_customers.csv",
    index=False
)

env.close()
