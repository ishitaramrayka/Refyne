import argparse
import pandas as pd
from pathlib import Path

from environments.cleaning_env import DataCleaningEnv
from agents.dqn import DQNAgent
from agents.double_dqn import D_DQNAgent
from agents.a2c import A2CAgent

import pickle
import numpy as np
from agents.q_learning import helper_state

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--algo", choices=["dqn", "ddqn", "qlearning", "sarsa", "a2c"], default="dqn")
  parser.add_argument("--seed", type=int, default=42)
  args = parser.parse_args()
  df = pd.read_csv("datasets/original/customers.csv")
  env = DataCleaningEnv(dataset=df, max_columns=10, max_steps=30)
  n_inputs = env.observation_space.shape[0]
  n_actions = env.action_space.n

  if args.algo in ["dqn", "ddqn", "a2c"]:
    if args.algo == "dqn":
        agent = DQNAgent(n_inputs, n_actions)
    elif args.algo == "ddqn":
        agent = D_DQNAgent(n_inputs, n_actions)
    else:
        agent = A2CAgent(n_inputs, n_actions)
    agent.load(f"checkpoints/{args.algo}_refyne.pth")
  else:
    with open(f"checkpoints/{args.algo}_refyne.pkl", "rb") as f:
        qtable = pickle.load(f)

  observation, info = env.reset(seed=args.seed)
  initial_quality = info["quality_score"]
  initial_rows = len(env.current_dataset)
  initial_missing = env.current_dataset.isna().sum().sum()
  initial_duplicates = env.current_dataset.duplicated().sum()

  print("Algorithm:", args.algo.upper())
  print("Initial quality:", initial_quality)
  print("Initial rows:", initial_rows)
  print("Initial missing values:", initial_missing)
  print("Initial duplicates:", initial_duplicates)

  terminated = False
  truncated = False
  while not terminated and not truncated:
    if args.algo in ["dqn", "ddqn", "a2c"]:
      action = agent.select_action(observation, greedy=True)
    else:
      state = helper_state(observation)
      action = np.argmax(qtable.get(state, np.zeros(n_actions)))
    observation, reward, terminated, truncated, info = env.step(action)
    print(f"Step {info['step']} | Action: {info['operation']} | Column: {info['column']} | Reward: {reward:.3f} | Quality: {info['quality_score']:.3f}")

  print("\nEpisode complete.")
  print("Initial quality:", initial_quality)
  print("Final quality:", info["quality_score"])
  print("Quality improvement:", info["quality_score"] - initial_quality)
  print("Total reward:", info["total_reward"])
  print("Actions taken:", info["step"])
  print("Initial rows:", initial_rows)
  print("Final rows:", len(env.current_dataset))
  print("Remaining missing values:", env.current_dataset.isna().sum().sum())
  print("Remaining duplicates:", env.current_dataset.duplicated().sum())

  Path("results").mkdir(exist_ok=True)

  env.current_dataset.to_csv(f"results/{args.algo}_cleaned_customers.csv", index=False)

  env.close()

if __name__ == "__main__":
  main()