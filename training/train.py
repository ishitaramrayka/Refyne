import argparse
import random
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from environments.cleaning_env import DataCleaningEnv
from agents.dqn import DQNAgent, train_dqn, evaluate_dqn, device
from agents.double_dqn import D_DQNAgent

def set_seed(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--algo", choices=["dqn", "ddqn"], default="dqn")
  parser.add_argument("--episodes", type=int, default=500)
  parser.add_argument("--seed", type=int, default=42)
  args = parser.parse_args()

  set_seed(args.seed)

  df = pd.read_csv("datasets/original/customers.csv")

  env = DataCleaningEnv(dataset=df, max_columns=10, max_steps=30)
  eval_env = DataCleaningEnv(dataset=df, max_columns=10, max_steps=30)

  n_inputs = env.observation_space.shape[0]
  n_actions = env.action_space.n

  if args.algo == "dqn":
    agent = DQNAgent(n_inputs, n_actions, learning_starts=200)
  else:
    agent = D_DQNAgent(n_inputs, n_actions, learning_starts=200)

  print("Algorithm:", args.algo.upper())
  print("Device:", device)
  print("Observation size:", n_inputs)
  print("Action space:", n_actions)
  print("Training episodes:", args.episodes)

  rewards, losses, epsilons = train_dqn(env, agent, episodes=args.episodes, seed=args.seed, print_every=10,
                                      eval_env=eval_env, eval_every=10, eval_episodes=5)
  Path("checkpoints").mkdir(exist_ok=True)
  Path("results").mkdir(exist_ok=True)

  agent.save(f"checkpoints/{args.algo}_refyne.pth")

  np.savez(f"results/{args.algo}_training.npz", rewards=rewards, losses=losses, epsilons=epsilons)

  eval_rewards = evaluate_dqn(eval_env, agent, episodes=20, seed=10000)

  print("\nTraining complete.")
  print("Average evaluation reward:", np.mean(eval_rewards))
  print("Evaluation standard deviation:", np.std(eval_rewards))

  env.close()
  eval_env.close()

if __name__ == "__main__":
  main()