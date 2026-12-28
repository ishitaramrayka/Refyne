
import argparse
import random
import pickle
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from environments.cleaning_env import DataCleaningEnv

from agents.dqn import DQNAgent, train_dqn, evaluate_dqn, device
from agents.double_dqn import D_DQNAgent

from agents.q_learning import helper_train_qlearning, helper_evaluation
from agents.sarsa import helper_train_sarsa_det, helper_evaluation_sarsa_det

from agents.a2c import A2CAgent, train_a2c, evaluate_a2c
from agents.ppo import PPOAgent, train_ppo, evaluate_ppo


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--algo", choices=["dqn", "ddqn", "qlearning", "sarsa", "a2c", "ppo"], default="dqn")
  parser.add_argument("--episodes", type=int, default=500)
  parser.add_argument("--seed", type=int, default=42)
  args = parser.parse_args()

  random.seed(args.seed)
  np.random.seed(args.seed)
  torch.manual_seed(args.seed)

  df = pd.read_csv("datasets/original/customers.csv")

  env = DataCleaningEnv(dataset=df, max_columns=10, max_steps=30)
  eval_env = DataCleaningEnv(dataset=df, max_columns=10, max_steps=30)

  n_inputs = env.observation_space.shape[0]
  n_actions = env.action_space.n

  print("Algorithm:", args.algo.upper())
  print("Device:", device)
  print("Observation size:", n_inputs)
  print("Action space:", n_actions)

  Path("checkpoints").mkdir(exist_ok=True)
  Path("results").mkdir(exist_ok=True)

  if args.algo in ["dqn", "ddqn"]:
    if args.algo == "dqn":
      agent = DQNAgent(n_inputs, n_actions, learning_starts=200)
    else:
      agent = D_DQNAgent(n_inputs, n_actions, learning_starts=200)

    rewards, losses, epsilons = train_dqn(
        env,
        agent,
        episodes=args.episodes,
        seed=args.seed,
        print_every=10,
        eval_env=eval_env,
        eval_every=10,
        eval_episodes=5
    )

    agent.save(f"checkpoints/{args.algo}_refyne.pth")

    np.savez(
        f"results/{args.algo}_training.npz",
        rewards=rewards,
        losses=losses,
        epsilons=epsilons
    )

    eval_rewards = evaluate_dqn(
        eval_env,
        agent,
        episodes=20,
        seed=10000
    )

  elif args.algo in ["a2c", "ppo"]:
    if args.algo == "a2c":
      agent = A2CAgent(n_inputs, n_actions)
      train_agent = train_a2c
      evaluate_agent = evaluate_a2c
    else:
      agent = PPOAgent(n_inputs, n_actions)
      train_agent = train_ppo
      evaluate_agent = evaluate_ppo

    rewards, losses, actor_losses, critic_losses, entropies = train_agent(
        env,
        agent,
        episodes=args.episodes,
        seed=args.seed,
        print_every=10,
        eval_env=eval_env,
        eval_every=10,
        eval_episodes=5
    )

    agent.save(f"checkpoints/{args.algo}_refyne.pth")

    np.savez(
        f"results/{args.algo}_training.npz",
        rewards=rewards,
        losses=losses,
        actor_losses=actor_losses,
        critic_losses=critic_losses,
        entropies=entropies
    )

    eval_rewards = evaluate_agent(
        eval_env,
        agent,
        episodes=20,
        seed=10000
    )

  else:
    if args.algo == "qlearning":
      qtable, rewards, epsilons = helper_train_qlearning(
          env,
          episodes=args.episodes,
          seed=args.seed
      )

      eval_rewards = helper_evaluation(
          eval_env,
          qtable,
          episodes=20,
          seed=10000
      )

    else:
      qtable, rewards, epsilons = helper_train_sarsa_det(
          env,
          episodes=args.episodes,
          seed=args.seed
      )

      eval_rewards = helper_evaluation_sarsa_det(
          eval_env,
          qtable,
          episodes=20,
          seed=10000
      )

    with open(f"checkpoints/{args.algo}_refyne.pkl", "wb") as f:
      pickle.dump(dict(qtable), f)

    np.savez(
        f"results/{args.algo}_training.npz",
        rewards=rewards,
        epsilons=epsilons
    )

    print("Number of learned states:", len(qtable))

  print("\nTraining complete.")
  print("Average evaluation reward:", np.mean(eval_rewards))
  print("Evaluation reward std:", np.std(eval_rewards))

  env.close()
  eval_env.close()


if __name__ == "__main__":
  main()
