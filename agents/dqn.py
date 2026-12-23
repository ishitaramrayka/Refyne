
import random
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


class QNetwork(nn.Module):
  def __init__(self, n_inputs, n_actions, hidden=128):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(n_inputs, hidden),
      nn.ReLU(),
      nn.Linear(hidden, hidden),
      nn.ReLU(),
      nn.Linear(hidden, n_actions),   # linear output since qvalues can be any real number
    )

  def forward(self, x):
    return self.net(x)


class ReplayBuffer:
  def __init__(self, capacity):
    self.buffer = deque(maxlen=capacity)
    # queue/buffer with max capacity has oldest transitions autodrop off

  def push(self, state, action, reward, next_state, terminated):
    self.buffer.append((state, action, reward, next_state, terminated))

  def sample(self, batch_size):
    batch = random.sample(self.buffer, batch_size)   # uniform sampling inspo'd from paper
    s, a, r, s2, term = zip(*batch)
    return (
      torch.tensor(np.array(s), dtype=torch.float32, device=device),
      torch.tensor(a, dtype=torch.int64, device=device),
      torch.tensor(r, dtype=torch.float32, device=device),
      torch.tensor(np.array(s2), dtype=torch.float32, device=device),
      torch.tensor(term, dtype=torch.float32, device=device),
    )

  def __len__(self):
    return len(self.buffer)


class DQNAgent:
  def __init__(self, n_inputs, n_actions, hidden=128, lr=1e-3, gamma=0.99,
                buffer_size=50_000, batch_size=64, learning_starts=1000, target_update=500,
                eps_start=1.0, eps_min=0.01, eps_decay=0.99):
    self.n_actions = n_actions
    self.gamma = gamma
    self.batch_size = batch_size
    self.learning_starts = learning_starts   # we're filling the queue/buffer with random data before learning
    self.target_update = target_update

    self.q_net = QNetwork(n_inputs, n_actions, hidden).to(device)
    self.target_net = QNetwork(n_inputs, n_actions, hidden).to(device)
    self.target_net.load_state_dict(self.q_net.state_dict())   # startin both same way
    self.target_net.eval()

    self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
    self.memory = ReplayBuffer(buffer_size)

    self.epsilon = eps_start
    self.eps_min = eps_min
    self.eps_decay = eps_decay
    self.learn_steps = 0

  def select_action(self, state, greedy=False):
    # eps greedy
    if not greedy and random.random() < self.epsilon:
      return random.randrange(self.n_actions)
    with torch.no_grad():
      s = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
      return int(self.q_net(s).argmax(dim=1).item())

  def compute_targets(self, rewards, next_states, terminals):
    # y=r+gamma * max_a' Q_target(s',a'), no bootstrap if s' terminal // referenec: (Mnih et al. 2015, Alg. 1)
    with torch.no_grad():
      next_q = self.target_net(next_states).max(dim=1)[0]
    return rewards + self.gamma * next_q * (1 - terminals)

  def learn(self):
    if len(self.memory) < max(self.batch_size, self.learning_starts):
      return None

    states, actions, rewards, next_states, terminals = self.memory.sample(self.batch_size)

    # Q(s,a) for already taken actions
    q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    targets = self.compute_targets(rewards, next_states, terminals)
    loss = F.smooth_l1_loss(q_values, targets)

    self.optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)
    self.optimizer.step()

    self.learn_steps += 1
    if self.learn_steps % self.target_update == 0:
      self.target_net.load_state_dict(self.q_net.state_dict())

    return loss.item()

  def decay_epsilon(self):
    self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)

  def save(self, path):
    torch.save(self.q_net.state_dict(), path)

  def load(self, path):
    self.q_net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    self.target_net.load_state_dict(self.q_net.state_dict())


def evaluate_dqn(env, agent, episodes=10, seed=1000):
  totals = []
  for ep in range(episodes):
    state, _ = env.reset(seed=seed + ep)
    total, done = 0.0, False
    while not done:
      action = agent.select_action(state, greedy=True)
      state, reward, terminated, truncated, _ = env.step(action)
      total += reward
      done = terminated or truncated
    totals.append(total)
  return totals


def train_dqn(env, agent, episodes=500, reward_fn=None, seed=0, print_every=50,
              eval_env=None, eval_every=20, eval_episodes=5):
  rewards_per_episode, loss_per_episode, eps_per_episode = [], [], []
  best_score, best_weights = -np.inf, None

  for ep in range(episodes):
    state, _ = env.reset(seed=seed + ep)
    total_reward, ep_losses, done = 0.0, [], False

    while not done:
      action = agent.select_action(state)
      next_state, reward, terminated, truncated, _ = env.step(action)

      train_reward = reward if reward_fn is None else reward_fn(state, action, reward, next_state, terminated)
      agent.memory.push(state, action, train_reward, next_state, terminated or truncated)

      loss = agent.learn()
      if loss is not None:
        ep_losses.append(loss)

      state = next_state
      total_reward += reward
      done = terminated or truncated

    rewards_per_episode.append(total_reward)
    loss_per_episode.append(np.mean(ep_losses) if ep_losses else np.nan) # nan before the learning starts
    eps_per_episode.append(agent.epsilon)
    agent.decay_epsilon()

    # greedy check keeping best weights so more trained weights = winning ties later
    if eval_env is not None and (ep + 1) % eval_every == 0:
      score = np.mean(evaluate_dqn(eval_env, agent, episodes=eval_episodes, seed=5000))
      if score >= best_score:
        best_score = score
        best_weights = copy.deepcopy(agent.q_net.state_dict())

    if print_every and (ep + 1) % print_every == 0:
      print(f"ep {ep+1}/{episodes} | avg reward (last {print_every}) {np.mean(rewards_per_episode[-print_every:]):.1f}"
            f" | eps {agent.epsilon:.3f} | loss {np.nanmean(loss_per_episode[-print_every:]):.4f}")

  if best_weights is not None:
    print(f"loading best weights (greedy check score {best_score:.1f})")
    agent.q_net.load_state_dict(best_weights)
    agent.target_net.load_state_dict(best_weights)

  return rewards_per_episode, loss_per_episode, eps_per_episode
