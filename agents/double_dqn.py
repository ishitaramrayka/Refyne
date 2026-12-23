import torch
from agents.dqn import DQNAgent

class D_DQNAgent(DQNAgent):
  def compute_targets(self, rewards, next_states, terminals):
    with torch.no_grad():
      next_actions = self.q_net(next_states).argmax(dim=1, keepdim=True)
      next_q = self.target_net(next_states).gather(1, next_actions).squeeze(1)
    return rewards + self.gamma * next_q * (1 - terminals)