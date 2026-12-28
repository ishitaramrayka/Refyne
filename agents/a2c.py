
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
from copy import deepcopy

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


class sharedActorCritic(nn.Module):
    def __init__(self, observations, actions, continuous= False, hidden=64):
        super().__init__()
        self.continuous= continuous

        self.shared = nn.Sequential(
        nn.Linear(observations, hidden),
        nn.ReLU())
        self.actor = nn.Linear(hidden, actions)
        self.critic = nn.Linear(hidden, 1)
        if continuous:
            self.log_std = nn.Parameter(torch.zeros(actions))

    def forward(self, x):
        f= self.shared(x)
        a= self.actor(f)
        v= self.critic(f)
        if self.continuous == True:
            return (a, self.log_std.exp().expand_as(a)), v
        return a,v


def findloss(logits, values, action, returns, co_ent):
    dist= Categorical(logits=logits)
    advantage= returns - values.squeeze(-1)
    actloss= -(dist.log_prob(action)*advantage.detach()).mean()
    criticloss= advantage.pow(2).mean()
    entropy= dist.entropy().mean()
    loss= actloss + 0.5 * criticloss - co_ent * entropy

    return loss, actloss, criticloss, entropy


def computereturns(rew, terminated, truncated, nextval, lastval, gamma):
    returns= []
    a=lastval
    for i in reversed(range(len(rew))):
        if terminated[i]:
            a=0
        elif truncated[i]:
            a=nextval[i]
        a= rew[i] + gamma*a
        returns.insert(0, a)
    return torch.tensor(returns, dtype= torch.float32, device=device)


class A2CAgent:
    def __init__(self, n_inputs, n_actions, hidden=64, lr=0.001,
                 gamma=0.99, co_ent=0.01, maxt=20):

        self.gamma= gamma
        self.co_ent= co_ent
        self.maxt= maxt

        self.model= sharedActorCritic(
            observations=n_inputs,
            actions=n_actions,
            hidden=hidden
        ).to(device)

        self.optimizer= optim.Adam(self.model.parameters(), lr=lr)

    def select_action(self, observation, greedy=False):
        with torch.no_grad():
            logits, val= self.model(torch.tensor(
                observation, dtype=torch.float32, device=device))

            if greedy:
                action= logits.argmax().item()
            else:
                action= Categorical(logits=logits).sample().item()

        return action

    def save(self, path):
        torch.save(self.model.state_dict(), path)

    def load(self, path):
        self.model.load_state_dict(torch.load(path, map_location=device))


def collectrollout(env, agent, observation):
    list_states, list_actions, list_rew, list_terminated, list_truncated, list_nextval= [],[],[],[],[],[]

    for _ in range(agent.maxt):
        with torch.no_grad():
            logits, val= agent.model(torch.tensor(
                observation, dtype=torch.float32, device=device))
            action= Categorical(logits=logits).sample().item()

        next_obs, reward, terminated, truncated, info= env.step(action)

        with torch.no_grad():
            newlogits, nextval= agent.model(torch.tensor(
                next_obs, dtype=torch.float32, device=device))

        list_states.append(observation.copy())
        list_actions.append(action)
        list_rew.append(reward)
        list_terminated.append(terminated)
        list_truncated.append(truncated)
        list_nextval.append(nextval.item())

        observation= next_obs

        if terminated or truncated:
            break

    return (observation, np.array(list_states), np.array(list_actions),
            np.array(list_rew), np.array(list_terminated),
            np.array(list_truncated), np.array(list_nextval))


def trainfunction(env, agent, observation):
    obs, states, actions, rewards, terminations, truncations, nextval= collectrollout(env, agent, observation)

    with torch.no_grad():
        logits, lastval= agent.model(torch.tensor(
            obs, dtype=torch.float32, device=device))

    returns= computereturns(
        rewards, terminations, truncations,
        nextval, lastval.item(), agent.gamma
    )

    states= torch.tensor(states, dtype=torch.float32, device=device)
    actions= torch.tensor(actions, dtype=torch.long, device=device)

    logits, val= agent.model(states)

    loss, actloss, criticloss, entropy= findloss(
        logits, val, actions, returns, agent.co_ent
    )

    agent.optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(agent.model.parameters(), 0.5)
    agent.optimizer.step()

    return obs, loss.item(), actloss.item(), criticloss.item(), entropy.item(), rewards, terminations, truncations


def evaluate_a2c(env, agent, episodes=20, seed=10000):
    episode_total=[]

    for ep in range(episodes):
        ep_reward=0
        obs, _= env.reset(seed=seed+ep)
        done= False

        while not done:
            action= agent.select_action(obs, greedy=True)
            obs, reward, terminated, truncated, info= env.step(action)
            done= terminated or truncated
            ep_reward+=reward

        episode_total.append(ep_reward)

    return episode_total


def train_a2c(env, agent, episodes=500, seed=42,
              print_every=10, eval_env=None,
              eval_every=10, eval_episodes=5):

    ep_rewards=[]
    losses=[]
    actor_losses=[]
    critic_losses=[]
    entropies=[]

    best_eval= -np.inf
    best_model= None

    for ep in range(episodes):
        obs, _= env.reset(seed=seed+ep)
        ep_total=0
        done= False

        while not done:
            obs, loss, actloss, criticloss, entropy, rewards, terminations, truncations= trainfunction(env, agent, obs)

            losses.append(loss)
            actor_losses.append(actloss)
            critic_losses.append(criticloss)
            entropies.append(entropy)

            ep_total+= rewards.sum()
            done= bool(terminations[-1] or truncations[-1])

        ep_rewards.append(ep_total)

        if (ep+1) % print_every == 0:
            print("Episode:", ep+1,
                  "| Avg Reward:", round(np.mean(ep_rewards[-print_every:]), 3),
                  "| Actor Loss:", round(actor_losses[-1], 4),
                  "| Critic Loss:", round(critic_losses[-1], 4),
                  "| Entropy:", round(entropies[-1], 4))

        if eval_env is not None and (ep+1) % eval_every == 0:
            out= np.mean(evaluate_a2c(
                eval_env, agent, episodes=eval_episodes, seed=5000
            ))

            if out > best_eval:
                best_eval= out
                best_model= deepcopy(agent.model.state_dict())

    if best_model is not None:
        agent.model.load_state_dict(best_model)

    return ep_rewards, losses, actor_losses, critic_losses, entropies
