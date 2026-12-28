
import numpy as np
import torch
from torch.distributions import Categorical
from copy import deepcopy

from agents.a2c import A2CAgent, computereturns, device


class PPOAgent(A2CAgent):
    def __init__(self, n_inputs, n_actions, hidden=64, lr=0.0003,
                 gamma=0.99, co_ent=0.01, maxt=20,
                 ppoepochs=4, clip=0.2):

        super().__init__(n_inputs, n_actions, hidden=hidden, lr=lr,
                         gamma=gamma, co_ent=co_ent, maxt=maxt)

        self.ppoepochs= ppoepochs
        self.clip= clip


def findloss(logits, values, action, returns, logprobsold, advantage, clip, co_ent):
    dist= Categorical(logits=logits)
    logprobs = dist.log_prob(action)
    ratio= torch.exp(logprobs- logprobsold)
    a= ratio*advantage
    b= torch.clamp(ratio, 1-clip, 1 + clip)* advantage

    actloss= -(torch.min(a, b)).mean()
    criticloss= (returns-values.squeeze(-1)).pow(2).mean()
    entropy= dist.entropy().mean()
    loss= actloss + 0.5 * criticloss - co_ent * entropy

    return loss, actloss, criticloss, entropy


def collectrollout(env, agent, observation):
    list_states, list_actions, list_rew, list_terminated, list_truncated, list_nextval, list_logprobs= [],[],[],[],[],[],[]

    for _ in range(agent.maxt):
        with torch.no_grad():
            logits, val= agent.model(torch.tensor(
                observation, dtype=torch.float32, device=device))
            action= Categorical(logits=logits).sample()
            logprobs= Categorical(logits=logits).log_prob(action).item()
            action= action.item()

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
        list_logprobs.append(logprobs)

        observation= next_obs

        if terminated or truncated:
            break

    return (observation, np.array(list_states), np.array(list_actions),
            np.array(list_rew), np.array(list_terminated),
            np.array(list_truncated), np.array(list_nextval),
            np.array(list_logprobs))


def trainfunction(env, agent, observation):
    obs, states, actions, rewards, terminations, truncations, nextval, logprobsold= collectrollout(env, agent, observation)

    with torch.no_grad():
        logits, lastval= agent.model(torch.tensor(
            obs, dtype=torch.float32, device=device))

    returns= computereturns(
        rewards, terminations, truncations,
        nextval, lastval.item(), agent.gamma
    )

    states= torch.tensor(states, dtype=torch.float32, device=device)
    actions= torch.tensor(actions, dtype=torch.long, device=device)
    logprobsold= torch.tensor(logprobsold, dtype=torch.float32, device=device)

    with torch.no_grad():
        logits, val= agent.model(states)
        advantage= returns- val.squeeze(-1)

        if advantage.numel() > 1:
            advantage= (advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-8)

    for i in range(agent.ppoepochs):
        logits, val= agent.model(states)
        loss, actloss, criticloss, entropy= findloss(
            logits, val, actions, returns, logprobsold,
            advantage, agent.clip, agent.co_ent
        )

        agent.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.model.parameters(), 0.5)
        agent.optimizer.step()

    return obs, loss.item(), actloss.item(), criticloss.item(), entropy.item(), rewards, terminations, truncations


def evaluate_ppo(env, agent, episodes=20, seed=10000):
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


def train_ppo(env, agent, episodes=500, seed=42,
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
            out= np.mean(evaluate_ppo(
                eval_env, agent, episodes=eval_episodes, seed=5000
            ))

            if out > best_eval:
                best_eval= out
                best_model= deepcopy(agent.model.state_dict())

    if best_model is not None:
        agent.model.load_state_dict(best_model)

    return ep_rewards, losses, actor_losses, critic_losses, entropies
