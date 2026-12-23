
import numpy as np
from collections import defaultdict
from agents.q_learning import helper_state, helper_evaluation


def helper_train_sarsa_det(env, gamma=0.95, epsilondecay=0.99, episodes=1000, seed=42):

    qtable= defaultdict(lambda: np.zeros(env.action_space.n))
    epsilon= 1.0
    minimum_eps= 0.01
    alpha= 0.1
    maxinimumsteps= env.max_steps

    reward_ep= []
    epsilonval=[]

    rng= np.random.default_rng(seed)
    env.action_space.seed(seed)

    for ep in range(episodes):
        observation, info= env.reset(seed=seed+ep)
        state= helper_state(observation)
        cum_rew= 0
        if rng.random() < epsilon:
            action= env.action_space.sample()
        else:
            action= np.argmax(qtable[state])
        for i in range(maxinimumsteps):
            nextobs, reward, terminated, truncated, info=env.step(action)
            nextstate= helper_state(nextobs)
            if terminated or truncated:
                qtable[state][action]= qtable[state][action] + alpha*(reward - qtable[state][action])
            else:
                if rng.random() < epsilon:
                    nextaction= env.action_space.sample()
                else:
                    nextaction= np.argmax(qtable[nextstate])
                qtable[state][action]= qtable[state][action] + alpha*(reward + gamma*qtable[nextstate][nextaction] - qtable[state][action])
                action= nextaction
            state= nextstate

            cum_rew= cum_rew+reward
            if terminated:
                break
            if truncated:
                break
        reward_ep.append(cum_rew)
        epsilonval.append(epsilon)
        epsilon=max(epsilon*epsilondecay, minimum_eps)

        if (ep+1)%50==0:
            print(f"ep {ep+1}/{episodes} | avg reward {np.mean(reward_ep[-50:]):.3f} | eps {epsilon:.3f}")

    return dict(qtable), reward_ep, epsilonval


def helper_evaluation_sarsa_det(env, qtable, episodes=20, seed=10000):
    return helper_evaluation(env, qtable, episodes, seed)
