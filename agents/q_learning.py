
import numpy as np
from collections import defaultdict


def helper_state(observation):
    state= []
    for i in range(0, len(observation)-6, 7):
        missing= observation[i]
        outlier= observation[i+2]
        formatting= observation[i+3]
        numeric= observation[i+4]
        present= observation[i+6]

        if present==0:
            continue

        state.extend([
            int(missing>0),
            int(outlier>0),
            int(formatting>0),
            int(numeric)
        ])

    duplicate= observation[-5]
    quality= observation[-3]
    remaining_steps= observation[-2]
    remaining_rows= observation[-1]

    state.extend([
        int(duplicate>0),
        min(10, int(quality*10)),
        min(5, int(remaining_steps*5)),
        min(10, int(remaining_rows*10))
    ])

    return tuple(state)


def helper_train_qlearning(env, gamma=0.95, epsilondecay=0.99, episodes=1000, seed=42):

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
        for i in range(maxinimumsteps):
            if rng.random() < epsilon:
                action= env.action_space.sample()
            else:
                action= np.argmax(qtable[state])
            nextobs, reward, terminated, truncated, info=env.step(action)
            nextstate= helper_state(nextobs)
            if terminated or truncated:
                qtable[state][action]= qtable[state][action] + alpha*(reward - qtable[state][action])
            else:
                qtable[state][action]= qtable[state][action] + alpha*(reward + gamma*(np.max(qtable[nextstate])) - qtable[state][action])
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


def helper_evaluation(env, qtable, episodes=20, seed=10000):
    reward_ep_test= []
    for ep in range(episodes):
        observation, info= env.reset(seed=seed+ep)
        state= helper_state(observation)
        cum_rew= 0
        for i in range(env.max_steps):
            action= np.argmax(qtable.get(state, np.zeros(env.action_space.n)))
            nextobs, reward, terminated, truncated, info=env.step(action)
            nextstate= helper_state(nextobs)
            cum_rew= cum_rew+reward
            state= nextstate
            if terminated:
                break
            if truncated:
                break
        reward_ep_test.append(cum_rew)
    return reward_ep_test
