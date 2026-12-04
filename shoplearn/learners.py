"""The three learning functions carried over from Lab 07's notebook."""

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2]  (shape: states x actions)."""
    # p_next[a, s, s2] @ v sums over the next state s2 -> shape (actions, states); transpose to (states, actions).
    # Illegal (s, a) pairs get whatever value comes out; the driver masks them away.
    return reward + gamma * (p_next @ v).T


def epsilon_greedy(q, state, epsilon, mask, rng):
    """With probability epsilon return a uniformly random order that fits, otherwise the best order that fits."""
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))                # explore: any order that fits, uniformly
    return int(legal[np.argmax(q[state, legal])])    # exploit: best legal order (ties -> smaller order)


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Update q[state, action] in place with one Q-learning step. Return nothing."""
    # Truncation, not termination: the target always looks ahead from next_state (the shop never ends).
    target = reward + gamma * q[next_state, mask[next_state]].max()
    q[state, action] += alpha * (target - q[state, action])
