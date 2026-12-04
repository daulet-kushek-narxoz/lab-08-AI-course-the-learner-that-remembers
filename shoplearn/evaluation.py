"""Compute the results that are stored with each trained table."""

import hashlib

import numpy as np

from lab08_core import greedy_policy, legal_mask, run_value_iteration, score_policy
from shoplearn.learners import bellman_backup
from shoplearn.training import GAMMA


def q_sha256(q):
    return hashlib.sha256(
        np.ascontiguousarray(q, dtype="<f8").tobytes()
    ).hexdigest()


def evaluate_training(training):
    params = training.env.params
    policy = greedy_policy(training.q, legal_mask(params))
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    return {
        "days_trained": training.days_trained,
        "fee": training.settings.fee,
        "seed": training.settings.seed,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": policy.probs.argmax(axis=1).tolist(),
        "q_sha256": q_sha256(training.q),
    }
