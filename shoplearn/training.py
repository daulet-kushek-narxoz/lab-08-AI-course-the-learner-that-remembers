"""The Lab 07 training loop, with its state kept between sessions."""

from dataclasses import dataclass
import math

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95


@dataclass(frozen=True)
class Settings:
    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    def __post_init__(self):
        if type(self.fee) is not int or self.fee < 0:
            raise ValueError("fee must be an integer >= 0")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be an integer >= 0")
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if math.isnan(self.half_life) or self.half_life <= 0:
            raise ValueError("half-life must be positive (inf is allowed)")
        if not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")


@dataclass
class TrainingState:
    settings: Settings
    q: np.ndarray
    visits: np.ndarray
    env: InventoryEnv
    agent_rng: np.random.Generator
    days_trained: int = 0


def new_training(settings):
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    env = InventoryEnv(ShopParams(order_fixed_cost=settings.fee))
    env.reset(seed=env_seed)
    mask = legal_mask(env.params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    return TrainingState(
        settings, q, np.zeros(mask.shape), env, np.random.default_rng(agent_seed)
    )


def train_days(training, days):
    """Run only the requested new days, in the same order as run_q_learning."""
    if type(days) is not int or days < 1:
        raise ValueError("days must be an integer >= 1")
    settings = training.settings
    mask = legal_mask(training.env.params)
    state = training.env.get_state()["stock"]
    for _ in range(days):
        action = epsilon_greedy(
            training.q, state, settings.epsilon, mask, training.agent_rng
        )
        next_state, reward, terminated, truncated, _ = training.env.step(action)
        step = settings.alpha / (
            1.0 + training.visits[state, action] / settings.half_life
        )
        training.visits[state, action] += 1
        q_update(training.q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            # Keep the demand RNG stream. Update before resetting the stock.
            state, _ = training.env.reset()
        training.days_trained += 1
