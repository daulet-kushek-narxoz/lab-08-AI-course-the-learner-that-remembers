import numpy as np
import pytest

from lab08_core import (
    InventoryEnv, ShopParams, check_bellman_backup, check_q_learning, run_q_learning,
)
from shoplearn.checkpoint import load_checkpoint, save_checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import GAMMA, Settings, new_training, train_days


def test_instructor_checks():
    check_bellman_backup(bellman_backup)
    check_q_learning(epsilon_greedy, q_update)


@pytest.mark.parametrize("days", [1, 99, 100, 101, 273])
@pytest.mark.parametrize("settings", [
    Settings(0, 0),
    Settings(200, 42, 0.7, 12.5, 0.35),
    Settings(500, 7, 1.0, float("inf"), 1.0),
    Settings(20, 2, 0.3, 1.0, 0.0),
])
def test_matches_reference_loop(days, settings):
    captured = []

    def capture_update(q, *args):
        q_update(q, *args)
        captured[:] = [q.copy()]

    run_q_learning(
        ShopParams(order_fixed_cost=settings.fee), GAMMA, days, settings.seed,
        epsilon_greedy, capture_update, settings.alpha, settings.half_life,
        settings.epsilon,
    )
    training = new_training(settings)
    train_days(training, days)
    assert training.q.tobytes() == captured[0].tobytes()
    assert training.days_trained == days


@pytest.mark.parametrize("sessions", [
    [1, 1], [37, 64], [99, 1], [100, 1], [101, 199], [43, 60, 98, 100],
])
@pytest.mark.parametrize("half_life", [50.0, float("inf")])
def test_resume_is_bitwise_equal(tmp_path, sessions, half_life):
    settings = Settings(200, 42, half_life=half_life)
    uninterrupted = new_training(settings)
    train_days(uninterrupted, sum(sessions))
    resumed = new_training(settings)
    path = tmp_path / "state.json"
    for days in sessions:
        train_days(resumed, days)
        save_checkpoint(path, resumed)
        resumed, _ = load_checkpoint(path)
    assert resumed.q.tobytes() == uninterrupted.q.tobytes()
    assert resumed.visits.tobytes() == uninterrupted.visits.tobytes()
    assert resumed.env.get_state() == uninterrupted.env.get_state()
    assert resumed.agent_rng.bit_generator.state == uninterrupted.agent_rng.bit_generator.state
    assert resumed.days_trained == sum(sessions)


def test_resume_only_steps_new_days(tmp_path, monkeypatch):
    training = new_training(Settings(200, 42))
    train_days(training, 137)
    path = tmp_path / "state.json"
    save_checkpoint(path, training)
    steps = []
    original = InventoryEnv.step

    def counted_step(env, action):
        steps.append(action)
        return original(env, action)

    monkeypatch.setattr(InventoryEnv, "step", counted_step)
    resumed, _ = load_checkpoint(path)
    assert steps == []
    train_days(resumed, 23)
    assert len(steps) == 23
    assert resumed.days_trained == 160


def test_ties_choose_smaller_legal_order():
    mask = np.zeros((11, 11), dtype=bool)
    mask[8, :3] = True
    q = np.full((11, 11), 1000.0)
    q[8, :3] = [0, 5, 5]
    assert epsilon_greedy(q, 8, 0, mask, np.random.default_rng(0)) == 1
