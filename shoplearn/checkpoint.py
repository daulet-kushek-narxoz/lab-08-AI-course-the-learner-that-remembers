"""Readable JSON checkpoints with validation and atomic replacement."""

from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from lab08_core import InventoryEnv, ShopParams, greedy_policy, legal_mask
from shoplearn.evaluation import evaluate_training, q_sha256
from shoplearn.training import Settings, TrainingState

FORMAT_VERSION = 1


class CheckpointError(ValueError):
    """A checkpoint cannot be read, validated, or written."""


def _checksum(data):
    encoded = json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def save_checkpoint(path, training):
    evaluation = evaluate_training(training)
    settings = asdict(training.settings)
    if math.isinf(settings["half_life"]):
        settings["half_life"] = "inf"
    mask = legal_mask(training.env.params)
    q = [
        [float(value) if allowed else None for value, allowed in zip(row, legal)]
        for row, legal in zip(training.q, mask)
    ]
    data = {
        "format_version": FORMAT_VERSION,
        "settings": settings,
        "days_trained": training.days_trained,
        "q": q,
        "visits": [[int(value) for value in row] for row in training.visits],
        "environment": training.env.get_state(),
        "agent_rng": training.agent_rng.bit_generator.state,
        "evaluation": evaluation,
    }
    document = {**data, "checksum": _checksum(data)}
    text = json.dumps(document, indent=2, allow_nan=False) + "\n"
    path = Path(path)
    temporary = None
    try:
        # The temporary file is on the same filesystem. Windows requires it closed
        # before replace(), including when --resume and --out name the same file.
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except OSError as exc:
        raise CheckpointError(f"cannot write checkpoint '{path}': {exc.strerror}") from exc
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return evaluation


def _object_without_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate field '{key}'")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"invalid JSON number {value}")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _restore(data):
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    version = data.get("format_version")
    if type(version) is not int or version != FORMAT_VERSION:
        raise ValueError("unsupported checkpoint format version")
    saved_checksum = data.pop("checksum")
    if not isinstance(saved_checksum, str) or saved_checksum != _checksum(data):
        raise ValueError("checkpoint checksum does not match")

    raw_settings = dict(data["settings"])
    if raw_settings["half_life"] == "inf":
        raw_settings["half_life"] = float("inf")
    for name in ("alpha", "epsilon"):
        if not _number(raw_settings[name]):
            raise ValueError(f"invalid saved {name}")
    half_life = raw_settings["half_life"]
    if type(half_life) not in (int, float):
        raise ValueError("invalid saved half-life")
    settings = Settings(**raw_settings)
    days = data["days_trained"]
    if type(days) is not int or days < 1:
        raise ValueError("invalid days_trained")

    params = ShopParams(order_fixed_cost=settings.fee)
    mask = legal_mask(params)
    raw_q, raw_visits = data["q"], data["visits"]
    for name, table in (("q", raw_q), ("visits", raw_visits)):
        if not isinstance(table, list) or len(table) != params.n_states:
            raise ValueError(f"{name} must have 11 rows")
        if any(not isinstance(row, list) or len(row) != params.n_actions for row in table):
            raise ValueError(f"{name} must have 11 columns")
    q = np.full(mask.shape, -np.inf)
    visits = np.zeros(mask.shape)
    visit_total = 0
    for state in range(params.n_states):
        for action in range(params.n_actions):
            value, count = raw_q[state][action], raw_visits[state][action]
            if type(count) is not int or count < 0:
                raise ValueError("visit counts must be nonnegative integers")
            if mask[state, action]:
                if not _number(value):
                    raise ValueError("legal Q values must be finite numbers")
                q[state, action] = value
            elif value is not None or count != 0:
                raise ValueError("illegal actions must have null Q and zero visits")
            visits[state, action] = count
            visit_total += count
    if visit_total != days:
        raise ValueError("visit counts do not add up to days_trained")

    env_state = data["environment"]
    stock, day = env_state["stock"], env_state["day"]
    if type(stock) is not int or not 0 <= stock <= params.capacity:
        raise ValueError("invalid saved stock")
    if type(day) is not int or day != days % params.horizon:
        raise ValueError("saved episode day does not match days_trained")
    if day == 0 and stock != params.start_stock:
        raise ValueError("an episode must restart at start_stock")
    if not isinstance(env_state["rng"], dict):
        raise ValueError("missing demand RNG state")
    env = InventoryEnv(params)
    env.set_state(env_state)
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = data["agent_rng"]
    training = TrainingState(settings, q, visits, env, agent_rng, days)

    evaluation = data["evaluation"]
    if not isinstance(evaluation, dict):
        raise ValueError("saved evaluation must be an object")
    for name in ("days_trained", "fee", "seed"):
        if type(evaluation[name]) is not int:
            raise ValueError(f"invalid evaluation {name}")
    policy = evaluation["policy"]
    if not isinstance(policy, list) or any(type(order) is not int for order in policy):
        raise ValueError("saved policy must contain integers")
    expected = {
        "days_trained": days, "fee": settings.fee, "seed": settings.seed,
        "q_sha256": q_sha256(q),
        "policy": greedy_policy(q, mask).probs.argmax(axis=1).tolist(),
    }
    if any(evaluation[key] != value for key, value in expected.items()):
        raise ValueError("saved evaluation does not match the training state")
    if not all(_number(evaluation[key]) for key in ("score", "optimum", "regret")):
        raise ValueError("saved scores must be finite numbers")
    if evaluation["regret"] != evaluation["optimum"] - evaluation["score"]:
        raise ValueError("saved regret does not match the scores")
    return training, evaluation


def load_checkpoint(path):
    try:
        data = json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_object_without_duplicates,
            parse_constant=_reject_constant,
        )
        return _restore(data)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        detail = exc.strerror if isinstance(exc, OSError) else str(exc)
        raise CheckpointError(f"cannot read checkpoint '{path}': {detail}") from exc
