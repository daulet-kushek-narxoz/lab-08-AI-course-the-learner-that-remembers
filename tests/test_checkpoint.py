import hashlib
import json

import numpy as np
import pytest

from lab08_core import greedy_policy, legal_mask, run_value_iteration, score_policy
from shoplearn.checkpoint import CheckpointError, load_checkpoint, save_checkpoint
from shoplearn.learners import bellman_backup
from shoplearn.training import GAMMA, Settings, new_training, train_days


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "state.json"
    training = new_training(Settings(200, 42))
    train_days(training, 137)
    save_checkpoint(path, training)
    return path


def test_saved_evaluation_matches_core(checkpoint):
    training, evaluation = load_checkpoint(checkpoint)
    policy = greedy_policy(training.q, legal_mask(training.env.params))
    assert evaluation["score"] == score_policy(training.env.params, policy, GAMMA)
    assert evaluation["optimum"] == run_value_iteration(
        training.env.params, GAMMA, bellman_backup
    ).score
    assert evaluation["regret"] == evaluation["optimum"] - evaluation["score"]
    assert evaluation["q_sha256"] == hashlib.sha256(
        np.ascontiguousarray(training.q, dtype="<f8").tobytes()
    ).hexdigest()


@pytest.mark.parametrize("content", [
    "", "{", "[]", "null", '{"format_version": 999}',
    '{"format_version": 1, "format_version": 1}',
    '{"format_version": 1, "q": NaN}',
])
def test_invalid_json_or_version(tmp_path, content):
    path = tmp_path / "bad.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(CheckpointError):
        load_checkpoint(path)


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="cannot read checkpoint"):
        load_checkpoint(tmp_path / "missing.json")


@pytest.mark.parametrize("mutation", ["truncate", "edit", "binary"])
def test_corruption_is_detected(checkpoint, mutation):
    content = checkpoint.read_bytes()
    if mutation == "truncate":
        content = content[: len(content) // 2]
    elif mutation == "edit":
        content = content.replace(b'"fee": 200', b'"fee": 201')
    else:
        content = b"\xff\xfe\x00"
    checkpoint.write_bytes(content)
    with pytest.raises(CheckpointError):
        load_checkpoint(checkpoint)


@pytest.mark.parametrize("field,value", [
    ("days_trained", -1),
    ("days_trained", True),
    ("q", [[0]]),
    ("visits", [[0]]),
    ("environment", {"stock": None, "day": 0, "rng": None}),
    ("agent_rng", {}),
    ("evaluation", {}),
])
def test_invalid_fields_even_with_valid_checksum(checkpoint, field, value):
    data = json.loads(checkpoint.read_text(encoding="utf-8"))
    data.pop("checksum")
    data[field] = value
    data["checksum"] = hashlib.sha256(json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()
    checkpoint.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CheckpointError):
        load_checkpoint(checkpoint)


def test_failed_replace_preserves_existing_file(checkpoint, monkeypatch):
    import shoplearn.checkpoint as storage

    original = checkpoint.read_bytes()
    training, _ = load_checkpoint(checkpoint)
    train_days(training, 1)

    def fail_replace(*args):
        raise PermissionError(13, "test: file is locked")

    monkeypatch.setattr(storage.os, "replace", fail_replace)
    with pytest.raises(CheckpointError, match="cannot write"):
        save_checkpoint(checkpoint, training)
    assert checkpoint.read_bytes() == original
    assert list(checkpoint.parent.glob("*.tmp")) == []


def test_policy_types_are_validated(checkpoint):
    data = json.loads(checkpoint.read_text(encoding="utf-8"))
    data.pop("checksum")
    data["evaluation"]["policy"] = [float(order) for order in data["evaluation"]["policy"]]
    data["checksum"] = hashlib.sha256(json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()
    checkpoint.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CheckpointError, match="policy must contain integers"):
        load_checkpoint(checkpoint)
