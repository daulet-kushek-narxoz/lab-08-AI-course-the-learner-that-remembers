import json
from pathlib import Path
import subprocess
import sys

import pytest

from lab08_core import ShopParams, compare_strategies
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import GAMMA

ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "shoplearn", *map(str, args)],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )


def successful_json(*args):
    process = run_cli(*args)
    assert process.returncode == 0, process.stderr
    assert process.stderr == ""
    value = json.loads(process.stdout)
    assert isinstance(value, dict)
    return value


def test_separate_process_resume_and_evaluation(tmp_path):
    resumed = tmp_path / "resumed.json"
    whole = tmp_path / "whole.json"
    common = ("--fee", 200, "--seed", 42)
    successful_json("train", *common, "--days", 137, "--out", resumed)
    successful_json("train", *common, "--days", 163, "--resume", resumed, "--out", resumed)
    successful_json("train", *common, "--days", 300, "--out", whole)
    evaluation = successful_json("evaluate", resumed)
    assert evaluation == successful_json("evaluate", whole)
    assert evaluation["days_trained"] == 300
    assert evaluation["fee"] == 200
    assert evaluation["seed"] == 42
    assert len(evaluation["policy"]) == 11
    assert all(type(order) is int and 0 <= order <= 10 - stock
               for stock, order in enumerate(evaluation["policy"]))
    assert len(evaluation["q_sha256"]) == 64


def test_resume_inherits_nondefault_settings(tmp_path):
    path = tmp_path / "state.json"
    whole = tmp_path / "whole.json"
    common = ("--fee", 0, "--seed", 7)
    options = ("--alpha", 0.8, "--half-life", "inf", "--epsilon", 0.45)
    successful_json("train", *common, *options, "--days", 99, "--out", path)
    successful_json("train", *common, "--days", 2, "--resume", path, "--out", path)
    successful_json("train", *common, *options, "--days", 101, "--out", whole)
    assert successful_json("evaluate", path) == successful_json("evaluate", whole)


@pytest.mark.parametrize("option,value", [
    ("--fee", 201), ("--seed", 43), ("--alpha", 0.6),
    ("--half-life", 51), ("--epsilon", 0.3),
])
def test_mismatch_preserves_file(tmp_path, option, value):
    path = tmp_path / "state.json"
    successful_json("train", "--fee", 200, "--seed", 42, "--days", 1, "--out", path)
    original = path.read_bytes()
    options = {"--fee": 200, "--seed": 42}
    options[option] = value
    flattened = [item for pair in options.items() for item in pair]
    process = run_cli("train", *flattened, "--days", 1, "--resume", path, "--out", path)
    assert process.returncode != 0
    assert "does not match" in process.stderr
    assert "Traceback" not in process.stderr
    assert process.stdout == ""
    assert path.read_bytes() == original


@pytest.mark.parametrize("option,value", [
    ("--fee", "-1"), ("--fee", "1.5"), ("--days", "0"),
    ("--seed", "-1"), ("--seed", "text"),
    ("--alpha", "0"), ("--alpha", "1.1"), ("--alpha", "nan"),
    ("--alpha", "inf"), ("--half-life", "0"), ("--half-life", "-1"),
    ("--half-life", "nan"), ("--epsilon", "-0.1"),
    ("--epsilon", "1.1"), ("--epsilon", "nan"),
])
def test_bad_train_arguments_do_not_write(tmp_path, option, value):
    path = tmp_path / "out.json"
    options = {"--fee": "200", "--seed": "42", "--days": "1"}
    options[option] = value
    flattened = [item for pair in options.items() for item in pair]
    process = run_cli("train", *flattened, "--out", path)
    assert process.returncode != 0
    assert process.stderr.startswith("error:")
    assert "Traceback" not in process.stderr
    assert process.stdout == ""
    assert not path.exists()


@pytest.mark.parametrize("args", [
    (), ("train",), ("evaluate",), ("unknown",),
    ("compare", "--fee", 200, "--days", 1, "--n-seeds", 1),
    ("compare", "--fee", -1, "--days", 1, "--n-seeds", 2),
    ("compare", "--fee", 200, "--days", 0, "--n-seeds", 2),
])
def test_missing_and_bad_commands(args):
    process = run_cli(*args)
    assert process.returncode != 0
    assert process.stderr.startswith("error:")
    assert "Traceback" not in process.stderr
    assert process.stdout == ""


@pytest.mark.parametrize("content", [None, "{", '{"format_version": 999}'])
def test_bad_checkpoint_has_short_error_and_no_output(tmp_path, content):
    path = tmp_path / "bad.json"
    out = tmp_path / "out.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    for args in [
        ("evaluate", path),
        ("train", "--fee", 200, "--seed", 42, "--days", 1, "--resume", path, "--out", out),
    ]:
        process = run_cli(*args)
        assert process.returncode != 0
        assert "cannot read checkpoint" in process.stderr
        assert "Traceback" not in process.stderr
        assert process.stdout == ""
        assert not out.exists()


def test_missing_output_directory(tmp_path):
    process = run_cli(
        "train", "--fee", 200, "--seed", 42, "--days", 1,
        "--out", tmp_path / "missing" / "state.json",
    )
    assert process.returncode != 0
    assert "cannot write checkpoint" in process.stderr
    assert "Traceback" not in process.stderr


def test_compare_uses_core_results():
    result = successful_json("compare", "--fee", 200, "--days", 30, "--n-seeds", 2)
    expected = compare_strategies(
        ShopParams(order_fixed_cost=200), GAMMA, backup=bellman_backup,
        choose_action=epsilon_greedy, update=q_update, q_steps=30, seeds=(0, 1),
    )
    assert result["fee"] == 200
    assert result["days"] == 30
    assert result["n_seeds"] == 2
    assert result["optimum"] == expected.optimum
    assert result["routes"] == [
        {key: row[key] for key in ("route", "runs", "regret_mean", "score_sd")}
        for row in expected.rows()
    ]
