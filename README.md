# Lab 08: The learner that remembers

This is my Lab 07 shop learner turned into a command-line program. It can save
its training state and continue in another process. The shop is supplied in
`lab08_core.py`; I kept that file unchanged.

The program uses Python 3.12 and NumPy. No API key, GPU, or notebook is needed.

## Install and test

On Windows, open PowerShell and run:

```powershell
git clone https://github.com/daulet-kushek-narxoz/lab-08-AI-course-the-learner-that-remembers.git
cd lab-08-AI-course-the-learner-that-remembers
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

The commands use the environment's Python directly, so activation is optional.
All commands below run from the repository root.

On Linux or macOS, the installation is:

```bash
git clone https://github.com/daulet-kushek-narxoz/lab-08-AI-course-the-learner-that-remembers.git
cd lab-08-AI-course-the-learner-that-remembers
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

Use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe` for the remaining
commands, and `mkdir -p checkpoints` to create the output directory.

## Train, stop, and continue

Create the output directory and train for 137 days:

```powershell
New-Item -ItemType Directory -Force checkpoints | Out-Null
.\.venv\Scripts\python.exe -m shoplearn train --fee 200 --days 137 --seed 42 --out checkpoints/resumed.json
```

The process exits after saving the checkpoint. A later process can train for
863 more days, using the same file as input and output:

```powershell
.\.venv\Scripts\python.exe -m shoplearn train --fee 200 --days 863 --seed 42 --resume checkpoints/resumed.json --out checkpoints/resumed.json
.\.venv\Scripts\python.exe -m shoplearn evaluate checkpoints/resumed.json
```

`--days` counts only the new days. The total in this example is 1000.
To check it against one uninterrupted run:

```powershell
.\.venv\Scripts\python.exe -m shoplearn train --fee 200 --days 1000 --seed 42 --out checkpoints/whole.json
.\.venv\Scripts\python.exe -m shoplearn evaluate checkpoints/whole.json
```

Both evaluations must have the same `q_sha256`. My local run of these commands
printed `fd95f37a5cd24d350146ed60e6efe4c325da1ba68443cba3070ad3b4944d2c31`.
The tests also compare the complete table bytes, visit counts, and RNG states.
Old days are not replayed.

## Command reference

With the environment activated, the interface is:

```text
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                         [--alpha A] [--half-life H] [--epsilon E]
python -m shoplearn evaluate FILE
python -m shoplearn compare --fee F --days N --n-seeds K
```

| Argument | Allowed values | Default |
|---|---|---|
| `--fee` | Integer >= 0; fixed cost paid on a day with an order | Required |
| `--days` | Integer >= 1; new training days in train, Q-learning days in compare | Required |
| `--seed` | Integer >= 0 | Required for train |
| `--out` | Output checkpoint path; its parent directory must exist | Required for train |
| `--resume` | Input checkpoint path | Start a new run |
| `--alpha` | Number in (0, 1] | 0.5 |
| `--half-life` | Positive number or `inf` | 50 |
| `--epsilon` | Number in [0, 1] | 0.2 |
| `--n-seeds` | Integer >= 2; compare uses seeds 0 through K-1 | Required for compare |

Gamma is fixed at 0.95. The step size for a pair is
`alpha / (1 + previous_visits / half_life)`.
When resuming, fee and seed must match the file. Omitted alpha, half-life, and
epsilon are read from the file; explicitly supplied values must match it.

`train` prints a JSON summary after saving successfully.
`evaluate` prints exactly one JSON object:

| Key | Meaning |
|---|---|
| `days_trained` | Total training days across sessions |
| `fee`, `seed` | Saved run settings |
| `score` | Exact expected discounted return of the greedy policy from the starting stock |
| `optimum` | Score of value iteration using my Lab 07 backup |
| `regret` | `optimum - score` |
| `policy` | Orders for stock levels 0 through 10; ties choose the smaller order |
| `q_sha256` | SHA-256 of the C-contiguous little-endian float64 Q-table bytes |

The checkpoint keeps these evaluation values. Training recomputes them after
new days; evaluate validates and reads them without running value iteration again.
A larger training budget does not guarantee a better score for every run.

To compare the three routes:

```powershell
.\.venv\Scripts\python.exe -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

This uses the supplied `compare_strategies`, including its default sweep budget.
The output is one JSON object containing fee, days, n_seeds, optimum, and routes.
Each route has its name, runs, regret_mean, and score_sd. The names are
`order-up-to sweep`, `value iteration`, and `Q-learning`.

## Checkpoints and errors

Checkpoints are versioned JSON. Illegal Q entries are `null` in the file and
`-inf` in memory. An infinite half-life is stored as the string `"inf"`.
A checksum detects accidental changes. It is not an authentication signature.
The file includes the table, visits, environment state, both RNG states,
settings, total days, and evaluation.

A missing or damaged checkpoint, unsupported version, invalid argument, or
resume mismatch returns a nonzero exit code with a short message on stderr.
It does not print a traceback or change the output file. A successful save
replaces the destination only after the temporary file has been written.
Keep local checkpoints inside `checkpoints/`, which is ignored by Git.

## Tests and project files

Run all tests with `python -m pytest -q` using the environment's Python.
They cover the supplied learner checks, equality with the reference training
loop, resume inside and between episodes, no replay, separate processes,
invalid inputs, damaged files, failed writes, evaluation, and comparison.
GitHub Actions runs them on Python 3.12 on Linux and Windows for every push and
pull request. The workflow uses the official
[checkout](https://github.com/actions/checkout) and
[setup-python](https://github.com/actions/setup-python) actions.

| File | Purpose |
|---|---|
| `shoplearn/learners.py` | Three functions copied from my Lab 07 notebook |
| `shoplearn/training.py` | Training state and the resumable day loop |
| `shoplearn/checkpoint.py` | JSON validation, loading, and saving |
| `shoplearn/evaluation.py` | Policy scores and the Q-table hash |
| `shoplearn/__main__.py` | Command-line arguments and output |
| `lab08_core.py` | Unchanged supplied shop and comparison code |
| `tests/` | Regression tests |
| `DESIGN.md` | Storage decisions, failure cases, and AI-use declaration |

For submission, use the GitHub URL of the final pushed commit. Get its SHA with
`git rev-parse HEAD`. The repository must remain public until grades are posted.
