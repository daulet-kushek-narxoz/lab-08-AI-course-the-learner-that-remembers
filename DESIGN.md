# Design notes

## 1. What the program remembers, and what it recomputes

I chose to use JSON so I can open a checkpoint and inspect its contents.
I also chose to save evaluation results, rather than run value iteration every
time I use evaluate. Training updates these results before saving.

| Information | Saved or recomputed? | Why |
|---|---|---|
| Q-table | Saved | These are the values learned so far. Illegal actions use null in JSON and become -inf on loading. |
| Visits for each state-action pair | Saved | The next step size depends on previous visits to that pair. |
| Current stock and day in the episode | Saved in environment | Continuing needs the actual current shop state. |
| Demand RNG state | Saved in environment | The next demand must match an uninterrupted run. |
| Action RNG state | Saved separately | Exploration must continue from the same random stream too. |
| Fee, seed, alpha, half-life, epsilon | Saved | Resume checks them and uses the saved settings. Infinite half-life is the string "inf". |
| Total days trained | Saved | Reports the total across sessions and checks the visit counts and episode day. |
| Score, optimum, regret, greedy policy, Q hash | Saved, recomputed after training | I wanted evaluate to read a ready result. These calculations do not change either training RNG. |
| Format version and checksum | Saved | Rejects unsupported files and detects accidental changes to their contents. |
| Legality mask | Recomputed from shop parameters | It only depends on the shop capacity. |
| Transition model and value iteration table | Recomputed when producing evaluation | They are small and can be obtained from the supplied shop. Only the resulting optimum is saved. |
| Gamma and the fixed shop defaults | Defined by the code for format version 1 | Gamma is 0.95; only the delivery fee varies. |

Saving the seed and total days alone would allow deterministic replay, but that
would train all the earlier days again. Each resume would cost the previous
days plus the new ones. A changed learner or RNG implementation could also give
a different replay. Saving the current state lets resume run only the new days,
as the assignment requires.

I kept the order of operations in `run_q_learning`: choose an action, step the
shop, calculate the step size from the old visit count, increment that count,
update Q, and then reset if the episode was truncated. The update still uses the
last next-state value at the boundary. The shop's RNG is not reseeded by reset.
The visits use float64 in memory, as in the reference loop, and integers in JSON.

The tests compare Q-table bytes with the supplied loop. They also compare a
continuous run with several saved sessions, including splits just before, at,
and after an episode boundary. Another test counts environment steps during
loading and continuing, so a replay implementation would fail it.

## 2. Tools and storage

| Choice | Alternative considered | Reason |
|---|---|---|
| JSON checkpoint | NumPy NPZ archive | JSON is readable without another program. It needs explicit handling for -inf and infinite half-life. |
| Standard-library argparse | Click | The program has only three subcommands. argparse handles them without another dependency. |
| pytest | Standard-library unittest | Parametrized tests make it easier to check many session splits and invalid arguments. |
| requirements.txt with exact versions | uv with uv.lock | pip and venv are enough for this small project. NumPy keeps the version used in my Lab 07 environment; test dependencies are pinned too. |
| GitHub Actions | GitLab CI | This repository is on GitHub, so the test results appear next to the commits. The workflow uses Python 3.12 on Linux and Windows. |

The checkpoint checksum is SHA-256 over the JSON contents without the checksum
field, with sorted keys and fixed separators. The Q hash is separate and follows
the exact byte format required by the assignment. Checksums detect accidental
damage; someone deliberately editing the file can calculate a new checksum.

A save writes to a temporary file in the output directory, flushes it, closes
it, and replaces the destination. Closing before replacement is needed on
Windows. This also allows the input and output checkpoint to be the same file.
The output directory must already exist.

## 3. Failure behaviour

| Failure | What the program does | Test |
|---|---|---|
| Missing checkpoint | Short stderr error and nonzero exit | test_missing_file; test_bad_checkpoint_has_short_error_and_no_output |
| Truncated, invalid, or edited JSON | Rejects it before training or writing output | test_corruption_is_detected; test_invalid_json_or_version |
| Unknown format version | Rejects it | test_invalid_json_or_version; test_bad_checkpoint_has_short_error_and_no_output |
| Invalid table, counts, RNG, or evaluation | Rejects invalid fields even if the checksum was recalculated | test_invalid_fields_even_with_valid_checksum |
| Missing or out-of-range argument | Short stderr error; output is not created | test_missing_and_bad_commands; test_bad_train_arguments_do_not_write |
| Fee, seed, or learning-setting mismatch | Rejects resume and preserves the old file | test_mismatch_preserves_file |
| Output directory missing | Short write error without a traceback | test_missing_output_directory |
| Replacement fails | Keeps the existing checkpoint and removes the temporary file | test_failed_replace_preserves_existing_file |

The program does not coordinate two processes writing to the same checkpoint.
Atomic replacement avoids a partially written file, but one process can still
overwrite the other's progress. Supporting that would need a file lock and a
check that the loaded revision has not changed. For now, use separate output
files for concurrent runs.

## 4. AI-use declaration

I used Codex to explain the assignment, inspect my Lab 07 notebook, set up the
local environment, write the Lab 08 program and tests, run checks, and draft the
README and this document. Codex produced the new Python modules, tests,
requirements file, GitHub Actions workflow, and development checkpoint notes.
It also updated .gitignore and made development commits under my Narxoz profile.

I chose JSON, pytest, and saving the evaluation results in the checkpoint.
The three learning functions were copied from my Lab 07 notebook
without changing their logic. That earlier lab used Claude Code assistance,
as declared in its JUSTIFICATION.md. The supplied lab08_core.py was not changed.
