# Development checkpoint

## Scope and decisions

- Build the complete Lab 08 program with the student making the key design choices.
- Declare AI assistance accurately in DESIGN.md.
- Student chose readable JSON checkpoints.
- Test framework discussion is pending: pytest or unittest. Do not assume approval of pytest yet.
- Lab 07 source: `../lab-07-AI-course/lab07_three_routes.ipynb`, code cells 6 and 9.
- Preserve Lab 07 files and the supplied `lab08_core.py` unchanged.

## Completed

- Inspected both repositories; both started with clean working trees.
- Created this repository's `.venv` using Python 3.12.10. It is ignored by Git.
- Found the three Lab 07 functions and copied their logic into `shoplearn/learners.py`.
- Pinned NumPy to 2.5.5, the version installed in Lab 07's environment.
- Added `checkpoints/` to `.gitignore` for local output.
- Installed NumPy in this repository's `.venv`; `pip check` passed.
- Compared Python ASTs: all three functions match the Lab 07 functions exactly.
- Ran `check_bellman_backup` and `check_q_learning`: both passed.
- `git diff --check` passed.

## Next

- Resolve the student's test-tool preference.
- Discuss/check the state needed for exact continuation, then implement training and JSON storage.
- Implement the CLI, evaluation, comparison, robust errors, tests, CI, README, and DESIGN.
- Make real incremental commits using the existing `gitx` Narxoz wrapper.

## Commands and resources

- Python: `.venv\Scripts\python.exe`; version and pip checks passed.
- Install: `.venv\Scripts\python.exe -m pip install -r requirements.txt`.
- No background service, port, database, or persistent process was started by this chat.
- Chat-created files: `.venv/`, `shoplearn/__init__.py`, `shoplearn/learners.py`,
  `requirements.txt`, and this checkpoint. `.gitignore` was extended.
- First milestone is ready for a local Narxoz-profile commit, `Reuse Lab 07 learners and pin NumPy`.
- No pushes made by this chat yet.
