# Development checkpoint

## Scope and decisions

- Build the complete Lab 08 program with the student making the key design choices.
- Declare AI assistance accurately in DESIGN.md.
- Student chose readable JSON checkpoints.
- Student chose pytest and saving evaluation metrics in each checkpoint.
- Use simple student-style prose, no emoji or long dashes; no Co-authored-by trailers.
- Give the student a five-minute answer window while doing independent work after asking questions.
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
- Implemented training, evaluation, and versioned JSON storage with checksums and atomic replacement.
- Initial test suite: 55 passed. Covers reference-loop equality, session boundaries,
  RNG/visit restoration, corrupt files, and failed replacement preserving the old checkpoint.
- Installed pytest 9.0.2 and pinned its dependencies in requirements.txt.
- Implemented train/evaluate/compare CLI with short errors and resume-setting checks.
- Full test suite: 89 passed in 22.45 seconds, including separate-process resume tests.

## Next

- Add CI, write README and DESIGN, and verify a fresh-clone install.
- Make real incremental commits using the existing `gitx` Narxoz wrapper.

## Commands and resources

- Python: `.venv\Scripts\python.exe`; version and pip checks passed.
- Install: `.venv\Scripts\python.exe -m pip install -r requirements.txt`.
- No background service, port, database, or persistent process was started by this chat.
- Chat-created files: `.venv/`, `shoplearn/__init__.py`, `shoplearn/learners.py`,
  `requirements.txt`, and this checkpoint. `.gitignore` was extended.
- Local Narxoz-profile commit: `84fc331 Reuse Lab 07 learners and pin NumPy`.
- Local Narxoz-profile commit: `57643d2 Save and restore complete training state with regression tests`.
- No pushes made by this chat yet.
