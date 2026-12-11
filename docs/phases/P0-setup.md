# P0 — Setup

**Goal:** a working Python environment with GPU PyTorch, the repo skeleton, and ChessReD2K on disk with its annotation format documented.
Read `CLAUDE.md` and `ROADMAP.md` (Global Constraints) first.

---

### Task 0.1: Environment and repo skeleton

**Files:**
- Create: `pyproject.toml`, `requirements.txt`, `.gitignore`, `config.yaml`, `src/chess_solver/__init__.py`, `src/chess_solver/config.py`, `tests/test_env.py`, `tests/conftest.py`

**Interfaces:**
- Produces: `chess_solver.config.load_config(path: str | Path | None = None) -> dict` (default: `config.yaml` at repo root, found relative to the package, not the CWD); pytest marker `data` (skips when `data/chessred` is missing).

- [x] **Step 1:** Create conda env `chess-solver` (Python 3.11). Install PyTorch from the cu128 index (command in `CLAUDE.md`), then `requirements.txt`: numpy, opencv-python, scikit-image, scikit-learn, python-chess, streamlit, streamlit-image-coordinates, pillow, pyyaml, requests, matplotlib, pandas, tqdm, joblib, pytest. Pin versions you installed (`pip freeze` subset). Torch is installed separately (note the command at the top of `requirements.txt` as a comment).
- [x] **Step 2:** Verify the GPU:
  `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0)); print((torch.ones(2,device='cuda')*2).sum().item())"`
  Expected: CUDA version ≥ 12.8, `True`, a device name containing `5050`, and `4.0`. If not, stop and report to Ken.
- [x] **Step 3:** `pyproject.toml` (setuptools, src layout, package `chess_solver`), `pip install -e .`.
- [x] **Step 4:** `.gitignore`: `data/`, `models/`, `__pycache__/`, `.pytest_cache/`, `*.egg-info/`, `.streamlit/secrets.toml`, `results/**/debug/`.
- [x] **Step 5:** `config.yaml` with these keys (values filled by later phases where marked):
  ```yaml
  seed: 42
  paths: {chessred: data/chessred, own_set: data/own_set, patches: data/patches, models: models, results: results}
  patches: {width: 64, height: 128, height_factor: 1.0}   # height_factor tuned in P3
  detection: {max_side: 1000}
  engine: {api_url: "https://stockfish.online/api/s/v2.php", depth: 13, timeout_s: 10, local_path: null, local_time_s: 1.0}
  classifier: {default: cnn, cnn_path: models/resnet18_chessred.pt, hog_svm_path: models/hog_svm.joblib}
  ```
- [x] **Step 6:** Write `tests/test_env.py`: `test_load_config_has_sections` asserts keys `seed, paths, patches, engine, classifier` exist; `test_torch_imports` asserts `torch.__version__` exists. `tests/conftest.py` registers the `data` marker and skips those tests if `data/chessred` doesn't exist.
- [x] **Step 7:** `python -m pytest -q` → all pass.
- [x] **Step 8:** `git init` (if needed), first commit `chore: project skeleton`. Ask Ken for the GitHub remote URL if none is configured, then push.

### Task 0.2: ChessReD2K data and format notes

**Files:**
- Create: `scripts/inspect_chessred.py`, `docs/data.md`
- Modify: `docs/decisions.md` (licence)

**Interfaces:**
- Produces: `data/chessred/` containing the images and the annotation JSON; `docs/data.md` describing the exact JSON keys P2 will parse.

- [x] **Step 1:** Open https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f (version 2). Find the download files and the **licence**. If downloading needs a browser/login or the files are too large for the disk, stop and ask Ken to download them into `data/chessred/`. Prefer the ChessReD2K-only archive if one exists; otherwise download the full image archive + annotations.
- [x] **Step 2:** Record the licence name in `docs/decisions.md` under "Data".
- [x] **Step 3:** Write `scripts/inspect_chessred.py` that loads the annotation JSON and prints: top-level keys; category list (id → name); how pieces store square positions; how corners are stored (key names such as top-left/bottom-left, and which side is White's); split structure and the ChessReD2K subset's image counts per split; one full example record.
- [x] **Step 4:** Run it. Expected: ChessReD2K split counts **1442 / 330 / 306**. If different, stop and ask Ken.
- [x] **Step 5:** Write `docs/data.md`: folder layout, JSON keys, category-id → `position.CLASSES` mapping (e.g. `white-pawn → "P"`), corner key names → which ones are a1/h1/h8/a8 (per the dataset: corners are named relative to White's view, so "bottom-left" should be a1 — verify visually in P2 Task 2.2), image resolution(s).
- [x] **Step 6:** Commit `docs: ChessReD data format notes`.

## Results
- GPU check output: `2.11.0+cu128 12.8 True NVIDIA GeForce RTX 5050 Laptop GPU` / `4.0`
- ChessReD2K counts: 1442 / 330 / 306 (matches official); 2,078 images on disk, MD5s of `annotations.json` and `chessred2k.zip` match 4TU.
- Licence: CC BY-NC-SA 4.0
- Notes: empty squares have no annotation record (category 12 unused); dataset category ids order rook before knight, so map by name (see `docs/data.md`). Tests: `pytest -q tests/test_env.py` → 2 passed.
