# P4 — ResNet-18 classifier and the recognition pipeline

**Goal:** train a fine-tuned ResNet-18 square classifier on ChessReD2K (selected on val) and use it in the app to pre-fill the review board.
Test splits are not touched in this phase.

---

### Task 4.1: CNN module

**Files:** Create `src/chess_solver/cnn.py`, `tests/test_cnn.py`

**Interfaces — Produces:**
- `build_model(num_classes: int = 13, pretrained: bool = True) -> torch.nn.Module` — torchvision `resnet18(weights=IMAGENET1K_V1)` with a new `fc`.
- `class PatchDataset(Dataset)`: `__init__(self, patches: np.ndarray, labels: np.ndarray, train: bool)`; `__getitem__` → `(tensor (3, 224, 112) float32 ImageNet-normalised, int label)`. Train-only augmentation: colour jitter, small affine (±5°, ±5% shift, 0.9–1.1 scale), random horizontal flip, occasional Gaussian blur. Eval transform is deterministic.
- `train_model(model, train_ds, val_ds, *, epochs: int, lr: float, batch_size: int, class_weights: torch.Tensor | None, device: str, out_path: Path) -> dict` — AdamW + cosine schedule, mixed precision on CUDA; evaluates val macro-F1 each epoch and saves the best checkpoint to `out_path`; returns history (`train_loss`, `val_macro_f1`, `val_acc` per epoch, `best_epoch`).
- `class CnnClassifier`: `__init__(self, model, device: str)`; `predict_proba(patches: np.ndarray) -> np.ndarray` (N, 13, rows sum to 1, batched); `predict(patches) -> np.ndarray`; `save(path)` (state dict + `{"classes": CLASSES, "input_size": [224, 112]}`); `@classmethod load(path, device: str | None = None)` (CUDA if available, else CPU).

- [x] **Step 1: Write failing tests** (`pretrained=False` in tests to avoid downloads)
  - `test_model_output_shape`: input `(2, 3, 224, 112)` → `(2, 13)`.
  - `test_dataset_item`: 4 random patches → item tensor shape `(3, 224, 112)`, label int.
  - `test_eval_transform_deterministic`: same item twice with `train=False` → identical tensors.
  - `test_proba_rows_sum_to_one` and `test_save_load_roundtrip` (same probabilities after reload, CPU).
- [x] **Step 2:** FAIL → **Step 3:** implement → **Step 4:** PASS. **Step 5:** Commit `feat: ResNet-18 square classifier`.

### Task 4.2: Train on ChessReD2K

**Files:** Create `scripts/train_cnn.py`

CLI: `python scripts/train_cnn.py --patches data/patches/chessred2k_hf{hf} --epochs 10 --lr 3e-4 --batch-size 256 [--weighted-loss] [--num-workers 4] --out models/resnet18_chessred.pt --experiment p4_cnn_val`. Writes `results/<experiment>/metrics.json` (val square + board metrics, history, train time, GPU name, inference ms per board on GPU and CPU) and `curves.png`. On Windows keep the training entry point under `if __name__ == "__main__":` (DataLoader workers use spawn).

- [x] **Step 1:** Implement. Quick smoke run: `--epochs 1` with a 5% subset flag (`--subset 0.05`) → finishes and writes metrics.
- [ ] **Step 2:** Full training run(s). Compare weighted loss on/off and at most two learning rates **on val**. Keep the best as `models/resnet18_chessred.pt`.
- [ ] **Step 3:** Expected: val macro-F1 higher than the HOG+SVM val result from P3. If it isn't, stop and report to Ken with both numbers before going further.
- [ ] **Step 4:** Copy numbers into Results. Commit `exp: ResNet-18 on ChessReD2K val`; push.

### Task 4.3: Recognition pipeline in the app

**Files:** Create `src/chess_solver/recognize.py`, `tests/test_recognize.py`; Modify `app/streamlit_app.py`, `app/board_diagram.py`

**Interfaces — Produces:**
- `load_classifier(cfg: dict, name: str | None = None)` → `CnnClassifier` or `HogSvmClassifier` (`name` ∈ `{"cnn", "hog_svm"}`, default `cfg["classifier"]["default"]`).
- `@dataclass Recognition: corners_tlbr: np.ndarray; k: int; corners: np.ndarray; H: np.ndarray; labels: np.ndarray; proba: np.ndarray  # (64,13); timings: dict[str, float]  # detect, patches, classify, total (seconds); detection_confidence: float | None`
- `recognize(image: np.ndarray, classifier, cfg: dict, corners_tlbr: np.ndarray | None = None, k: int | None = None) -> Recognition | None` — in this phase `corners_tlbr` is required and `k` defaults to 0 (P5 adds detection and the orientation guess). Patches are extracted once at k = 0, classified once, then labels and probabilities are permuted with `rotate_labels` for the chosen k.

- [x] **Step 1: Write failing tests** (fake classifier that returns a known label per square based on patch content)
  - `test_recognize_k0_labels`: synthetic board image + fake classifier → labels equal the painted board.
  - `test_recognize_k2_rotated`: same image with k=2 → equals `rotate_labels(expected_k0, 2)`.
  - `test_recognition_fields`: `proba.shape == (64, 13)`, timings has `patches`, `classify`, `total`.
- [x] **Step 2:** FAIL → **Step 3:** implement → **Step 4:** PASS.
- [x] **Step 5:** App: after corners + orientation, run `recognize` (classifier cached with `st.cache_resource`; sidebar selector CNN / HOG+SVM) and pre-fill the review board; `board_diagram.render` gains `uncertain: set[int]` to highlight squares whose max probability < 0.6; show recognition time.
- [ ] **Step 6:** Manual check on the laptop: a ChessReD **val** image, tap its corners → most squares correct; fix one square and analyse. Commit `feat: classifier-driven review in app`; push.

## Results
- Smoke run (1 epoch, 5% of train images, lr 3e-4, unweighted): val acc 0.9221, macro-F1 0.5700 (`results/p4_smoke/`).
- GPU note (2026-12-13): the RTX 5050 was power-capped (state P4, 180 MHz, "SW Power Cap", ~0.6 TFLOPS fp32), so ~2 h per 10-epoch run; full runs stopped, Ken restarting the laptop.
- Runs tried (val): lr / weighted loss → macro-F1:
- Best val: per-square acc · macro-F1 · complete-board acc:
- Inference ms per board (GPU / CPU):
