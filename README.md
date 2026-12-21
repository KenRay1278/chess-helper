# AR Chess Assistant

Take a phone photo of a real chessboard, and the app finds the board, recognises every piece, lets you fix any
mistakes, asks a chess engine for the best move and draws that move as an arrow on the board in your photo.

Computer Vision final project (BINUS COMP7116001, AOL). Team: Jericho Gleneus Teneddy, Kenneth Raymond,
Muhammad Sulthan Affan, Raffel Aditya Ramadhan.

```mermaid
flowchart LR
    A[Phone photo] --> B[Board detection<br/>Canny + Hough lattice<br/>or 4 corner taps]
    B --> C[Homography<br/>64 square patches]
    C --> D[Piece classifier<br/>ResNet-18 / HOG+SVM<br/>13 classes]
    D --> E[Orientation guess<br/>+ user review]
    E --> F[FEN] --> G[Stockfish<br/>best move]
    G --> H[Arrow drawn on the photo<br/>via the homography]
```

## Results

Final test results (P7), measured once on the held-out test splits, before any manual correction.
"Complete boards" = photos with all 64 squares right.

| | ChessReD2K test (306 photos)<br>macro-F1 · complete boards | Own board test (93 photos, 3 new games)<br>per-square acc · macro-F1 · complete boards |
|---|---|---|
| HOG + SVM (ChessReD only) | 0.802 · 8.8% | 0.534 · 0.130 · 0% |
| ResNet-18 CNN (ChessReD only) | **0.999 · 98.0%** | 0.613 · 0.250 · 0% |
| HOG + SVM fine-tuned on own photos | 0.756 · 4.9% | 0.620 · 0.218 · 0% |
| **ResNet-18 CNN fine-tuned (used by the app)** | 0.998 · 96.7% | **0.932 · 0.802 · 2.2%** (≈ 4 wrong squares per photo) |

- Board detection (all 4 corners within 2% of the diagonal): **92.5%** of ChessReD2K test photos, **52.7%** of
  own-board test photos; otherwise the app asks for 4 corner taps.
- Fully automatic (detection + orientation guess + CNN): 88.6% complete boards on ChessReD2K test.
- Arrow on the right squares: 96.1% of own-test photos with a detected board. Median scan time 2.0 s (laptop,
  GPU or CPU) + 1 s engine.

Full tables, success criteria, error analysis and figures: [`results/summary.md`](results/summary.md) and
`results/final/figures/`. How every number came about, in order: [`docs/experiment_story.md`](docs/experiment_story.md).

## Setup (Windows, NVIDIA GPU optional)

```powershell
conda create -n chess-solver python=3.11 -y
conda activate chess-solver
# PyTorch first. RTX 50-series (Blackwell) needs a CUDA 12.8+ build:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
python -m pytest -q
```

Without an NVIDIA GPU, install the CPU build of PyTorch instead (`pip install torch torchvision`); the app runs on
the CPU (a scan then takes a few seconds longer). The error *"no kernel image is available for execution on the
device"* means a PyTorch build without RTX 50-series support: reinstall from the cu128 index above.

### Model weights (not in git)

`models/` is not in the repository. The app needs the two fine-tuned models at the paths in `config.yaml`:

```
models/resnet18_finetuned.pt       # main model (CNN)
models/hog_svm_finetuned.joblib    # baseline (HOG + SVM)
```

Download both from the GitHub Release
[v1.0](https://github.com/KenRay1278/chess-helper/releases/tag/v1.0) and put them in `models/`:

```powershell
New-Item -ItemType Directory -Force models
gh release download v1.0 -R KenRay1278/chess-helper -D models
```

To rebuild them yourself instead, see [Reproduce](#reproduce). The evaluation script also uses the ChessReD-only
models `models/resnet18_chessred.pt` and `models/hog_svm.joblib`.

The weights were trained on ChessReD and are therefore licensed **CC BY-NC-SA 4.0** (non-commercial,
attribution, share-alike), like the dataset.

### Chess engine (Stockfish, not in git)

The app asks a **local Stockfish** first and falls back to the free **StockfishOnline** web API
(`stockfish.online`, rate-limited) if no local engine works.

1. Download Stockfish for Windows from <https://stockfishchess.org/download/> (the x86-64 build).
2. Unzip it so the executable is at
   `tools/stockfish/stockfish/stockfish-windows-x86-64-universal.exe`, or point `engine.local_path` in
   `config.yaml` to wherever you put it (absolute, or relative to the repo root).

Engine settings live in `config.yaml` → `engine` (search time `local_time_s`, API depth and timeout).

## Run the app

```powershell
conda activate chess-solver
streamlit run app/streamlit_app.py --server.address 0.0.0.0
```

- **Laptop:** open <http://localhost:8501>.
- **Phone:** connect to the same Wi-Fi and open `http://<laptop-IP>:8501` (find the IP with `ipconfig`,
  "IPv4 Address"). The upload button offers the phone camera. If the page does not load, allow the port once
  in an administrator PowerShell:

  ```powershell
  New-NetFirewallRule -DisplayName "Streamlit 8501" -Direction Inbound -Protocol TCP -LocalPort 8501 -Action Allow
  ```

Flow: **Upload** a photo → **Board** (check the detected outline, or tap the 4 corners; confirm White's side)
→ **Review** (tap squares to fix pieces, set side to move and castling) → **Best move** (arrow on the photo).
Tips: whole board in frame, phone held still, no hands over the board.

## Data

- **ChessReD2K** (public): download `annotations.json` and `chessred2k.zip` from 4TU.ResearchData
  (<https://doi.org/10.4121/99b5c721-280b-450b-b058-b2900b69a90f.v2>) and unzip into `data/chessred/`. Official
  split by game: 1,442 train / 330 val / 306 test photos. Details: [`docs/data.md`](docs/data.md).
- **Own set** (not public): 8 recorded games on our own board, one photo after every move, 245 photos,
  `data/own_set/`. Protocol: [`docs/own_set_protocol.md`](docs/own_set_protocol.md). Split by game:
  g01-g04 fine-tune, g05 val, g06-g08 test (frozen before fine-tuning).

`data/`, `models/` and photos are never committed.

## Reproduce

All choices were made on validation splits; the test splits are used only by `scripts/evaluate.py`.

```powershell
python scripts/build_patches.py --dataset chessred2k --height-factor 0.5          # 64 patches per photo
python scripts/train_hog_svm.py --patches data/patches/chessred2k_hf0.5 --alpha 1e-5 --empty-keep 0.3 --out models/hog_svm.joblib --experiment p3_hog_svm_val
python scripts/train_cnn.py --patches data/patches/chessred2k_hf0.5 --epochs 10 --lr 3e-4 --batch-size 256 --out models/resnet18_chessred.pt --experiment p4_cnn_lr3e-4
python scripts/eval_detection.py --split val --experiment p5_detection_val      # board detector on val
python scripts/build_patches.py --dataset own --height-factor 0.5 --splits finetune val
python scripts/finetune.py --model cnn --own-fraction 0.25 0.5 --experiment p6_finetune_cnn_val
python scripts/finetune.py --model hog_svm --own-fraction 0.25 0.5 --experiment p6_finetune_hog_val
python scripts/evaluate.py --out results/final                                    # test splits, once
python scripts/make_figures.py                                                    # figures + results/summary.md
```

Each script prints its options with `--help` and writes `results/<experiment>/metrics.json` (with the config,
git commit and date). Own-set tools: `scripts/own_set_prepare.py` (move sheets, labels from the PGN) and
`scripts/label_own_set.py` (corner labelling).

## Project structure

```
app/                 Streamlit app (streamlit_app.py) and the board diagram
src/chess_solver/    library: geometry, patches, detect_board, orientation, hog_svm, cnn, recognize,
                     position, engine, overlay, metrics, datasets, own_set
scripts/             data preparation, training, evaluation, figures
tests/               pytest (synthetic data; tests marked `data` need data/chessred)
results/             metrics.json per experiment, final figures, summary.md
docs/                design spec, decisions log, phase plans, experiment story
config.yaml          paths, patch size, detection threshold, engine, model paths
```

## Limitations

- **New chess sets need fine-tuning, and our own set still needs more of it.** Trained on ChessReD only, the CNN
  recognises 0% of boards on our set (piece shapes differ). Fine-tuning on 4 games raises per-square accuracy to
  93%, but whole boards stay rare (2.2%); kings, queens and bishops get mixed up, and pieces on dark squares are
  about twice as error-prone. Expect to correct a few squares per photo in the Review step.
- **Board detection fails on about half of our own test photos** (steep or low angles); the manual 4-tap fallback
  covers it.
- Our own photos were all taken on one day in one lighting setup, with one board and one set; other rooms,
  lighting or sets are untested.
- The HOG + SVM baseline is far behind on every test set and is kept only for comparison.

## Credits and licences

- **ChessReD dataset:** Masouris, A. (2023). *Chess Recognition Dataset (ChessReD)* (Version 2) [Data set].
  4TU.ResearchData. <https://doi.org/10.4121/99b5c721-280b-450b-b058-b2900b69a90f.v2>.
  Licence **CC BY-NC-SA 4.0**. Used for coursework only; its images are not redistributed in this repository.
- Masouris, A., & van Gemert, J. (2024). End-to-end chess recognition. *VISAPP 2024*, 393–403.
  <https://doi.org/10.5220/0012370200003660>
- Wölflein, G., & Arandjelović, O. (2021). Determining chess game state from an image. *Journal of Imaging*,
  7(6), 94. (Square crops extended upward for tall pieces.)
- Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. *CVPR 2005*.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR 2016*.
- **Stockfish** (GPL-3.0, <https://stockfishchess.org>), run locally or through the StockfishOnline API
  (<https://stockfish.online>). The engine is not bundled with this repository.
- Libraries: OpenCV, NumPy, scikit-image, scikit-learn, PyTorch / torchvision, python-chess, Streamlit,
  streamlit-image-coordinates, matplotlib.
