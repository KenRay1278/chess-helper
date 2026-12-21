# P8 — Polish for the demo video and for graders

> **Merged into P7 (Ken, 2026-12-22, amended):** README and a small desktop UI polish were done in P7 (see its Results); the rest of this file was not done.
>
> **Cut (Ken, 2026-12-22, earlier):** P8 is reduced to the README, which moved to P7 as Task 7.3. Task 8.1 (phone UX polish) is dropped. Task 8.3 (clean-clone check) is open: not done unless Ken asks. Kept below for the record.

**Goal:** the app feels smooth on a phone for the demo video, and a grader can set up and run the project from the README.

---

### Task 8.1: Phone UX and robustness

**Files:** Modify `app/streamlit_app.py`, `app/board_diagram.py`; Create `tests/test_app_helpers.py` (for any helper logic you extract)

- [ ] **Step 1:** Speed: load the classifier once at startup (`st.cache_resource`), warm it up with a dummy batch; send downscaled JPEG previews to the browser (full-res kept server-side); median scan time shown. Target: ≤ 5 s median per scan on the laptop GPU (from P7); if slower, profile and report.
- [ ] **Step 2:** Phone layout: single column, large buttons, piece picker usable with a thumb, board diagram fits a 390 px wide screen, step indicator (Scan → Corners → Review → Result).
- [ ] **Step 3:** Error states, each with a clear message and a way forward (no tracebacks shown): unsupported/corrupt file, board not found (→ manual corners), invalid position (→ list reasons, highlight offending squares where possible), engine unavailable (→ retry button), game already over (→ show result instead of an arrow).
- [ ] **Step 4:** Result screen: arrow image full-width, SAN move, evaluation in plain words (e.g. "+0.8 White better" / "Mate in 3"), recognition and engine time, low-confidence squares count.
- [ ] **Step 5:** Ken tests the full flow on the phone with the real board in at least 3 positions; fix reported issues. Commit `feat: phone UX polish`; push.

### Task 8.2: README and model weights

**Files:** Create `README.md`, `.streamlit/config.toml` (theme, `maxUploadSize` large enough for phone photos)

- [ ] **Step 1:** README sections: what it does (one screenshot of the result screen + pipeline diagram as an image or Mermaid); results highlights (link `results/summary.md`); setup (conda env, PyTorch cu128 command, `pip install -e .`); data (ChessReD download + licence, own-set note); engine (local Stockfish is the primary engine and is not in the repo: where to download it and how to set `engine.local_path`; StockfishOnline API is the fallback); reproduce (commands per phase: build patches, train HOG+SVM, train CNN, fine-tune, evaluate, make figures); run the app (command, phone access, firewall rule); project structure; credits and citations (ChessReD dataset and paper, Wölflein & Arandjelović, Dalal & Triggs, He et al., Stockfish, local and via StockfishOnline API — engine not bundled); team members.
  - **ChessReD licence (Ken, 2026-12-12):** ChessReD is **CC BY-NC-SA 4.0** and is used for coursework only. The README and the presentation slides credit it (dataset + paper, licence named). ChessReD images are never redistributed (not in the repo, `samples/` or a release). Any released model weights trained on it carry the same CC BY-NC-SA 4.0 licence, stated in the README and in the release notes.
- [ ] **Step 2:** Model weights: `models/` is gitignored. Ask Ken whether to attach `resnet18_finetuned.pt` and `hog_svm_finetuned.joblib` to a GitHub Release (recommended); document the download step in the README. If released, the weights are licensed CC BY-NC-SA 4.0 (trained on ChessReD); say so in the release notes and the README.
- [ ] **Step 3:** Commit `docs: README`; push.

### Task 8.3: Clean-clone check

- [ ] **Step 1:** Clone the repo into a temporary folder, create a fresh env following only the README, download the weights as documented.
- [ ] **Step 2:** `python -m pytest -q` → all non-`data` tests pass; app starts and completes one scan on a sample image (add `samples/` with 2 small own-set photos, < 1 MB each, for this purpose).
- [ ] **Step 3:** Fix anything the README missed. Commit, push, tag `v1.0`. Tick P8 in `ROADMAP.md`.

## Results
- Median scan time after polish:
- Clean-clone check: pass / issues fixed:
