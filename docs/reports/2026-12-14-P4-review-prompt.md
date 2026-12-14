# Prompt for Claude chat — review the P4 report

Paste the text below into Claude chat and attach `docs/reports/2026-12-14-P4-report.md` (or give the GitHub link to it).

---

You are reviewing a progress report for my Computer Vision final project (BINUS COMP7116001, AOL): the "AR Chess Assistant". A phone photo of a physical chessboard → 64 square patches → a 13-class square classifier → user correction → Stockfish best move → arrow drawn on the photo. The main model is an ImageNet-pretrained ResNet-18; the baseline is HOG + linear SVM; both use identical patches and the official ChessReD2K split (train 1,442 / val 330 / test 306 images, split by game). Repo: https://github.com/KenRay1278/chess-helper (`main`).

The attached report covers Phase 4: training the ResNet-18, a small val sweep (2 learning rates × weighted loss on/off), the comparison with the HOG+SVM baseline (val macro-F1 0.7706), and plugging the classifier into the Streamlit app. Rules I follow: all choices are made on val only, the test splits are used only in the final evaluation phase (P7), and recognition metrics are measured before manual correction.

Please read the whole report, then review it as a strict but fair examiner and as a second ML engineer. Answer in this order:

1. **Verdict (2–3 sentences):** is P4 done and sound enough to move on to P5 (classical board detection)? Anything that must be fixed first?
2. **Methodology check:**
   - Is the val sweep and model selection sound, given that all three runs differ by only 5–11 wrong squares out of 21,120? Would you change the selection rule, add seeds, or stop tuning?
   - Is the HOG+SVM vs ResNet-18 comparison fair (same patches, same split, both tuned on val)? Anything an examiner could attack?
   - Any sign of leakage or test-split misuse in what is described?
   - Is 0.998 val macro-F1 believable for ChessReD2K, and what does it say (and not say) about performance on my own chess set?
3. **Numbers consistency:** check the tables against each other (macro-F1, per-square accuracy, complete-board accuracy, wrong-square counts, per-class F1, error lists, timings). Point out anything that does not add up.
4. **Caveats in Section 8:** for each, say whether it matters for the final report/grade, and what (if anything) I should do about it, and in which phase (P5, P6 fine-tuning on my own set, P7 final evaluation, P8 polish). In particular: should I measure the calibration of the 0.6 uncertainty threshold on val, and is the horizontal-flip augmentation a problem for knights?
5. **What to add for P6/P7:** given these results, what experiments or figures would make the final evaluation most convincing (e.g. own-set results before/after fine-tuning, HOG vs CNN on the own set, error analysis, per-class confusion, robustness to lighting/angle)? Keep it to what fits a student project with one laptop GPU (RTX 5050, ~19 min per 10-epoch ResNet-18 run).
6. **Report quality:** anything unclear, missing or overstated in how the report is written, if I reuse it in the final write-up or slides.

Be concrete: quote the line or number you are commenting on. Do not suggest using the test splits for any choice. If you would need information the report does not contain, list the questions instead of guessing.
