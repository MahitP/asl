# Third-Party Attribution (`ml_backend`)

## Code

1. **`kokoc30/Sign2Text-ASL-English`** (https://github.com/kokoc30/Sign2Text-ASL-English, source-available, not open source)
   - **Ideas used, code not copied** (rewritten for SignASL in December 2026 so this repo complies with Sign2Text's `COPYRIGHT.md`, which forbids redistributing its code outside a GitHub fork):
     - the overall live design: motion-based sign spotter → gloss buffer → pause-based sentence boundary → local LLM rewrite with a validator and a rule-based fallback;
     - a whole-body keypoint graph with position/velocity/acceleration per node, classified by a graph network plus a transformer;
     - the training augmentation recipe (speed jitter, rotation, frame drop, mixup, label smoothing, EMA) from its published `config.json`.
   - `pipeline/letter_engine.py` was rewritten from a new written spec in Phase 1 (December 2026); it keeps only the message format the app already used. No Sign2Text-derived code remains in `ml_backend`.
   - Temperature scaling for calibrated letter probabilities: Guo et al., "On Calibration of Modern Neural Networks", ICML 2017 (arXiv:1706.04599).
   - Papers the rewritten models are implemented from: CTR-GCN (Chen et al., ICCV 2021, arXiv:2107.12213); ST-GCN graph partitions (Yan et al., AAAI 2018, arXiv:1801.07455); pre-norm Transformer encoder (Vaswani et al. 2017; Xiong et al. 2020).

2. **`sign/translate`** (https://github.com/sign/translate, CC BY-NC-SA 4.0): the frontend host application and browser MediaPipe Holistic integration.

## Datasets

| Dataset | Used for | License | Notes |
|---|---|---|---|
| ASL-HG, `juanjodurillo/asl-hg` (Hugging Face) | static letters; digits 3/4/5/7/8 as NOTHING; participant-held-out test | CC BY 4.0 | 10 participants (P1–P10) |
| ASL Alphabet Test, `danrasband/asl-alphabet-test` (Kaggle) | test only, never training | CC0 1.0 | 30 photos per letter |
| ASL Alphabet, `grassknoted/asl-alphabet` (Kaggle) | not used since Phase 1 (was static letters, SPACE, DELETE in the v1 letter model) | GPL-2.0 (as listed on Kaggle) | removed so shipped letter weights carry no GPL data |
| SignAlphaSet, Mendeley `10.17632/8fmvr9m98w.3` | dynamic J, Z and other letter clips | CC BY 4.0 | 3 signers, no signer labels |
| WLASL via `risangbaskoro/wlasl-processed` (Kaggle) | word signs | C-UDA (academic/computational use only) | `signer_id` from `WLASL_v0.3.json` is used for signer-held-out folds |
| ASL Citizen (Microsoft Research, `extract_aslcitizen.py`) | extra word signs (1,000-word experiment) | research use; commercial use needs Microsoft's permission | not in any shipped checkpoint yet; official splits are signer-disjoint |

Checkpoints trained on WLASL or ASL Citizen inherit their research-only terms: do not use them commercially.
