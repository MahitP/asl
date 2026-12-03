# Third-Party Attribution (`ml_backend`)

This `ml_backend` module integrates and adapts machine-learning and post-processing components from:

1. **`kokoc30/Sign2Text-ASL-English`** (https://github.com/kokoc30/Sign2Text-ASL-English)
   - Ported and adapted for local non-commercial educational/research integration per `COPYRIGHT.md` and `THIRD_PARTY_ATTRIBUTION.md`:
     - `SignGCNTransformer`, `CTRGC`, `CTRSpatialGCN` (ICCV 2021 Channel-wise Topology Refinement GCN + Pre-Norm Transformer, adapted from 133 COCO-WholeBody nodes to 67 MediaPipe Holistic nodes)
     - `SignSpotter` (wrist-velocity hysteresis + posture gating + phantom-hand spatial spread rejection)
     - `LetterPipeline` state machine (stability gate, fast-accept, noise-tolerant candidate switching, duplicate-letter lock, and idle word completion; extended with a temporal sequence head for dynamic `J`/`Z` and `SPACE`/`DELETE` commands)
     - `GlossBuffer`, `SentenceBoundaryDetector`, `OllamaTranslator`, `AslOutputValidator`, and `AslFallbackNormalizer`

2. **`sign/translate`** (https://github.com/sign/translate — CC BY-NC-SA 4.0)
   - Frontend host application and MediaPipe Holistic browser integration.

3. **Datasets (Non-commercial / Academic / CC-BY Research Use)**
   - `juanjodurillo/asl-hg` (Hugging Face — participant-separated ASL-HG alphabet dataset)
   - `SignAlphaSet` (`10.17632/8fmvr9m98w.3`, Mendeley Data — CC BY 4.0)
   - `grassknoted/asl-alphabet` (Kaggle ASL Alphabet dataset)
   - `risangbaskoro/wlasl-processed` (WLASL Word-Level American Sign Language dataset — C-UDA research use)
