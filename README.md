<h1 align="center">👋 Sign Translate</h1>

<p align="center">
  <i>
    Revolutionizing Sign Language Communication with Cutting-Edge Real-Time Translation Models.
    <br>
    Enjoy seamless Sign Language Translation on desktop and mobile.
  </i>
</p>

<p align="center">
  <a href="https://rylo.com/sign/translate/"><strong>Rylo Translate</strong></a>
  <br>
</p>

<p align="center">
  <a href="https://github.com/sign/.github/blob/main/CONTRIBUTING.md">Contribution Guidelines</a>
  ·
  <a href="https://github.com/sign/translate/issues">Submit an Issue</a>
</p>

<p align="center">
  <a href="https://github.com/sign/translate/actions/workflows/client.yml">
    <img src="https://github.com/sign/translate/actions/workflows/client.yml/badge.svg" alt="Client Build Test Status Badge" />
  </a>
<a href="https://coveralls.io/github/sign/translate?branch=master">
    <img src="https://coveralls.io/repos/github/sign/translate/badge.svg?branch=master" alt="Coverage Status Badge" />
  </a>
  <a href="https://github.com/sign/translate/blob/master/LICENSE.md">
    <img src="https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg" alt="License: CC BY-NC-SA 4.0 Badge" />
  </a>
</p>

<p align="center">
  <a href="https://github.com/sign/translate/stargazers" target="_blank">
    <img src="https://img.shields.io/github/stars/sign/translate" alt="GitHub Stars for sign/translate" />
  </a>
  <a href="https://github.com/sign/translate/network/members" target="_blank">
    <img src="https://img.shields.io/github/forks/sign/translate" alt="GitHub Forks for sign/translate" />
  </a>
  <a href="https://github.com/sign/translate/stargazers" target="_blank">
    <img src="https://img.shields.io/github/contributors/sign/translate" alt="GitHub Contributors for sign/translate" />
  </a>
  <a href="https://github.com/sign/translate/issues" target="_blank">
    <img src="https://img.shields.io/github/issues/sign/translate" alt="GitHub Issues for sign/translate" />
  </a>
</p>

<p align="center">
  <a href="https://rylo.com/sign/translate" target="_blank">
    <img src="src/assets/promotional/about/hero.webp" alt="Sign Language Translation Demo Image" />
  </a>
</p>

<hr>

## ASL-to-English ML Backend (`ml_backend/`)

This repository extends **Sign Translate** with a local PyTorch + MediaPipe **Signed-to-Spoken ASL Recognition & Sentence Translation** engine (`ml_backend/`):

- **Phase 1 — Fingerspelling (`TemporalLetterNet`):** 28 classes (`A–Z` including dynamic `J` & `Z`, plus `SPACE` and `DELETE`). On the 24 static letters it scores **96.3% ± 2.3** on people it never saw in training (5 folds, 2 ASL-HG participants held out per fold); the shipped checkpoint scores **98.5%** on held-out participants P9–P10. Weakest letters: M, S, R (`ml_backend/checkpoints/letter_net_best.pt`).
- **Phase 2 — Word-Level ASL (`SignGCNTransformer`):** 67-node CTR-GCN + Pre-Norm Transformer on MediaPipe Holistic landmarks.
  - **WLASL-300** (`ml_backend/checkpoints/word_gcn_best.pt`): **57.4%** Top-1 / **83.0%** Top-5 on the official test split; **60.6% ± 4.1** Top-1 on signers never seen in training (5 folds).
  - **WLASL-100** (`ml_backend/checkpoints/word_gcn_wlasl100.pt`): **69.0%** Top-1 / **89.0%** Top-5 on the official test split; **63.5% ± 5.8** Top-1 on unseen signers.
  - WLASL's official split puts the same signers in train and test, so the unseen-signer numbers are the ones to expect for a new user. Full table and method: [`ml_backend/RESULTS.md`](ml_backend/RESULTS.md).
- **Gloss-to-English Translation:** Motion-hysteresis `SignSpotter` + `GlossBuffer` + local Ollama LLM (`qwen2.5:3b-instruct`) with anti-hallucination validation and deterministic fallback normalization.
- **Unknown signs:** when a sign is detected but the word model is unsure (top score below the threshold, or two words nearly tied), the app says "I don't know this sign. Try fingerspelling it." with its top guesses, and the sign is not sent to the LLM.
- **Bigger vocabularies:** `ml_backend/training/extract_aslcitizen.py` adds ASL Citizen words to the WLASL-300 vocabulary (research use only); see the script's header for the commands.
- **Attribution:** See [`ml_backend/ATTRIBUTION.md`](ml_backend/ATTRIBUTION.md) and [`LICENSE.md`](LICENSE.md).

### Quick Start (UI + ASL ML Engine)

```bash
# 1. Install frontend dependencies
GIT_CONFIG_COUNT=1 \
GIT_CONFIG_KEY_0="url.https://github.com/.insteadOf" \
GIT_CONFIG_VALUE_0="ssh://git@github.com/" \
npm install

# 2. Create Python 3.11 venv & install ML backend dependencies
python3.11 -m venv ml_backend/.venv
ml_backend/.venv/bin/pip install -r ml_backend/requirements.txt
#    Training picks Apple MPS, then CUDA/AMD ROCm, then DirectML, then CPU (ASL_DEVICE=cpu|mps|cuda|directml to force).
#    Windows + AMD GPU: also install ml_backend/requirements-amd-windows.txt

# 3. (Optional) Enable local LLM gloss-to-English sentence polishing
ollama pull qwen2.5:3b-instruct

# 4. Launch both the FastAPI/WebSocket ML server (:8910) and Angular UI (:4200)
./run-all.sh
```

<hr>

## Key Features

### [Sign Language Production](https://github.com/sign/translate/wiki/Spoken-to-Signed)

```
┌─────────────────────┐
│Spoken Language Audio│                                                              ┌─────────┐
└─────────┬───────────┘                                                  ┌──────────►│Human GAN│
          │                                                              │           └─────────┘
          ▼                                                              │
┌────────────────────┐     ┌───────────────┐     ┌───────────┐    ┌──────┴──────┐    ┌───────────────┐
│Spoken Language Text├────►│Normalized Text├────►│SignWriting├───►│Pose Sequence├───►│Skeleton Viewer│
└─────────┬──────────┘     └───────────────┘     └───────────┘    └──────┬──────┘    └───────────────┘
          │                        ▲                   ▲                 │
          ▼                        │                   │                 │           ┌─────────┐
┌───────────────────────┐          │                   │                 └──────────►│3D Avatar│
│Language Identification├──────────┘───────────────────┘                             └─────────┘
└───────────────────────┘
```

### [Sign Language Translation](https://github.com/sign/translate/wiki/Signed-to-Spoken)

```
┌──────────────────────────┐                                ┌────────────────────┐
│Upload Sign Language Video│                      ┌────────►│Spoken Language Text│
└──────────┬───────────────┘                      │         └──────────┬─────────┘
           │                                      │                    │
           │          ┌────────────┐       ┌──────┴────┐               │
           ├─────────►│Segmentation├──────►│SignWriting│               │
           │          └────────────┘       └───────────┘               │
           │                                                           ▼
┌──────────┴────────────────┐                               ┌─────────────────────┐
│Camera Sign Language Video │                               │Spoken Language Audio│
└───────────────────────────┘                               └─────────────────────┘
```

### Want to Help?

Join us on the journey to revolutionize sign language communication.
Follow our progress on the [Project Board][project-board],
shape the project's future,
and delve deeper into our vision and plans in the [Wiki][wiki].

Wish to report a bug, contribute some code, or enhance documentation? Fantastic!
Check our guidelines for [contributing][contributing] and then explore our issues marked as <kbd>[help wanted](https://github.com/sign/translate/labels/help%20wanted)</kbd> or <kbd>[good first issue](https://github.com/sign/translate/labels/good%20first%20issue)</kbd>.

**Find this useful? Give our repo a star :star: :arrow_up:.**

[![Stargazers repo roster for @sign/translate](https://reporoster.com/stars/sign/translate)](https://github.com/sign/translate/stargazers)

[wiki]: https://github.com/sign/translate/wiki/Spoken-to-Signed
[contributing]: https://github.com/sign/.github/blob/main/CONTRIBUTING.md
[project-board]: https://github.com/sign/translate/projects/1

## Development

### Prerequisites

- Install [Node.js] which includes [Node Package Manager][npm]

### Setting Up the Project

Install dependencies locally:

```bash
npm install
```

Run the application:

```bash
npm start
```

Test the application:

```bash
npm test
```

[node.js]: https://nodejs.org/
[npm]: https://www.npmjs.com/get-npm

### Cite

```bibtex
@misc{moryossef2023signmt,
    title={Rylo Translate: Effortless Real-Time Sign Language Translation},
    author={Moryossef, Amit},
    howpublished={\url{https://rylo.com/sign/translate/}},
    year={2023}
}
```
