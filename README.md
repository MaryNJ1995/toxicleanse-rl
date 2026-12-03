# ToxiCleanse RL: meaning-preserving text detoxification with PPO

[![Paper](https://img.shields.io/badge/CEUR--WS-Vol--3740%20paper%20269-176B70?style=flat-square)](https://ceur-ws.org/Vol-3740/paper-269.pdf)
[![PAN @ CLEF 2024](https://img.shields.io/badge/PAN%20%40%20CLEF%202024-TextDetox-555?style=flat-square)](https://pan.webis.de/clef24/pan24-web/text-detoxification.html)
[![License: MIT](https://img.shields.io/badge/license-MIT-555?style=flat-square)](LICENSE)

Code for **ToxiCleanse RL**, our system for the PAN 2024 Multilingual Text Detoxification (TextDetox)
shared task: rewrite a toxic message so that it is no longer toxic but still says the same thing,
fluently. Rather than deleting or masking offensive words, a large language model learns to rewrite
the whole message, first by imitation and then by reinforcement learning against a toxicity reward.

## Method

```mermaid
flowchart LR
    T([Toxic text]) --> S[Stage 1: SFT<br/>Mistral-7B + QLoRA<br/>on toxic → neutral pairs]
    S --> P[Stage 2: PPO<br/>policy initialised from SFT]
    P --> D([Detoxified text])
    D --> R[Reward<br/>non-toxic score of a<br/>toxicity classifier]
    R --> P
    S -. KL penalty keeps the policy<br/>close to the SFT model .-> P
```

1. **Supervised fine-tuning.** `Mistral-7B-v0.1` is adapted with QLoRA on parallel pairs of toxic
   messages and their neutral rewrites, so it learns the task format and the basic rewrite.
2. **Reinforcement learning with PPO** (TRL). The fine-tuned model is the starting policy. Each
   generated rewrite is scored by a multilingual toxicity classifier, and the probability of the
   non-toxic class is the reward. A KL penalty to the fine-tuned model keeps rewrites close to what it
   learned, which protects fluency and meaning.
3. **Semantic similarity.** The paper's reward also scores similarity to the input with LaBSE. In this
   code that term is present in `detox/scripts/runnerPPO.py` but switched off.

A back-translation baseline (`detox/models/backtranslation_baseline.py`) is included for comparison.
The paper reports results for English and Russian.

<p align="center"><img src="https://github.com/MaryNJ1995/Detoxification_PAN/assets/86873813/80c1fc1d-73b2-4545-a1a1-3610f15f8999" alt="ToxiCleanse RL overview" width="80%"></p>

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # PyTorch 2.1, Transformers 4.35, PEFT, TRL 0.7, bitsandbytes
```

Training needs a CUDA GPU. Model, data and output
paths are set in [`detox/config/config.py`](detox/config/config.py); the defaults point to the
original training server, so set them to your own locations first.

## Usage

Run from the repository root:

```bash
python -m detox.scripts.runner        # stage 1: supervised fine-tuning (QLoRA)
python -m detox.scripts.runnerPPO     # stage 2: PPO against the toxicity reward
python -m detox.scripts.inferencer    # rewrite the test set with the trained model
python -m detox.scripts.evaluater     # score the rewrites
```

## Repository layout

| Path | Contents |
|---|---|
| `detox/config/` | Arguments and constants: model paths, sequence length, training and PPO settings |
| `detox/data_loader/`, `detox/data_preparation/` | Reading the shared-task data and building SFT and PPO datasets |
| `detox/models/` | QLoRA fine-tuning, the toxicity reward, the back-translation baseline |
| `detox/inference/`, `detox/Evaluation/` | Generation and evaluation |
| `detox/scripts/` | Entry points for training, PPO, inference and evaluation |

The shared-task data is not included; it is available from the PAN 2024 TextDetox task page.

## Citation

```bibtex
@inproceedings{najafi2024toxicleanse,
  title     = {Marsan at {PAN} 2024 {TextDetox}: {ToxiCleanse RL}, Paving the Way for Toxicity-Free Online Discourse},
  author    = {Najafi, Maryam and Tavan, Ehsan and Colreavy, Simon},
  booktitle = {Working Notes of the Conference and Labs of the Evaluation Forum (CLEF 2024)},
  series    = {CEUR Workshop Proceedings},
  volume    = {3740},
  year      = {2024},
  url       = {https://ceur-ws.org/Vol-3740/paper-269.pdf}
}
```

## License

MIT. Team MarSan: [Maryam Najafi](https://marynj1995.github.io), [Ehsan Tavan](https://github.com/Ehsan-Tavan) and Simon Colreavy.
