# English-to-Arabic Neural Machine Translation with Transformer  
_A compact Transformer encoder-decoder for high-quality English -> Arabic translation._

![Framework](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=flat-square)
![Hugging%20Face](https://img.shields.io/badge/Hugging%20Face-Placeholder-yellow?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)
![Model%20Size](https://img.shields.io/badge/Model%20Size-TBD-lightgrey?style=flat-square)

## 1. Project Overview
This project delivers an end-to-end **Neural Machine Translation (NMT)** system that translates **English -> Arabic** using a Transformer-based architecture. The task is sequence-to-sequence language modeling, where the model learns to map source sentences to fluent target translations. Transformers are chosen for their strong long-range dependency modeling, parallelizable training, and state-of-the-art performance in machine translation.

## 2. Model Architecture
The model is a **Transformer encoder-decoder** optimized for compact, efficient translation:
- **4 encoder layers + 4 decoder layers**
- **6 attention heads** per layer
- **384-dimensional embeddings** with **sinusoidal positional encoding**
- **Causal masking** in the decoder for autoregressive generation
- **Padding masks** for efficient batching
- Final linear projection to target vocabulary logits

## 3. Key Features
- **English -> Arabic translation** with beam-search decoding
- **SentencePiece BPE** tokenization (12k vocab) for robust subword handling
- **Compact architecture** tuned for ~6GB GPU training
- **Beam size = 4** with **repetition penalty = 1.2** for fluent outputs
- **Max sequence length = 30 tokens** (target-side during decoding)
- **Label smoothing (0.1)** and **warmup LR schedule (3k steps)** for stable training

## 4. Tech Stack & Libraries

| Category | Stack | Notes |
| --- | --- | --- |
| Framework | PyTorch | Core training/inference |
| Tokenization | SentencePiece (BPE) | 12k subword vocabulary |
| Data | Pandas, KaggleHub | Tatoeba English-Arabic pairs |
| Training | AMP, GradScaler | Mixed precision, stability |
| Visualization | Matplotlib, Seaborn | Training curves & analysis |
| Optional | Hugging Face Transformers / Tokenizers / Accelerate | Placeholder for future integration |
| Hardware | CUDA (optional) | CPU supported |

## 5. Getting Started

### Prerequisites
- **Python 3.9+**
- **CUDA 11+** (optional, for GPU training/inference)
- **ROCm** (optional, if using AMD GPUs)

### Installation
```bash
git clone https://github.com/Ashraf8amir/Transformer-EN2AR-Translation.git
cd Task_NLP
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## 6. How to Use (Inference)
```python
import torch
import sentencepiece as spm

# Load tokenizer
sp = spm.SentencePieceProcessor(model_file="models/tokenizer/bpe_model.model")

# Rebuild the model architecture exactly as in the training notebook
model = TransformerModel(
    src_vocab_size=12000,
    tgt_vocab_size=12000,
    d_model=384,
    n_heads=6,
    n_layers=4,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
state = torch.load("models/best_model.pt", map_location=device)
model.load_state_dict(state)
model.to(device).eval()

text = "I love learning new languages."
translation = translate_bpe(
    text,
    model=model,
    sp=sp,
    device=device,
    max_len=30,
    beam_size=4,
    rep_penalty=1.2,
)

print(translation)
```

## 7. Training & Dataset (Optional)
The model is trained on **36,704+ English-Arabic sentence pairs** from the **Tatoeba dataset (Kaggle)** with a 90/10 train-validation split.  
Dataset source: https://www.kaggle.com/datasets/alvations/tatoeba
Training configuration highlights:
- **Batch size:** 16 (with gradient accumulation, effective 64)
- **Epochs:** up to 60 with early stopping (patience = 6)
- **Optimizer:** Adam with warmup scheduler (3,000 steps)
- **Label smoothing:** 0.1
- **Validation:** best checkpoint selected by lowest validation loss

![Training Summary](reports/figures/training_summary.png)

## 8. License
**License:** MIT
