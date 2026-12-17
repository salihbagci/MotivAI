# MotivAI — Turkish Motivational Text Generation

A local language-model adaptation experiment using Microsoft Phi-2, PEFT/LoRA and Streamlit. The training script uses FP16 on CUDA, LoRA rank 8, alpha 32, three epochs and gradient accumulation. The inference interface loads the adapter with an 8-bit base model and exposes sampling settings.

## Architecture
Training JSONL → tokenization → Phi-2 + LoRA → saved adapter → local generation → Streamlit.

## Setup
Use an isolated Python environment and compatible CUDA hardware. Install a CUDA-compatible PyTorch build as appropriate.

```bash
python -m pip install -r requirements.txt
python model_egit.py
python -m streamlit run app.py
```

The dataset is `cleaned_unique_responses.jsonl` in the repository root; the adapter is generated locally in `motivai-model/`. Model downloads require network access. Dependency versions are not pinned and GPU memory requirements must be checked. The updated training script masks padded tokens and inference decodes new tokens only.

## Limitations
No held-out generation evaluation, verified checkpoint or fresh training results are supplied. Review dataset provenance and usage rights before redistribution. Generated text is not mental-health advice. Training/inference prompt consistency still needs validation.

Author: Salih Bağcı.
