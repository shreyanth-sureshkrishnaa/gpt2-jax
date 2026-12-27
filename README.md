# GPT-2 in Pure JAX

A from-scratch GPT-2 implementation in pure JAX (`GPT2-JAX.ipynb`) with no Flax or Optax. LayerNorm, GELU, causal self-attention, MLP, transformer blocks (`jax.lax.scan`), AdamW, and sampling are all written directly with `jax` and `jax.numpy`.

## Model

Default configuration (`GPT2Config`, ~30.0M parameters with tied token embeddings and LM head):

| Hyperparameter | Value |
| --- | --- |
| `vocab_size` | 50257 |
| `block_size` | 256 |
| `n_layer` | 6 |
| `n_head` | 6 |
| `n_embd` | 384 |
| `dropout_rate` | 0.1 |

## Training

- **Dataset:** `Salesforce/wikitext` (`wikitext-103-raw-v1`, train split — 115,716,078 tokens)
- **Tokenizer:** `tiktoken` (`gpt2` encoding)
- **Precision:** FP16 forward pass with FP32 loss/softmax, static loss scaling (`1024.0`), and gradient overflow skipping
- **Optimizer:** Manual AdamW (`lr=3e-4`, `beta1=0.9`, `beta2=0.95`, `eps=1e-8`, `weight_decay=0.1` on 2D+ tensors)
- **Schedule:** Batch size 16, context length 256, 20,000 steps on a Colab T4 GPU
- **Loss:** `7.0827` at step 100 down to `4.5389` at step 20,000 (~`4.4`–`4.7` near the end)
- **Checkpointing:** Saved to Google Drive every 500 steps with automatic resume

## Usage

Open `GPT2-JAX.ipynb` in Google Colab (T4 GPU) and install the dependencies:

```bash
pip install -q datasets tiktoken huggingface_hub
```

Note that checkpointing and export cells mount Google Drive and use `google.colab.files` and `huggingface_hub`.

The notebook includes text generation (`generate_text`) using temperature and top-k sampling.

## Weights

Exported weights (`params.pkl` and `config.json`) from step 20,000 are hosted on Hugging Face Hub:
https://huggingface.co/shreyanth/gpt2-jax-wikitext103
