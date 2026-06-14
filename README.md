# LLM Inference Toolkit

A comprehensive toolkit for working with causal language models — from raw token-level probabilities to MMLU evaluation.

## Features

| Function | Description |
|---|---|
| `predict_next_token` | Greedy next-token prediction |
| `generate` | Sampled generation with temperature / top-k / repetition penalty |
| `batch_generate` | Left-padded batched greedy generation |
| `compute_text_probability` | Joint probability P(text) and perplexity |
| `apply_chat_template` | Format messages via model's Jinja2 chat template |
| `chat_generate` | End-to-end chat with template formatting |
| `evaluate_mmlu` | 0-shot MMLU evaluation via log-likelihood scoring |

## Quick start

```bash
pip install transformers datasets torch tqdm
```

### Text generation
```bash
python llm_inference_toolkit.py --demo generation
```

### Perplexity
```bash
python llm_inference_toolkit.py --demo perplexity
```

### Chat (SmolLM2-360M-Instruct)
```bash
python llm_inference_toolkit.py --demo chat
```

### MMLU evaluation (Gemma-2B)
```bash
python llm_inference_toolkit.py --demo mmlu
```

## MMLU approach

Each answer choice is scored as a complete sequence continuation. The choice with the highest sum of log-probabilities is selected — this avoids the vocabulary mismatch problem of token-level generation.

```
P(answer | question) ∝ Σ log P(t_i | t_<i, question)
```

## Key design decisions

- **Left padding** for batched generation ensures attention mask correctness  
- **Right padding** for log-likelihood scoring (all tokens after the prompt matter)  
- Perplexity computed as `exp(-mean(log P(t_i)))` over non-special tokens  
- Chat template applied via `tokenizer.apply_chat_template` — portable across model families
