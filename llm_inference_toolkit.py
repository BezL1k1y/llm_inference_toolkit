"""
llm_inference_toolkit.py — LLM Inference Swiss-Army Knife
==========================================================
Utilities for working with causal language models:

  • Greedy / sampled text generation
  • Batched generation with left-padding
  • Probability & perplexity calculation
  • Chat-template formatting
  • MMLU evaluation via log-likelihood scoring
  • Instruction-following with SmolLM2 / Gemma-2B

Usage
-----
    python llm_inference_toolkit.py --demo generation
    python llm_inference_toolkit.py --demo perplexity
    python llm_inference_toolkit.py --demo chat
    python llm_inference_toolkit.py --demo mmlu
"""

from __future__ import annotations

import argparse
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def to_device(inputs: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in inputs.items()}


def load_model(model_name: str, dtype=torch.float32, device: Optional[torch.device] = None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {model_name} …")
    model     = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer, device


# ---------------------------------------------------------------------------
# 1. Next-token prediction
# ---------------------------------------------------------------------------

def predict_next_token(model, tokenizer, text: str, device: torch.device) -> str:
    """Return the single most-likely next token for *text*."""
    inputs  = tokenizer(text, return_tensors="pt")
    inputs  = to_device(inputs, device)
    with torch.no_grad():
        logits = model(**inputs).logits
    idx = logits[0, -1, :].argmax().item()
    return tokenizer.decode([idx])


# ---------------------------------------------------------------------------
# 2. Sampled generation
# ---------------------------------------------------------------------------

def generate(
    model,
    tokenizer,
    text: str,
    device: torch.device,
    max_new_tokens: int = 50,
    temperature: float = 0.9,
    top_k: int = 50,
    repetition_penalty: float = 1.2,
    do_sample: bool = True,
) -> str:
    inputs = tokenizer(text, return_tensors="pt")
    inputs = to_device(inputs, device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            do_sample=do_sample,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0], skip_special_tokens=True)


# ---------------------------------------------------------------------------
# 3. Batched generation (left-padded)
# ---------------------------------------------------------------------------

def batch_generate(
    model,
    tokenizer,
    texts: List[str],
    device: torch.device,
    max_new_tokens: int = 20,
) -> List[str]:
    """Generate for a list of prompts in a single forward pass (greedy)."""
    tok = AutoTokenizer.from_pretrained(tokenizer.name_or_path, padding_side="left")
    tok.pad_token_id = tok.eos_token_id

    inputs = tok(texts, return_tensors="pt", padding=True, truncation=True)
    inputs = to_device(inputs, device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             do_sample=False, pad_token_id=tok.eos_token_id)
    return [tok.decode(o, skip_special_tokens=True) for o in out]


# ---------------------------------------------------------------------------
# 4. Perplexity & sequence probability
# ---------------------------------------------------------------------------

def compute_text_probability(
    model,
    tokenizer,
    text: str,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Returns
    -------
    (p_sequence, perplexity)
        p_sequence: joint probability P(t_1 … t_n) under the model.
        perplexity: exp( -mean(log P(t_i | t_<i)) ).
    """
    inputs  = tokenizer(text, return_tensors="pt")
    inputs  = to_device(inputs, device)
    ids     = inputs["input_ids"]

    with torch.no_grad():
        logits = model(**inputs).logits   # (1, seq, vocab)

    log_probs   = F.log_softmax(logits[:, :-1, :], dim=-1)
    target_ids  = ids[:, 1:]
    tok_lps     = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)

    p_seq = math.exp(tok_lps.sum().item())
    ppl   = math.exp(-tok_lps.mean().item())
    return p_seq, ppl


# ---------------------------------------------------------------------------
# 5. Chat-template formatting
# ---------------------------------------------------------------------------

def apply_chat_template(tokenizer, messages: List[Dict[str, str]], add_gen_prompt: bool = True) -> str:
    """Wrap *messages* in the model's chat template."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_gen_prompt)


def chat_generate(
    model,
    tokenizer,
    messages: List[Dict[str, str]],
    device: torch.device,
    max_new_tokens: int = 200,
    temperature: float = 0.7,
) -> str:
    """Format *messages* with the model's chat template and generate a reply."""
    prefix   = apply_chat_template(tokenizer, messages)
    inputs   = tokenizer(prefix, return_tensors="pt", add_special_tokens=False)
    inputs   = to_device(inputs, device)
    n_input  = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][n_input:], skip_special_tokens=True)


# ---------------------------------------------------------------------------
# 6. MMLU evaluation (log-likelihood scoring)
# ---------------------------------------------------------------------------

def score_sequence(
    model,
    tokenizer,
    text: str,
    device: torch.device,
) -> float:
    """Return the sum of log-probs for all tokens in *text*."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
    inputs = to_device(inputs, device)
    with torch.no_grad():
        logits = model(**inputs).logits
    log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
    targets   = inputs["input_ids"][:, 1:]
    mask      = (targets != tokenizer.pad_token_id).float() if tokenizer.pad_token_id is not None else torch.ones_like(targets, dtype=torch.float)
    tok_lps   = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (tok_lps * mask).sum().item()


def build_mmlu_prompts(sample: Dict) -> List[str]:
    """Build one prompt per answer choice for a MMLU sample."""
    q    = sample["question"]
    msgs = []
    for choice in sample["choices"]:
        # Format: question + choice in a single string
        msgs.append(f"Question: {q}\nAnswer: {choice}")
    return msgs


def evaluate_mmlu(model, tokenizer, dataset, device: torch.device, batch_size: int = 4) -> float:
    """
    Evaluate on MMLU via sequence log-likelihood scoring.

    For each question, scores all 4 answers and picks the highest-probability one.
    Returns accuracy.
    """
    from tqdm import tqdm
    y_true = [s["answer"] for s in dataset]
    y_pred = []

    tokenizer_lp = AutoTokenizer.from_pretrained(
        tokenizer.name_or_path, padding_side="right"
    )
    if tokenizer_lp.pad_token_id is None:
        tokenizer_lp.pad_token = tokenizer_lp.eos_token

    for sample in tqdm(dataset, desc="MMLU"):
        prompts = build_mmlu_prompts(sample)
        scores  = []
        for batch_start in range(0, len(prompts), batch_size):
            batch = prompts[batch_start: batch_start + batch_size]
            inputs = tokenizer_lp(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024)
            inputs = to_device(inputs, device)
            with torch.no_grad():
                logits = model(**inputs).logits
            log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
            tgt       = inputs["input_ids"][:, 1:]
            mask_vals = (inputs["attention_mask"][:, 1:]).float()
            tok_lps   = log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            total_lps = (tok_lps * mask_vals).sum(dim=-1)
            scores.extend(total_lps.cpu().tolist())
        y_pred.append(scores.index(max(scores)))

    acc = sum(p == t for p, t in zip(y_pred, y_true)) / len(y_true)
    return acc


# ---------------------------------------------------------------------------
# Demo runner
# ---------------------------------------------------------------------------

def demo_generation():
    model, tokenizer, device = load_model("openai-community/gpt2")
    text = "The future of artificial intelligence is"
    print(f"\nPrompt: {text}")
    for i in range(3):
        print(f"  [{i+1}] {generate(model, tokenizer, text, device, max_new_tokens=30)}")


def demo_perplexity():
    model, tokenizer, device = load_model("openai-community/gpt2")
    sentences = [
        "<|endoftext|>The cat sat on the mat.<|endoftext|>",
        "<|endoftext|>Colourless green ideas sleep furiously.<|endoftext|>",
    ]
    for s in sentences:
        p, ppl = compute_text_probability(model, tokenizer, s, device)
        print(f"  P={p:.3e}  PPL={ppl:.1f}  '{s[:50]}'")


def demo_chat():
    model, tokenizer, device = load_model("HuggingFaceTB/SmolLM2-360M-Instruct", dtype=torch.float16)
    messages = [
        {"role": "system", "content": "You are a concise and helpful assistant."},
        {"role": "user",   "content": "What are the three laws of robotics?"},
    ]
    reply = chat_generate(model, tokenizer, messages, device, max_new_tokens=150)
    print(f"\nAssistant: {reply}")


def demo_mmlu():
    from datasets import load_dataset
    model, tokenizer, device = load_model("unsloth/gemma-2b-it", dtype=torch.float16)
    ds   = load_dataset("cais/mmlu", "global_facts", split="test")
    acc  = evaluate_mmlu(model, tokenizer, ds, device)
    print(f"\nMMLC global_facts accuracy: {acc:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", choices=["generation", "perplexity", "chat", "mmlu"], required=True)
    args = parser.parse_args()

    demos = {
        "generation": demo_generation,
        "perplexity": demo_perplexity,
        "chat":       demo_chat,
        "mmlu":       demo_mmlu,
    }
    demos[args.demo]()
