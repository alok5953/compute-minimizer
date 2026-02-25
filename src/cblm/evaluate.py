"""
Evaluation metrics for CBLM.

Measures compression quality using:
  - Bits per character (BPC): the key metric — lower = better compression
  - Perplexity: 2^BPC — interpretable as "effective vocabulary size"
  - Cross-entropy: theoretical lower bound from the model

For reference:
  - Random (byte-level): 8.0 BPC
  - Unigram English: ~4.5 BPC
  - Good n-gram: ~3.0 BPC
  - CTW (depth 8): ~2.0-2.5 BPC
  - GPT-2: ~0.9 BPC
  - Shannon entropy of English: ~1.0-1.3 BPC
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from src.cblm.predictor import SolomonoffPredictor
from src.cblm.tokenizer import MDLTokenizer


@dataclass
class EvalResult:
    """Evaluation results."""
    bits_per_char: float
    perplexity: float
    total_bits: float
    n_chars: int
    n_tokens: int
    wall_time: float

    def summary(self) -> str:
        return (
            f"BPC: {self.bits_per_char:.3f}  "
            f"PPL: {self.perplexity:.1f}  "
            f"bits: {self.total_bits:.0f}  "
            f"chars: {self.n_chars}  "
            f"tokens: {self.n_tokens}  "
            f"time: {self.wall_time:.2f}s"
        )


def evaluate_bpc(
    predictor: SolomonoffPredictor,
    tokenizer: MDLTokenizer,
    text: str,
    verbose: int = 0,
) -> EvalResult:
    """
    Evaluate bits-per-character on a text.

    This is the primary metric: how many bits does the model need per
    character of text?  Lower = better compression = better model.

    The model processes the text token-by-token, predicting each token
    and accumulating the log-loss.

    Parameters
    ----------
    predictor : SolomonoffPredictor
        The trained predictor.
    tokenizer : MDLTokenizer
        The tokenizer.
    text : str
        Test text to evaluate on.
    verbose : int
        Verbosity level.

    Returns
    -------
    EvalResult
        Evaluation results.
    """
    t0 = time.time()

    # Encode text to tokens
    tokens = tokenizer.encode(text)
    n_tokens = len(tokens)
    n_chars = len(text)

    if n_tokens == 0:
        return EvalResult(0, 1, 0, 0, 0, 0)

    total_bits = 0.0
    report_interval = max(1, n_tokens // 10)

    for i, token in enumerate(tokens):
        probs = predictor.predict()
        p = probs[token] if token < len(probs) else 1e-10
        p = max(p, 1e-10)  # avoid log(0)
        total_bits -= math.log2(p)
        predictor.update(token)

        if verbose >= 1 and (i + 1) % report_interval == 0:
            running_bpc = total_bits / (i + 1) * n_tokens / n_chars
            print(f"  eval: {i+1}/{n_tokens} tokens, "
                  f"running bpc={running_bpc:.3f}")

    # BPC: total bits / number of characters
    # (not tokens — we want bits per character of original text)
    bpc = total_bits / n_chars if n_chars > 0 else 0
    ppl = 2.0 ** bpc
    wall_time = time.time() - t0

    result = EvalResult(
        bits_per_char=bpc,
        perplexity=ppl,
        total_bits=total_bits,
        n_chars=n_chars,
        n_tokens=n_tokens,
        wall_time=wall_time,
    )

    if verbose >= 1:
        print(f"  {result.summary()}")

    return result


def evaluate_perplexity(
    predictor: SolomonoffPredictor,
    tokenizer: MDLTokenizer,
    text: str,
    verbose: int = 0,
) -> float:
    """
    Evaluate perplexity (2^BPC).

    Perplexity can be interpreted as the effective number of equally
    likely choices the model faces at each character position.

    Parameters
    ----------
    predictor : SolomonoffPredictor
        The trained predictor.
    tokenizer : MDLTokenizer
        The tokenizer.
    text : str
        Test text.
    verbose : int
        Verbosity level.

    Returns
    -------
    float
        Perplexity.
    """
    result = evaluate_bpc(predictor, tokenizer, text, verbose)
    return result.perplexity


def quick_eval(
    predictor: SolomonoffPredictor,
    data: list[int],
    n_samples: int = 1000,
) -> float:
    """
    Quick BPC estimate on raw token sequence (no tokenizer needed).

    Evaluates on the first n_samples tokens.

    Parameters
    ----------
    predictor : SolomonoffPredictor
        The predictor.
    data : list[int]
        Token sequence.
    n_samples : int
        How many tokens to evaluate.

    Returns
    -------
    float
        Estimated bits per token.
    """
    data = data[:n_samples]
    total_bits = 0.0

    for token in data:
        probs = predictor.predict()
        p = probs[token] if token < len(probs) else 1e-10
        p = max(p, 1e-10)
        total_bits -= math.log2(p)
        predictor.update(token)

    return total_bits / len(data) if data else 0.0
