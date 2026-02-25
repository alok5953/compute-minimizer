"""
Core compression utilities for CBLM.

Provides:
  - LZ77-style back-references (pattern matching in a sliding window)
  - MDL (Minimum Description Length) scoring
  - Description length computation for models and data given models
  - Arithmetic coding helpers (log-probability accumulation)

All lengths are in bits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


# ═══════════════════════════════════════════════════════════════════
#  Constants
# ═══════════════════════════════════════════════════════════════════

LOG2 = math.log(2.0)


def log2(x: float) -> float:
    """Safe log base 2 (returns inf for 0)."""
    if x <= 0:
        return float("inf")
    return math.log(x) / LOG2


# ═══════════════════════════════════════════════════════════════════
#  LZ77 Back-References
# ═══════════════════════════════════════════════════════════════════

@dataclass
class LZ77Match:
    """A back-reference: copy `length` symbols from `offset` positions back."""
    offset: int
    length: int
    next_symbol: int  # the literal after the match


def lz77_references(
    data: Sequence[int],
    window_size: int = 4096,
    min_match: int = 3,
) -> list[LZ77Match]:
    """
    Compute LZ77-style back-references for a sequence of integer tokens.

    Returns a list of (offset, length, next_symbol) tuples describing how
    the sequence can be reconstructed from earlier occurrences.  This gives
    a practical approximation to Kolmogorov complexity.

    Parameters
    ----------
    data : sequence of ints
        Token sequence to compress.
    window_size : int
        How far back to look for matches.
    min_match : int
        Minimum match length to emit a reference (shorter = literal).

    Returns
    -------
    list[LZ77Match]
        The LZ77 factorisation of the data.
    """
    n = len(data)
    refs: list[LZ77Match] = []
    i = 0

    while i < n:
        best_offset = 0
        best_length = 0

        # Search window for longest match
        start = max(0, i - window_size)
        for j in range(start, i):
            length = 0
            while (i + length < n and
                   length < window_size and
                   data[j + length] == data[i + length]):
                length += 1
            if length > best_length:
                best_length = length
                best_offset = i - j

        if best_length >= min_match:
            next_sym = data[i + best_length] if i + best_length < n else -1
            refs.append(LZ77Match(best_offset, best_length, next_sym))
            i += best_length + (1 if next_sym >= 0 else 0)
        else:
            refs.append(LZ77Match(0, 0, data[i]))
            i += 1

    return refs


def lz77_compressed_size(data: Sequence[int], window_size: int = 4096) -> float:
    """
    Approximate compressed size in bits using LZ77.

    Each reference costs: log2(window_size) + log2(max_match) + log2(alphabet)
    Each literal costs: log2(alphabet)
    """
    if len(data) == 0:
        return 0.0

    refs = lz77_references(data, window_size)
    alphabet = max(data) + 1 if data else 256
    log_alpha = log2(alphabet)
    log_window = log2(window_size)
    max_match = max((r.length for r in refs), default=1)
    log_match = log2(max_match) if max_match > 0 else 1.0

    total = 0.0
    for ref in refs:
        if ref.length > 0:
            # reference: 1 (flag) + offset + length + next literal
            total += 1 + log_window + log_match
            if ref.next_symbol >= 0:
                total += log_alpha
        else:
            # literal: 1 (flag) + symbol
            total += 1 + log_alpha

    return total


# ═══════════════════════════════════════════════════════════════════
#  MDL Scoring
# ═══════════════════════════════════════════════════════════════════

def description_length(model_cost: float, data_given_model_cost: float) -> float:
    """
    Two-part MDL: total description length = L(model) + L(data | model).

    Parameters
    ----------
    model_cost : float
        Bits to describe the model itself.
    data_given_model_cost : float
        Bits to describe the data using the model.

    Returns
    -------
    float
        Total description length in bits.
    """
    return model_cost + data_given_model_cost


def mdl_score(
    data: Sequence[int],
    model_params: int,
    log_likelihood: float,
    param_precision: float = 8.0,
) -> float:
    """
    MDL score for a model: L(model) + L(data | model).

    Parameters
    ----------
    data : sequence
        The data being modelled.
    model_params : int
        Number of free parameters in the model.
    log_likelihood : float
        Log-likelihood of data under the model (in nats).
    param_precision : float
        Bits per parameter for model description.

    Returns
    -------
    float
        MDL score in bits (lower = better compression = better model).
    """
    model_cost = model_params * param_precision
    data_cost = -log_likelihood / LOG2  # convert nats -> bits
    return description_length(model_cost, data_cost)


def merge_gain(
    corpus: list[int],
    pair: tuple[int, int],
    pair_count: int,
    vocab_size: int,
) -> float:
    """
    MDL gain from merging a pair of tokens into a single new token.

    gain = savings_from_shorter_corpus - cost_of_new_vocabulary_entry

    Parameters
    ----------
    corpus : list[int]
        Current tokenised corpus.
    pair : tuple[int, int]
        The pair (a, b) to merge.
    pair_count : int
        How many times this pair appears.
    vocab_size : int
        Current vocabulary size.

    Returns
    -------
    float
        MDL gain in bits (positive = good merge).
    """
    # Savings: each occurrence replaces 2 tokens with 1
    # In bits: pair_count * log2(corpus_len) approximately
    # (since each token position costs ~log2(vocab_size) bits)
    log_vocab = log2(vocab_size)

    # Each merge saves one token position, costing log2(vocab) bits
    savings = pair_count * log_vocab

    # Cost: describing the new merge rule
    # Need to specify which two tokens merge: 2 * log2(vocab_size)
    rule_cost = 2 * log_vocab

    return savings - rule_cost


# ═══════════════════════════════════════════════════════════════════
#  Probability / Coding Helpers
# ═══════════════════════════════════════════════════════════════════

def log_sum_exp(a: float, b: float) -> float:
    """Numerically stable log(exp(a) + exp(b))."""
    if a == float("-inf"):
        return b
    if b == float("-inf"):
        return a
    mx = max(a, b)
    return mx + math.log(math.exp(a - mx) + math.exp(b - mx))


def krichevsky_trofimov(counts: dict[int, int], alphabet_size: int) -> float:
    """
    KT estimator: sequential probability assignment.

    P_KT(x_{1:n}) = prod_{t=1}^{n} (count(x_t, x_{1:t-1}) + 0.5) / (t - 1 + alphabet/2)

    Returns log-probability (base e).

    Parameters
    ----------
    counts : dict[int, int]
        Symbol -> count mapping.
    alphabet_size : int
        Number of possible symbols.
    """
    total = sum(counts.values())
    if total == 0:
        return 0.0

    log_prob = 0.0
    running_counts: dict[int, int] = {}
    running_total = 0

    # This computes the sequential probability
    # For efficiency, we use the closed-form with Gamma functions:
    # P_KT = prod_s Gamma(n_s + 0.5) / Gamma(0.5) * Gamma(|A|/2) / Gamma(n + |A|/2)
    from math import lgamma
    half_alpha = alphabet_size / 2.0
    log_prob = lgamma(half_alpha) - lgamma(total + half_alpha)
    for s, n_s in counts.items():
        log_prob += lgamma(n_s + 0.5) - lgamma(0.5)

    return log_prob


def normalize_log_probs(log_probs: np.ndarray) -> np.ndarray:
    """
    Convert log-probabilities to probabilities via numerically stable softmax.

    Parameters
    ----------
    log_probs : np.ndarray
        Array of log-probabilities.

    Returns
    -------
    np.ndarray
        Normalised probability distribution.
    """
    if len(log_probs) == 0:
        return np.array([])
    mx = np.max(log_probs)
    if mx == float("-inf"):
        # All -inf: return uniform
        n = len(log_probs)
        return np.ones(n) / n
    shifted = log_probs - mx
    probs = np.exp(shifted)
    total = probs.sum()
    if total == 0:
        return np.ones(len(probs)) / len(probs)
    return probs / total


def entropy(probs: np.ndarray) -> float:
    """Shannon entropy in bits."""
    probs = probs[probs > 0]
    return -float(np.sum(probs * np.log2(probs)))


def cross_entropy_bits(true_symbols: Sequence[int], predicted_probs: list[np.ndarray]) -> float:
    """
    Cross-entropy in bits/symbol.

    Parameters
    ----------
    true_symbols : sequence of ints
        The actual symbols.
    predicted_probs : list of np.ndarray
        predicted_probs[t][s] = P(symbol=s at position t).

    Returns
    -------
    float
        Average bits per symbol.
    """
    total_bits = 0.0
    n = len(true_symbols)
    for t in range(n):
        s = true_symbols[t]
        p = predicted_probs[t]
        if s < len(p) and p[s] > 0:
            total_bits -= math.log2(p[s])
        else:
            total_bits += 20.0  # penalty for zero-probability event
    return total_bits / n if n > 0 else 0.0
