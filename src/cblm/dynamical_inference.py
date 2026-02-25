"""
Dynamical Inference for CBLM — Direction 5 Integration.

Uses the inference ODE and CAVI from Direction 5 to model token
relationships as a graphical model, then solve for optimal marginals.

The key insight: instead of just counting n-gram frequencies, we can
model token co-occurrences as an energy-based model (Ising-like) where:

  - Variables = recent tokens in context
  - Couplings J_{ij} = PMI (pointwise mutual information) between tokens
  - External fields h_i = log-frequency of token i

Then the mean-field inference ODE finds the MAP distribution over
next tokens, accounting for *all* pairwise interactions simultaneously
(not just the left-to-right chain that n-grams capture).

This module can serve as an additional model in the Solomonoff ensemble.

Usage
-----
    dyn = DynamicalTokenModel(alphabet_size=400)
    dyn.fit(train_tokens)
    probs = dyn.predict(context)  # context-aware token distribution
"""

from __future__ import annotations

import sys
import os
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

# Import Direction 5 dynamical inference
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.direction5_dynamical.inference_ode import (
    IsingModel, cavi, mean_field_free_energy,
)


# ===================================================================
#  Token Co-occurrence Model
# ===================================================================

@dataclass
class CooccurrenceStats:
    """Statistics from token co-occurrence analysis."""
    n_tokens: int
    n_pairs: int
    top_couplings: list[tuple[int, int, float]]  # (tok_i, tok_j, pmi)
    mean_field: float
    max_coupling: float


class DynamicalTokenModel:
    """
    Model token relationships as a graphical model and use variational
    inference to predict next tokens.

    Architecture:
      1. Compute token co-occurrence statistics (PMI matrix)
      2. Build Ising-like graphical model for context window
      3. Use CAVI to find mean-field marginals
      4. Convert marginals to token probability distribution

    The advantage over simple n-grams: captures *all* pairwise
    interactions in the context window, not just adjacent pairs.

    Parameters
    ----------
    alphabet_size : int
        Number of tokens in vocabulary.
    context_window : int
        Size of context window for the graphical model.
    n_top_tokens : int
        Number of top tokens to include in the Ising model
        (keeps the model tractable).
    coupling_strength : float
        Scaling factor for PMI couplings.
    """

    def __init__(
        self,
        alphabet_size: int,
        context_window: int = 8,
        n_top_tokens: int = 50,
        coupling_strength: float = 0.5,
    ):
        self.alphabet_size = alphabet_size
        self.context_window = context_window
        self.n_top_tokens = min(n_top_tokens, alphabet_size)
        self.coupling_strength = coupling_strength

        # Learned statistics
        self._unigram: Optional[np.ndarray] = None      # P(token)
        self._bigram_pmi: Optional[np.ndarray] = None    # PMI matrix
        self._top_tokens: Optional[list[int]] = None     # most frequent tokens
        self._token_to_idx: Optional[dict[int, int]] = None
        self._trained = False

    def fit(
        self,
        tokens: list[int],
        verbose: int = 0,
    ) -> CooccurrenceStats:
        """
        Learn token co-occurrence statistics from training data.

        Computes:
          - Unigram frequencies: P(t)
          - Bigram PMI: log P(t1, t2) / (P(t1) * P(t2))
          - Top tokens for the Ising model

        Parameters
        ----------
        tokens : list[int]
            Training token sequence.
        verbose : int
            Verbosity level.

        Returns
        -------
        CooccurrenceStats
            Summary statistics.
        """
        n = len(tokens)
        alpha = self.alphabet_size

        # Unigram counts
        counts = np.zeros(alpha, dtype=np.float64)
        for t in tokens:
            if t < alpha:
                counts[t] += 1
        total = counts.sum()
        self._unigram = (counts + 1.0) / (total + alpha)  # add-1 smoothing

        # Find top tokens
        top_indices = np.argsort(-counts)[:self.n_top_tokens]
        self._top_tokens = top_indices.tolist()
        self._token_to_idx = {t: i for i, t in enumerate(self._top_tokens)}
        n_top = len(self._top_tokens)

        if verbose >= 1:
            print(f"  DynamicalTokenModel: {n} tokens, "
                  f"top {n_top}/{alpha} in Ising model")

        # Bigram co-occurrence counts (within context window)
        pair_counts = np.zeros((n_top, n_top), dtype=np.float64)
        margin_counts = np.zeros(n_top, dtype=np.float64)

        top_set = set(self._top_tokens)
        for i in range(n):
            ti = tokens[i]
            if ti not in top_set:
                continue
            idx_i = self._token_to_idx[ti]
            margin_counts[idx_i] += 1

            for offset in range(1, min(self.context_window + 1, n - i)):
                tj = tokens[i + offset]
                if tj in top_set:
                    idx_j = self._token_to_idx[tj]
                    pair_counts[idx_i, idx_j] += 1
                    pair_counts[idx_j, idx_i] += 1

        # Compute PMI: log P(i,j) / (P(i) * P(j))
        total_pairs = pair_counts.sum()
        self._bigram_pmi = np.zeros((n_top, n_top))

        if total_pairs > 0:
            for i in range(n_top):
                for j in range(i + 1, n_top):
                    p_ij = (pair_counts[i, j] + 0.1) / (total_pairs + n_top * n_top * 0.1)
                    p_i = (margin_counts[i] + 1.0) / (margin_counts.sum() + n_top)
                    p_j = (margin_counts[j] + 1.0) / (margin_counts.sum() + n_top)
                    pmi = math.log(p_ij / (p_i * p_j + 1e-30) + 1e-30)
                    # Clip PMI to reasonable range
                    pmi = max(-3.0, min(3.0, pmi))
                    self._bigram_pmi[i, j] = pmi
                    self._bigram_pmi[j, i] = pmi

        self._trained = True

        # Collect stats
        top_couplings = []
        for i in range(n_top):
            for j in range(i + 1, n_top):
                if abs(self._bigram_pmi[i, j]) > 0.1:
                    top_couplings.append((
                        self._top_tokens[i],
                        self._top_tokens[j],
                        self._bigram_pmi[i, j],
                    ))
        top_couplings.sort(key=lambda x: abs(x[2]), reverse=True)

        stats = CooccurrenceStats(
            n_tokens=n,
            n_pairs=len(top_couplings),
            top_couplings=top_couplings[:10],
            mean_field=float(np.mean(np.abs(self._bigram_pmi))),
            max_coupling=float(np.max(np.abs(self._bigram_pmi)))
            if n_top > 1 else 0.0,
        )

        if verbose >= 1:
            print(f"  PMI pairs: {len(top_couplings)} with |PMI| > 0.1")
            print(f"  Mean |PMI|: {stats.mean_field:.3f}, "
                  f"max |PMI|: {stats.max_coupling:.3f}")

        return stats

    def predict(self, context: list[int]) -> np.ndarray:
        """
        Predict next-token distribution using dynamical inference.

        Builds a small Ising model from the context tokens and uses
        CAVI to find the mean-field marginals. These marginals
        encode the joint distribution over the context window,
        accounting for all pairwise interactions.

        Parameters
        ----------
        context : list[int]
            Recent context tokens.

        Returns
        -------
        np.ndarray
            Probability distribution over next token (size alphabet_size).
        """
        if not self._trained:
            # Fallback to uniform
            return np.ones(self.alphabet_size) / self.alphabet_size

        # Start with unigram distribution
        probs = self._unigram.copy()

        # Get context tokens that are in our top set
        ctx_indices = []
        for t in context[-self.context_window:]:
            if t in self._token_to_idx:
                ctx_indices.append(self._token_to_idx[t])

        if not ctx_indices or self._bigram_pmi is None:
            return probs / probs.sum()

        # Build a small Ising model: one variable per candidate next token
        # External field = log-unigram + sum of PMI with context tokens
        n_top = len(self._top_tokens)

        h = np.zeros(n_top)
        for i in range(n_top):
            tok = self._top_tokens[i]
            # Log-unigram as base field
            h[i] = math.log(self._unigram[tok] + 1e-30)
            # Add PMI contribution from context
            for ctx_idx in ctx_indices:
                h[i] += self.coupling_strength * self._bigram_pmi[ctx_idx, i]

        # Build coupling matrix (between candidate tokens)
        J = self._bigram_pmi * self.coupling_strength * 0.1
        np.fill_diagonal(J, 0.0)

        # Build neighbors
        neighbors = [[] for _ in range(n_top)]
        for i in range(n_top):
            for j in range(n_top):
                if i != j and abs(J[i, j]) > 0.01:
                    neighbors[i].append(j)

        # Create Ising model
        model = IsingModel(n=n_top, h=h, J=J, neighbors=neighbors)

        # Run CAVI (fast, ~10-50 iterations)
        result = cavi(model, max_iter=50, tol=1e-6)
        marginals = result['marginals']  # in [-1, 1]

        # Convert marginals to probabilities: P(+1) = (1 + m) / 2
        p_top = (1.0 + np.clip(marginals, -0.99, 0.99)) / 2.0

        # Scale to get proper probabilities
        p_top = np.exp(h) * p_top  # combine with base field
        p_top = np.maximum(p_top, 1e-30)

        # Map back to full alphabet
        for i, tok in enumerate(self._top_tokens):
            if tok < self.alphabet_size:
                probs[tok] = p_top[i]

        # Normalize
        probs = np.maximum(probs, 1e-30)
        probs /= probs.sum()

        return probs

    def description_length(self) -> float:
        """Description length of this model in bits."""
        if not self._trained:
            return float('inf')

        n_top = len(self._top_tokens)
        # Parameters: n_top unigram probs + n_top*(n_top-1)/2 PMI values
        n_params = n_top + n_top * (n_top - 1) // 2
        # Each param encoded in ~8 bits
        return n_params * 8.0

    def summary(self) -> str:
        """Human-readable summary."""
        if not self._trained:
            return "DynamicalTokenModel (not trained)"
        n_top = len(self._top_tokens)
        return (f"DynamicalTokenModel: {n_top} tokens, "
                f"window={self.context_window}, "
                f"coupling={self.coupling_strength}")


# ===================================================================
#  Dynamical Predictor Wrapper (for Solomonoff ensemble)
# ===================================================================

class DynamicalPredictor:
    """
    Wrapper that integrates DynamicalTokenModel into the Solomonoff
    ensemble predictor interface (PredictionModel protocol).

    Maintains a sliding window of recent tokens and predicts
    using the graphical model.
    """

    def __init__(self, model: DynamicalTokenModel):
        self.model = model
        self._context: list[int] = []

    def predict(self, context: list[int] = None) -> np.ndarray:
        """Predict next token distribution."""
        return self.model.predict(self._context)

    def update(self, symbol: int):
        """Update context with observed symbol."""
        self._context.append(symbol)
        # Keep only recent context
        max_ctx = self.model.context_window * 2
        if len(self._context) > max_ctx:
            self._context = self._context[-max_ctx:]

    def train(self, data: list[int], verbose: int = 0):
        """Train the underlying model."""
        self.model.fit(data, verbose=verbose)
        self._context = []

    def description_length(self) -> float:
        """Description length in bits."""
        return self.model.description_length()

    def name(self) -> str:
        """Model name for ensemble display."""
        n = len(self.model._top_tokens) if self.model._top_tokens else 0
        return f"Dynamical(n={n})"
