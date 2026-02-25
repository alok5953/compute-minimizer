"""
Solomonoff Ensemble Predictor.

Combines multiple prediction models weighted by their description length,
approximating Solomonoff's universal prior:

    M(x) = Σ_p 2^{-|p|} · [p generates x]

In practice, we maintain a pool of models (CTW at different depths,
pattern-based predictor, n-gram) and weight each by 2^{-K(model)}
where K is the model's approximate description length.

This is Bayesian model averaging with a universal prior over models.

Usage
-----
    predictor = SolomonoffPredictor(alphabet_size=256)
    predictor.add_ctw(depth=8)
    predictor.add_ctw(depth=12)
    predictor.add_patterns(pattern_library)
    predictor.add_ngram(n=3)

    predictor.train(data)
    probs = predictor.predict()
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Protocol

import numpy as np

from src.cblm.compression import normalize_log_probs, log2
from src.cblm.context_tree import CTWModel
from src.cblm.pattern_mine import PatternLibrary


# ═══════════════════════════════════════════════════════════════════
#  Model Interface
# ═══════════════════════════════════════════════════════════════════

class PredictionModel:
    """Interface for a prediction model in the ensemble."""

    def predict(self, context: list[int]) -> np.ndarray:
        """Return probability distribution over next symbol."""
        raise NotImplementedError

    def update(self, symbol: int) -> None:
        """Update with an observed symbol."""
        pass

    def description_length(self) -> float:
        """Approximate description length of the model in bits."""
        raise NotImplementedError

    def name(self) -> str:
        raise NotImplementedError


# ═══════════════════════════════════════════════════════════════════
#  CTW Wrapper
# ═══════════════════════════════════════════════════════════════════

class CTWWrapper(PredictionModel):
    """Wraps a CTWModel as a PredictionModel."""

    def __init__(self, depth: int, alphabet_size: int):
        self.model = CTWModel(depth=depth, alphabet_size=alphabet_size)
        self._depth = depth

    def predict(self, context: list[int]) -> np.ndarray:
        return self.model.predict()

    def update(self, symbol: int) -> None:
        self.model.update(symbol)

    def description_length(self) -> float:
        # Model complexity: depth * alphabet_size (parameters of tree structure)
        # Plus a constant for the algorithm itself
        return self._depth * math.log2(max(2, self.model.alphabet_size)) + 32

    def name(self) -> str:
        return f"CTW(d={self._depth})"


# ═══════════════════════════════════════════════════════════════════
#  N-gram Wrapper
# ═══════════════════════════════════════════════════════════════════

class NGramModel(PredictionModel):
    """Simple n-gram model with add-delta smoothing."""

    def __init__(self, n: int, alphabet_size: int):
        self._n = n
        self._alphabet_size = alphabet_size
        self._counts: dict[tuple[int, ...], np.ndarray] = {}
        self._context: list[int] = []
        # Unigram counts for backoff
        self._unigram = np.zeros(alphabet_size)

    def predict(self, context: list[int]) -> np.ndarray:
        ctx = tuple(self._context[-(self._n - 1):]) if self._n > 1 else ()
        if ctx in self._counts:
            counts = self._counts[ctx]
            total = counts.sum()
            if total > 0:
                # Interpolate with unigram for smoothing
                uni_total = self._unigram.sum()
                if uni_total > 0:
                    uni_probs = self._unigram / uni_total
                else:
                    uni_probs = np.ones(self._alphabet_size) / self._alphabet_size
                lam = 0.8  # weight of n-gram vs backoff
                probs = lam * counts / total + (1 - lam) * uni_probs
                return probs
        # Fall back to unigram
        uni_total = self._unigram.sum()
        if uni_total > 0:
            probs = (self._unigram + 0.1) / (uni_total + 0.1 * self._alphabet_size)
        else:
            probs = np.ones(self._alphabet_size) / self._alphabet_size
        return probs

    def update(self, symbol: int) -> None:
        ctx = tuple(self._context[-(self._n - 1):]) if self._n > 1 else ()
        if ctx not in self._counts:
            self._counts[ctx] = np.zeros(self._alphabet_size)
        self._counts[ctx][symbol] += 1
        self._unigram[symbol] += 1
        self._context.append(symbol)

    def description_length(self) -> float:
        # Count only non-zero entries (sparse representation)
        total_nonzero = sum(int((c > 0).sum()) for c in self._counts.values())
        bits_per_count = math.log2(max(2, max(
            (c.max() for c in self._counts.values()), default=1
        )))
        # Each non-zero entry: context address + symbol + count
        context_bits = math.log2(max(2, len(self._counts)))
        symbol_bits = math.log2(max(2, self._alphabet_size))
        return total_nonzero * (context_bits + symbol_bits + bits_per_count) + 16

    def name(self) -> str:
        return f"NGram(n={self._n})"


# ═══════════════════════════════════════════════════════════════════
#  Pattern-Based Predictor
# ═══════════════════════════════════════════════════════════════════

class PatternPredictor(PredictionModel):
    """Prediction based on pattern library matching."""

    def __init__(self, library: PatternLibrary, alphabet_size: int):
        self._library = library
        self._alphabet_size = alphabet_size
        self._context: list[int] = []

    def predict(self, context: list[int]) -> np.ndarray:
        # Get pattern-based scores
        scores = self._library.predict(self._context)
        # Convert to probabilities with uniform smoothing
        if scores.sum() > 0:
            probs = scores + 1.0 / self._alphabet_size  # smoothing
            probs = probs / probs.sum()
        else:
            probs = np.ones(self._alphabet_size) / self._alphabet_size
        return probs

    def update(self, symbol: int) -> None:
        self._context.append(symbol)

    def description_length(self) -> float:
        # Pattern dictionary size
        total = 0.0
        for p in self._library.patterns:
            total += p.length * math.log2(max(2, self._alphabet_size))
        return total + 32  # + algorithm overhead

    def name(self) -> str:
        return f"Pattern(n={self._library.n_patterns})"


# ═══════════════════════════════════════════════════════════════════
#  Solomonoff Ensemble
# ═══════════════════════════════════════════════════════════════════

class SolomonoffPredictor:
    """
    Solomonoff-weighted ensemble of prediction models.

    Each model is weighted by 2^{-K(model)} where K is its description
    length.  The ensemble prediction is:

        P(next) = Σ_i w_i * P_i(next) / Σ_i w_i

    This approximates Solomonoff's universal distribution.

    Parameters
    ----------
    alphabet_size : int
        Number of possible symbols.
    """

    def __init__(self, alphabet_size: int = 256):
        self.alphabet_size = alphabet_size
        self.models: list[PredictionModel] = []
        self._log_weights: list[float] = []
        self._context: list[int] = []

    def add_ctw(self, depth: int) -> None:
        """Add a CTW model at the given depth."""
        self.models.append(CTWWrapper(depth, self.alphabet_size))
        self._log_weights.append(0.0)  # placeholder, computed after train

    def add_ngram(self, n: int) -> None:
        """Add an n-gram model."""
        self.models.append(NGramModel(n, self.alphabet_size))
        self._log_weights.append(0.0)

    def add_patterns(self, library: PatternLibrary) -> None:
        """Add a pattern-based predictor."""
        self.models.append(PatternPredictor(library, self.alphabet_size))
        self._log_weights.append(0.0)

    def add_dynamical(
        self,
        context_window: int = 8,
        n_top_tokens: int = 50,
        coupling_strength: float = 0.5,
    ) -> None:
        """Add a dynamical (CAVI/Ising) token model."""
        from src.cblm.dynamical_inference import (
            DynamicalTokenModel, DynamicalPredictor,
        )
        dyn = DynamicalTokenModel(
            alphabet_size=self.alphabet_size,
            context_window=context_window,
            n_top_tokens=n_top_tokens,
            coupling_strength=coupling_strength,
        )
        self.models.append(DynamicalPredictor(dyn))
        self._log_weights.append(0.0)

    def add_model(self, model: PredictionModel) -> None:
        """Add a custom prediction model."""
        self.models.append(model)
        self._log_weights.append(0.0)

    def train(self, data: list[int], verbose: int = 0) -> dict:
        """
        Train all models on the data and compute Solomonoff weights.

        Parameters
        ----------
        data : list[int]
            Training sequence.
        verbose : int
            Verbosity level.

        Returns
        -------
        dict
            Training statistics.
        """
        n = len(data)
        n_models = len(self.models)
        model_bits = np.zeros(n_models)
        report_interval = max(1, n // 10)

        if verbose >= 1:
            print(f"SolomonoffPredictor: training {n_models} models "
                  f"on {n} symbols")

        # Pre-train models that need bulk data (e.g. dynamical/CAVI)
        for model in self.models:
            if hasattr(model, 'train') and callable(model.train):
                try:
                    model.train(data, verbose=0)
                except TypeError:
                    pass  # model.train() may not accept these args

        # Train all models online
        for i, symbol in enumerate(data):
            for j, model in enumerate(self.models):
                probs = model.predict(self._context)
                p = probs[symbol] if symbol < len(probs) else 1e-10
                if p > 0:
                    model_bits[j] -= math.log2(p)
                else:
                    model_bits[j] += 20.0

                model.update(symbol)

            self._context.append(symbol)

            if verbose >= 1 and (i + 1) % report_interval == 0:
                print(f"  train: {i+1}/{n} symbols")

        # Compute Solomonoff weights
        # Use empirical BPC as the primary signal (this IS Bayesian —
        # the log-loss on training data is -log P(data | model))
        # Add a mild structural prior (description length / data_size)
        for j, model in enumerate(self.models):
            dl = model.description_length()
            bpc = model_bits[j] / n if n > 0 else 8.0
            # Weight = -BPC * n (log-likelihood) - dl/n (normalised prior)
            # Using BPC directly gives weights on a comparable scale
            self._log_weights[j] = -(bpc + dl / max(n, 1)) * math.log(2.0)
            if verbose >= 1:
                print(f"  {model.name()}: bpc={bpc:.3f}, "
                      f"desc_len={dl:.0f} bits")

        # Normalise weights with temperature to avoid winner-take-all
        # Temperature > 1 spreads weight more evenly
        weight_temp = 0.1  # lower = more spread
        tempered = [lw * weight_temp for lw in self._log_weights]
        max_lw = max(tempered) if tempered else 0
        total = sum(math.exp(lw - max_lw) for lw in tempered)
        norm_weights = [math.exp(lw - max_lw) / total for lw in tempered]

        # Store the tempered weights for prediction
        self._log_weights = tempered

        if verbose >= 1:
            for j, model in enumerate(self.models):
                print(f"  {model.name()}: weight={norm_weights[j]:.4f}")

        best_bpc = min(model_bits) / n if n > 0 else 0
        return {
            "n_symbols": n,
            "n_models": n_models,
            "best_bpc": best_bpc,
            "model_names": [m.name() for m in self.models],
            "weights": norm_weights,
        }

    def predict(self) -> np.ndarray:
        """
        Predict next symbol using Solomonoff-weighted ensemble.

        Returns
        -------
        np.ndarray
            Probability distribution over alphabet.
        """
        if not self.models:
            return np.ones(self.alphabet_size) / self.alphabet_size

        # Compute normalised weights
        if self._log_weights:
            max_lw = max(self._log_weights)
            weights = np.array([math.exp(lw - max_lw)
                                for lw in self._log_weights])
            weights /= weights.sum()
        else:
            weights = np.ones(len(self.models)) / len(self.models)

        # Weighted average of predictions
        ensemble = np.zeros(self.alphabet_size)
        for w, model in zip(weights, self.models):
            probs = model.predict(self._context)
            if len(probs) < self.alphabet_size:
                padded = np.zeros(self.alphabet_size)
                padded[:len(probs)] = probs
                probs = padded
            ensemble += w * probs

        # Ensure valid distribution
        total = ensemble.sum()
        if total > 0:
            ensemble /= total
        else:
            ensemble = np.ones(self.alphabet_size) / self.alphabet_size

        return ensemble

    def update(self, symbol: int) -> None:
        """Update all models with observed symbol."""
        for model in self.models:
            model.update(symbol)
        self._context.append(symbol)

    def reset_context(self) -> None:
        """Reset context window without losing training weights."""
        self._context = []
        for model in self.models:
            if hasattr(model, '_context'):
                model._context = []

    def predict_and_update(self, symbol: int) -> np.ndarray:
        """Predict, then update. Returns the prediction before update."""
        probs = self.predict()
        self.update(symbol)
        return probs

    def summary(self) -> str:
        lines = [
            f"SolomonoffPredictor: {len(self.models)} models, "
            f"alphabet={self.alphabet_size}",
        ]
        if self._log_weights:
            max_lw = max(self._log_weights)
            total = sum(math.exp(lw - max_lw) for lw in self._log_weights)
            for j, model in enumerate(self.models):
                w = math.exp(self._log_weights[j] - max_lw) / total
                lines.append(f"  {model.name()}: weight={w:.4f}")
        return "\n".join(lines)
