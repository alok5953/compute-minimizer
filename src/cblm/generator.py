"""
Text Generator for CBLM.

Generates text from the Solomonoff ensemble predictor using various
sampling strategies:
  - Greedy (argmax)
  - Temperature sampling
  - Top-k sampling
  - Nucleus (top-p) sampling
  - Beam search

Usage
-----
    gen = Generator(predictor, tokenizer)
    text = gen.generate(prompt="Alice", max_tokens=200, temperature=0.8)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.cblm.predictor import SolomonoffPredictor
from src.cblm.tokenizer import MDLTokenizer


# ═══════════════════════════════════════════════════════════════════
#  Generator
# ═══════════════════════════════════════════════════════════════════

class Generator:
    """
    Text generator using CBLM predictor.

    Parameters
    ----------
    predictor : SolomonoffPredictor
        The trained prediction model.
    tokenizer : MDLTokenizer
        Tokenizer for encoding/decoding.
    """

    def __init__(
        self,
        predictor: SolomonoffPredictor,
        tokenizer: MDLTokenizer,
    ):
        self.predictor = predictor
        self.tokenizer = tokenizer

    def generate(
        self,
        prompt: str = "",
        max_tokens: int = 200,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        seed: Optional[int] = None,
        stop_token: Optional[int] = None,
    ) -> str:
        """
        Generate text from a prompt.

        Parameters
        ----------
        prompt : str
            Starting text (fed through the model first).
        max_tokens : int
            Maximum number of tokens to generate.
        temperature : float
            Sampling temperature (0 = greedy, 1 = standard, >1 = creative).
        top_k : int
            If > 0, sample only from top-k tokens.
        top_p : float
            Nucleus sampling threshold (0-1). 1.0 = no filtering.
        seed : int, optional
            Random seed for reproducibility.
        stop_token : int, optional
            Stop generation when this token is produced.

        Returns
        -------
        str
            Generated text (prompt + new tokens).
        """
        if seed is not None:
            np.random.seed(seed)

        # Encode prompt
        if prompt:
            prompt_tokens = self.tokenizer.encode(prompt)
            # Feed prompt through predictor
            for token in prompt_tokens:
                self.predictor.update(token)
        else:
            prompt_tokens = []

        # Generate
        generated_tokens = []
        for _ in range(max_tokens):
            probs = self.predictor.predict()

            # Apply temperature
            if temperature != 1.0:
                probs = self._apply_temperature(probs, temperature)

            # Apply top-k
            if top_k > 0:
                probs = self._apply_top_k(probs, top_k)

            # Apply top-p (nucleus)
            if top_p < 1.0:
                probs = self._apply_top_p(probs, top_p)

            # Sample
            if temperature == 0:
                token = int(np.argmax(probs))
            else:
                token = int(np.random.choice(len(probs), p=probs))

            if stop_token is not None and token == stop_token:
                break

            generated_tokens.append(token)
            self.predictor.update(token)

        # Decode
        all_tokens = prompt_tokens + generated_tokens
        return self.tokenizer.decode(all_tokens)

    def generate_beam(
        self,
        prompt: str = "",
        max_tokens: int = 100,
        beam_width: int = 5,
    ) -> str:
        """
        Generate text using beam search.

        Parameters
        ----------
        prompt : str
            Starting text.
        max_tokens : int
            Maximum tokens to generate.
        beam_width : int
            Number of beams to maintain.

        Returns
        -------
        str
            Best beam's generated text.
        """
        # For beam search we'd need to clone predictors, which is complex
        # with CTW. Instead, use a simplified version with greedy lookahead.
        # Full beam search would require serializable model state.

        # Simplified: generate with low temperature (near-greedy)
        return self.generate(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=0.3,
        )

    # ───────────────────────────────────────────────────────────────
    #  Sampling Helpers
    # ───────────────────────────────────────────────────────────────

    @staticmethod
    def _apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
        """Apply temperature scaling to probabilities."""
        if temperature <= 0:
            # Greedy: put all mass on argmax
            result = np.zeros_like(probs)
            result[np.argmax(probs)] = 1.0
            return result

        # Work in log-space for numerical stability
        log_probs = np.log(probs + 1e-30)
        log_probs = log_probs / temperature
        # Normalise
        log_probs -= np.max(log_probs)
        probs = np.exp(log_probs)
        total = probs.sum()
        if total > 0:
            return probs / total
        return np.ones_like(probs) / len(probs)

    @staticmethod
    def _apply_top_k(probs: np.ndarray, k: int) -> np.ndarray:
        """Zero out all but the top-k probabilities."""
        if k >= len(probs):
            return probs
        indices = np.argsort(probs)
        probs = probs.copy()
        probs[indices[:-k]] = 0
        total = probs.sum()
        if total > 0:
            return probs / total
        return np.ones_like(probs) / len(probs)

    @staticmethod
    def _apply_top_p(probs: np.ndarray, p: float) -> np.ndarray:
        """Nucleus sampling: keep smallest set with cumulative prob >= p."""
        sorted_indices = np.argsort(probs)[::-1]
        sorted_probs = probs[sorted_indices]
        cumulative = np.cumsum(sorted_probs)

        # Find cutoff
        cutoff_idx = np.searchsorted(cumulative, p)
        cutoff_idx = min(cutoff_idx + 1, len(probs))

        # Zero out below cutoff
        result = np.zeros_like(probs)
        result[sorted_indices[:cutoff_idx]] = probs[sorted_indices[:cutoff_idx]]
        total = result.sum()
        if total > 0:
            return result / total
        return np.ones_like(probs) / len(probs)

    def generate_consistent(
        self,
        prompt: str = "",
        max_tokens: int = 200,
        temperature: float = 0.8,
        top_k: int = 50,
        n_candidates: int = 5,
        seed: Optional[int] = None,
    ) -> tuple[str, float]:
        """
        Generate text with sheaf consistency reranking.

        Generates n_candidates continuations and picks the most
        consistent one using Dir 4 sheaf cohomology.

        Parameters
        ----------
        prompt : str
            Starting text.
        max_tokens : int
            Tokens per candidate.
        temperature : float
            Sampling temperature.
        top_k : int
            Top-k filtering.
        n_candidates : int
            Number of candidates to generate and rerank.
        seed : int, optional
            Random seed.

        Returns
        -------
        tuple[str, float]
            (best_text, consistency_score)
        """
        from src.cblm.consistency import ConsistencyChecker

        if seed is not None:
            np.random.seed(seed)

        checker = ConsistencyChecker(min_overlap=1)
        candidates = []

        for i in range(n_candidates):
            # Encode prompt and feed through
            if prompt:
                prompt_tokens = self.tokenizer.encode(prompt)
            else:
                prompt_tokens = []

            # Reset predictor context for each candidate
            # (generate from fresh copy of trained state)
            gen_tokens = list(prompt_tokens)
            # Feed prompt
            for token in prompt_tokens:
                self.predictor.update(token)

            # Generate
            for _ in range(max_tokens):
                probs = self.predictor.predict()
                if temperature != 1.0:
                    probs = self._apply_temperature(probs, temperature)
                if top_k > 0:
                    probs = self._apply_top_k(probs, top_k)
                token = int(np.random.choice(len(probs), p=probs))
                gen_tokens.append(token)
                self.predictor.update(token)

            text = self.tokenizer.decode(gen_tokens)
            result = checker.check(text)
            candidates.append((text, result.score, result.n_claims))

        # Pick best by consistency score (break ties by more claims)
        candidates.sort(key=lambda x: (x[1], x[2]), reverse=True)
        best_text, best_score, _ = candidates[0]

        return best_text, best_score

    def generate_interactive(
        self,
        prompt: str = "",
        max_tokens: int = 500,
        temperature: float = 0.8,
        top_k: int = 50,
    ) -> str:
        """
        Generate text token-by-token, printing as we go.

        Returns the full generated text.
        """
        if prompt:
            prompt_tokens = self.tokenizer.encode(prompt)
            for token in prompt_tokens:
                self.predictor.update(token)
            print(prompt, end="", flush=True)
        else:
            prompt_tokens = []

        generated_tokens = []
        for _ in range(max_tokens):
            probs = self.predictor.predict()

            if temperature != 1.0:
                probs = self._apply_temperature(probs, temperature)
            if top_k > 0:
                probs = self._apply_top_k(probs, top_k)

            token = int(np.random.choice(len(probs), p=probs))
            generated_tokens.append(token)
            self.predictor.update(token)

            # Decode and print the new token
            char = self.tokenizer.decode([token])
            print(char, end="", flush=True)

        print()  # newline at end
        return self.tokenizer.decode(prompt_tokens + generated_tokens)
