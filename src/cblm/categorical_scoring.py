"""
Categorical Pattern Scoring for CBLM — Direction 1 Integration.

Uses categorical Kolmogorov complexity (K_C) from Direction 1 to score
patterns by their true structural complexity.  Instead of using ad-hoc
compression gain formulas, this module:

  1. Builds a category where objects are tokens and morphisms are
     pattern transformations (substitutions, extensions)
  2. Computes K_C for each morphism (minimum generator composition length)
  3. Uses K_C as a principled "description length" for patterns

The key insight: K_C measures how many basic operations (generators)
are needed to construct a pattern.  Simple patterns (short K_C) should
get higher probability; complex patterns (long K_C) should get lower.

This is Solomonoff's prior made concrete: P(pattern) ∝ 2^{-K_C(pattern)}

Usage
-----
    scorer = CategoricalPatternScorer(vocab_size=400)
    scored_patterns = scorer.score_patterns(patterns, token_frequencies)
"""

from __future__ import annotations

import sys
import os
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

# Import Direction 1 categorical K_C
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.direction1_categorical.category import (
    FiniteCategory, categorical_kolmogorov,
)

from src.cblm.compression import log2
from src.cblm.pattern_mine import Pattern


# ═══════════════════════════════════════════════════════════════════
#  Scored Pattern
# ═══════════════════════════════════════════════════════════════════

@dataclass
class ScoredPattern:
    """A pattern with categorical complexity score."""
    pattern: Pattern
    k_c: float          # categorical Kolmogorov complexity
    description_length: float  # bits: K_C-based
    solomonoff_weight: float   # 2^{-description_length}


# ═══════════════════════════════════════════════════════════════════
#  Token Transformation Category
# ═══════════════════════════════════════════════════════════════════

def build_token_category(
    top_tokens: list[int],
    bigram_counts: dict[tuple[int, int], int],
    min_count: int = 5,
) -> FiniteCategory:
    """
    Build a category from token co-occurrence data.

    Objects: top tokens
    Morphisms: bigram transitions with sufficient count
    Composition: trigram paths (a -> b -> c) = (a -> c)

    This captures the "rewrite structure" of the language:
    morphism a -> b means "token a can be followed by token b".
    K_C then measures the minimum number of basic transitions
    needed to explain a pattern.

    Parameters
    ----------
    top_tokens : list[int]
        Most frequent token IDs to include.
    bigram_counts : dict
        {(token_a, token_b): count} for bigram frequencies.
    min_count : int
        Minimum bigram count to create a morphism.

    Returns
    -------
    FiniteCategory
        The token transformation category.
    """
    n = len(top_tokens)
    token_set = set(top_tokens)
    token_to_idx = {t: i for i, t in enumerate(top_tokens)}

    objects = [str(t) for t in top_tokens]

    # Identity morphisms
    morphisms = []
    identities = {}
    for i, obj in enumerate(objects):
        morphisms.append({
            "name": f"id_{obj}",
            "source": obj,
            "target": obj,
        })
        identities[obj] = i

    # Transition morphisms (bigrams)
    morph_lookup: dict[tuple[str, str], int] = {}
    for (a, b), count in bigram_counts.items():
        if a in token_set and b in token_set and count >= min_count:
            src = str(a)
            tgt = str(b)
            if (src, tgt) not in morph_lookup:
                idx = len(morphisms)
                morphisms.append({
                    "name": f"t_{a}_{b}",
                    "source": src,
                    "target": tgt,
                })
                morph_lookup[(src, tgt)] = idx

    # Composition: if a->b and b->c exist, then a->c = compose(a->b, b->c)
    composition = {}
    for (s1, t1), idx1 in morph_lookup.items():
        for (s2, t2), idx2 in morph_lookup.items():
            if t1 == s2:  # composable
                # Result: s1 -> t2
                result_key = (s1, t2)
                if result_key in morph_lookup:
                    result_idx = morph_lookup[result_key]
                    composition[(idx1, idx2)] = result_idx

    # Add identity compositions
    for obj, id_idx in identities.items():
        for idx, m in enumerate(morphisms):
            if m["source"] == obj:
                composition[(id_idx, idx)] = idx
            if m["target"] == obj:
                composition[(idx, id_idx)] = idx

    return FiniteCategory(
        objects=objects,
        morphisms=morphisms,
        composition=composition,
        identities=identities,
    )


# ═══════════════════════════════════════════════════════════════════
#  Categorical Pattern Scorer
# ═══════════════════════════════════════════════════════════════════

class CategoricalPatternScorer:
    """
    Score patterns using categorical Kolmogorov complexity.

    K_C measures the minimum number of generator compositions needed
    to construct a morphism.  For patterns, this translates to:
    "how many basic token transitions are needed to explain this pattern?"

    Simpler patterns (lower K_C) are more likely under Solomonoff's prior.

    Parameters
    ----------
    vocab_size : int
        Token vocabulary size.
    n_top_tokens : int
        How many top tokens to include in the category.
    """

    def __init__(self, vocab_size: int, n_top_tokens: int = 12):
        self.vocab_size = vocab_size
        self.n_top_tokens = min(n_top_tokens, vocab_size)
        self._category: Optional[FiniteCategory] = None
        self._kc_result: Optional[dict] = None

    def build_category(
        self,
        tokens: list[int],
        verbose: int = 0,
    ) -> dict:
        """
        Build the token transformation category from training data.

        Parameters
        ----------
        tokens : list[int]
            Training token sequence.
        verbose : int
            Verbosity level.

        Returns
        -------
        dict
            Category statistics.
        """
        # Find top tokens by frequency
        freq = {}
        for t in tokens:
            freq[t] = freq.get(t, 0) + 1
        top_tokens = sorted(freq, key=freq.get, reverse=True)[:self.n_top_tokens]

        # Count bigrams
        bigrams: dict[tuple[int, int], int] = {}
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            bigrams[pair] = bigrams.get(pair, 0) + 1

        # Build category (higher min_count to keep category manageable)
        self._category = build_token_category(
            top_tokens, bigrams, min_count=max(5, len(tokens) // 500)
        )

        if verbose >= 1:
            print(f"CategoricalScorer: {len(self._category.objects)} objects, "
                  f"{len(self._category.morphisms)} morphisms, "
                  f"{len(self._category.composition)} compositions")

        # Compute K_C
        try:
            self._kc_result = categorical_kolmogorov(self._category)
            if verbose >= 1:
                print(f"  K_C: max={self._kc_result['max_complexity']}, "
                      f"mean={self._kc_result['mean_complexity']:.1f}, "
                      f"generators={len(self._kc_result['generators'])}")
        except Exception as e:
            if verbose >= 1:
                print(f"  K_C computation failed: {e}")
            self._kc_result = None

        return {
            "n_objects": len(self._category.objects),
            "n_morphisms": len(self._category.morphisms),
            "n_compositions": len(self._category.composition),
            "kc_computed": self._kc_result is not None,
        }

    def score_patterns(
        self,
        patterns: list[Pattern],
    ) -> list[ScoredPattern]:
        """
        Score patterns by their categorical Kolmogorov complexity.

        For each pattern, K_C is computed as the sum of complexities
        of the morphisms (token transitions) that make up the pattern.

        Parameters
        ----------
        patterns : list[Pattern]
            Patterns to score.

        Returns
        -------
        list[ScoredPattern]
            Patterns with K_C scores.
        """
        scored = []
        complexities = self._kc_result["complexities"] if self._kc_result else {}
        morph_by_name = {}
        if self._category:
            for idx, m in enumerate(self._category.morphisms):
                morph_by_name[m["name"]] = idx

        for pattern in patterns:
            k_c = self._pattern_complexity(pattern, complexities, morph_by_name)
            dl = k_c * log2(max(2, len(complexities)))  # bits
            weight = 2.0 ** (-dl) if dl < 50 else 0.0

            scored.append(ScoredPattern(
                pattern=pattern,
                k_c=k_c,
                description_length=dl,
                solomonoff_weight=weight,
            ))

        return scored

    def pattern_description_length(self, pattern: Pattern) -> float:
        """Get description length for a single pattern (in bits)."""
        if not self._kc_result or not self._category:
            # Fallback: use pattern length as proxy
            return pattern.length * log2(self.vocab_size)

        complexities = self._kc_result["complexities"]
        morph_by_name = {m["name"]: idx
                         for idx, m in enumerate(self._category.morphisms)}
        k_c = self._pattern_complexity(pattern, complexities, morph_by_name)
        return k_c * log2(max(2, len(complexities)))

    def _pattern_complexity(
        self,
        pattern: Pattern,
        complexities: dict,
        morph_by_name: dict,
    ) -> float:
        """
        Compute K_C for a pattern.

        A pattern (t1, t2, ..., tn) consists of transitions:
        t1->t2, t2->t3, ..., t(n-1)->tn.
        K_C(pattern) = sum of K_C(each transition).
        """
        tokens = pattern.tokens
        if len(tokens) < 2:
            return 1.0

        total = 0.0
        for i in range(len(tokens) - 1):
            morph_name = f"t_{tokens[i]}_{tokens[i+1]}"
            if morph_name in morph_by_name:
                morph_idx = morph_by_name[morph_name]
                total += complexities.get(morph_idx, pattern.length)
            else:
                # Unknown transition: max complexity
                total += pattern.length

        return total

    def summary(self) -> str:
        """Human-readable summary."""
        lines = ["CategoricalPatternScorer"]
        if self._category:
            lines.append(f"  Category: {len(self._category.objects)} objects, "
                         f"{len(self._category.morphisms)} morphisms")
        if self._kc_result:
            lines.append(f"  K_C: max={self._kc_result['max_complexity']}, "
                         f"mean={self._kc_result['mean_complexity']:.1f}")
            lines.append(f"  Generators: {self._kc_result['generator_names']}")
        return "\n".join(lines)
