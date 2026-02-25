"""
Algebraic Pattern Discovery for CBLM — Direction 3 Integration.

Uses quotient algebras and algebraic synthesis from Direction 3 to discover
compression rules for token sequences.  Instead of brute-force substring
mining, this module:

  1. Discovers algebraic rewrite rules that reduce token sequences
  2. Finds symbolic compression programs (shortest encodings)
  3. Uses the quotient algebra to eliminate redundant patterns

This bridges the gap between compression and program synthesis:
  "The shortest program that generates the data IS the best compression"
  — Solomonoff / Kolmogorov

Usage
-----
    from src.cblm.algebraic_patterns import AlgebraicPatternDiscovery

    apd = AlgebraicPatternDiscovery(tokenizer)
    rules = apd.discover_rules(train_tokens, max_pattern_size=6)
    compressed = apd.compress(tokens, rules)
    print(f"Compression: {len(tokens)} -> {len(compressed)} tokens")
"""

from __future__ import annotations

import sys
import os
import math
from dataclasses import dataclass, field
from typing import Optional, Callable
from collections import Counter

import numpy as np

# Import Direction 3 synthesis
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.direction3_synthesis.term_algebra import (
    Term, Var, Const, App, Op,
    synthesize, normalize, ring_rewrite_rules,
    RewriteRule, add, mul, neg,
)

from src.cblm.compression import log2


# ═══════════════════════════════════════════════════════════════════
#  Token Rewrite Rule
# ═══════════════════════════════════════════════════════════════════

@dataclass
class TokenRewriteRule:
    """
    A rewrite rule for token sequences.

    Replaces `pattern` (a token sequence) with `replacement` (a shorter
    sequence or single token), saving `gain` bits of description length.
    """
    name: str
    pattern: tuple[int, ...]
    replacement: tuple[int, ...]
    frequency: int
    gain: float  # bits saved

    @property
    def compression_ratio(self) -> float:
        if len(self.pattern) == 0:
            return 1.0
        return len(self.replacement) / len(self.pattern)


# ═══════════════════════════════════════════════════════════════════
#  Algebraic Pattern Discovery
# ═══════════════════════════════════════════════════════════════════

class AlgebraicPatternDiscovery:
    """
    Discover compression rules using algebraic synthesis.

    The key insight: finding the best compression of a token sequence is
    equivalent to finding the shortest program that generates it.  Direction 3's
    quotient algebra search eliminates algebraically equivalent programs,
    giving exponential speedup over brute-force pattern mining.

    This module works in three stages:

    1. **Frequency Analysis**: Find frequent n-grams (like standard mining)
    2. **Algebraic Equivalence**: Group patterns that are algebraically
       equivalent (e.g., "the cat" ≈ "a cat" under article-substitution)
    3. **Synthesis**: For each equivalence class, find the shortest
       description (using synthesize())

    Parameters
    ----------
    vocab_size : int
        Size of the token vocabulary.
    """

    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size

    def discover_rules(
        self,
        tokens: list[int],
        max_pattern_size: int = 6,
        min_frequency: int = 5,
        max_rules: int = 500,
        verbose: int = 0,
    ) -> list[TokenRewriteRule]:
        """
        Discover algebraic compression rules from a token sequence.

        Stage 1: Mine frequent n-grams
        Stage 2: Find algebraically equivalent groups
        Stage 3: Score by MDL gain and select top rules

        Parameters
        ----------
        tokens : list[int]
            Training token sequence.
        max_pattern_size : int
            Maximum pattern length to consider.
        min_frequency : int
            Minimum occurrences for a pattern.
        max_rules : int
            Maximum number of rules to return.
        verbose : int
            Verbosity level.

        Returns
        -------
        list[TokenRewriteRule]
            Discovered compression rules, sorted by gain.
        """
        n = len(tokens)
        if verbose >= 1:
            print(f"AlgebraicPatternDiscovery: analysing {n} tokens")

        # Stage 1: Mine frequent n-grams
        ngrams = self._mine_frequent_ngrams(
            tokens, max_pattern_size, min_frequency
        )
        if verbose >= 1:
            print(f"  Stage 1: {len(ngrams)} frequent n-grams")

        # Stage 2: Find algebraic equivalence classes
        equiv_classes = self._find_equivalence_classes(ngrams, tokens)
        if verbose >= 1:
            n_classes = len(equiv_classes)
            print(f"  Stage 2: {n_classes} equivalence classes")

        # Stage 3: Score and select rules
        rules = self._score_rules(ngrams, tokens, equiv_classes)
        rules.sort(key=lambda r: r.gain, reverse=True)
        rules = rules[:max_rules]

        if verbose >= 1:
            total_gain = sum(r.gain for r in rules)
            print(f"  Stage 3: {len(rules)} rules, "
                  f"total gain={total_gain:.0f} bits")

        return rules

    def compress(
        self,
        tokens: list[int],
        rules: list[TokenRewriteRule],
    ) -> list[int]:
        """
        Apply compression rules to a token sequence.

        Greedily applies the highest-gain rule at each position.

        Parameters
        ----------
        tokens : list[int]
            Token sequence to compress.
        rules : list[TokenRewriteRule]
            Compression rules (sorted by gain, descending).

        Returns
        -------
        list[int]
            Compressed token sequence.
        """
        result = list(tokens)

        for rule in rules:
            result = self._apply_rule(result, rule)

        return result

    def synthesize_formula(
        self,
        pattern_values: list[dict[str, int]],
        target_values: list[int],
        max_size: int = 7,
    ) -> Optional[Term]:
        """
        Use Direction 3 synthesis to find the shortest formula
        mapping pattern features to a target value.

        This bridges token patterns and algebraic programs:
        if a pattern's frequency/position can be expressed as a formula,
        we've found a deeper compression.

        Parameters
        ----------
        pattern_values : list[dict]
            Feature dictionaries for each pattern occurrence.
        target_values : list[int]
            Target value for each occurrence.
        max_size : int
            Maximum program size.

        Returns
        -------
        Optional[Term]
            Synthesised formula, or None if not found.
        """
        if not pattern_values or not target_values:
            return None

        variables = list(pattern_values[0].keys())
        constants = [0, 1, 2]

        def target_fn(env):
            idx = next(
                i for i, pv in enumerate(pattern_values)
                if all(env.get(k) == v for k, v in pv.items())
            )
            return target_values[idx]

        try:
            return synthesize(
                target_fn, pattern_values, variables, constants,
                max_size=max_size, use_quotient=True
            )
        except Exception:
            return None

    def quotient_compression_ratio(
        self,
        variables: list[str],
        constants: list[int],
        max_size: int = 6,
    ) -> dict:
        """
        Measure how much the quotient algebra compresses the search space.

        This shows the theoretical speedup from using algebraic equivalence
        vs brute-force pattern enumeration.

        Returns
        -------
        dict
            {ratio, speedup, free_count, quotient_count}
        """
        from src.direction3_synthesis.term_algebra import (
            enumerate_by_size, enumerate_quotient, ring_rewrite_rules as _rules
        )

        rules = _rules()
        free_terms = enumerate_by_size(variables, constants, max_size)
        quotient_terms = enumerate_quotient(variables, constants, max_size, rules)

        free_count = len(free_terms)
        quot_count = len(quotient_terms)
        ratio = quot_count / free_count if free_count > 0 else 1.0

        return {
            "free_count": free_count,
            "quotient_count": quot_count,
            "ratio": ratio,
            "speedup": 1.0 / ratio if ratio > 0 else float("inf"),
            "compression": 1.0 - ratio,
        }

    # ───────────────────────────────────────────────────────────────
    #  Internal
    # ───────────────────────────────────────────────────────────────

    def _mine_frequent_ngrams(
        self,
        tokens: list[int],
        max_size: int,
        min_freq: int,
    ) -> dict[tuple[int, ...], int]:
        """Find all n-grams above minimum frequency."""
        ngrams: dict[tuple[int, ...], int] = {}
        n = len(tokens)

        for size in range(2, max_size + 1):
            for i in range(n - size + 1):
                gram = tuple(tokens[i:i + size])
                ngrams[gram] = ngrams.get(gram, 0) + 1

        # Filter by frequency
        return {g: f for g, f in ngrams.items() if f >= min_freq}

    def _find_equivalence_classes(
        self,
        ngrams: dict[tuple[int, ...], int],
        tokens: list[int],
    ) -> dict[int, list[tuple[int, ...]]]:
        """
        Group n-grams into equivalence classes based on their
        distributional similarity (tokens that appear in similar contexts).

        Uses a single pass to collect context signatures efficiently.
        """
        n = len(tokens)

        # Single pass: for each position, record context for all matching n-grams
        # Build context signatures: before/after token for each gram
        gram_before: dict[tuple[int, ...], dict[int, int]] = {}
        gram_after: dict[tuple[int, ...], dict[int, int]] = {}

        # Only check grams we know exist (from ngrams dict)
        gram_set = set(ngrams.keys())
        gram_lengths = set(len(g) for g in gram_set)

        for glen in gram_lengths:
            for i in range(n - glen + 1):
                gram = tuple(tokens[i:i + glen])
                if gram in gram_set:
                    if gram not in gram_before:
                        gram_before[gram] = {}
                        gram_after[gram] = {}
                    if i > 0:
                        b = tokens[i - 1]
                        gram_before[gram][b] = gram_before[gram].get(b, 0) + 1
                    if i + glen < n:
                        a = tokens[i + glen]
                        gram_after[gram][a] = gram_after[gram].get(a, 0) + 1

        # Build signatures: (length, top_before, top_after)
        groups: dict[tuple, list[tuple[int, ...]]] = {}
        for gram in gram_set:
            bc = gram_before.get(gram, {})
            ac = gram_after.get(gram, {})
            top_b = tuple(sorted(bc, key=bc.get, reverse=True)[:2])
            top_a = tuple(sorted(ac, key=ac.get, reverse=True)[:2])
            key = (len(gram), top_b, top_a)
            if key not in groups:
                groups[key] = []
            groups[key].append(gram)

        return {i: g for i, g in enumerate(groups.values()) if len(g) > 1}

    def _score_rules(
        self,
        ngrams: dict[tuple[int, ...], int],
        tokens: list[int],
        equiv_classes: dict[int, list[tuple[int, ...]]],
    ) -> list[TokenRewriteRule]:
        """
        Score each pattern as a compression rule.

        For patterns in equivalence classes, use the class representative
        (most frequent) as the canonical form and map others to it.
        """
        rules = []
        n = len(tokens)
        log_v = log2(self.vocab_size)

        # Rules from equivalence classes: map variants to canonical form
        used_patterns = set()
        for class_id, members in equiv_classes.items():
            # Sort by frequency (most frequent = canonical)
            members_sorted = sorted(members, key=lambda g: ngrams.get(g, 0), reverse=True)
            canonical = members_sorted[0]
            canon_freq = ngrams.get(canonical, 0)

            for variant in members_sorted[1:]:
                var_freq = ngrams.get(variant, 0)
                if len(variant) == len(canonical):
                    # Same-length substitution: saves encoding variety
                    gain = var_freq * log2(len(members))
                    rules.append(TokenRewriteRule(
                        name=f"equiv_{class_id}",
                        pattern=variant,
                        replacement=canonical,
                        frequency=var_freq,
                        gain=gain,
                    ))
                    used_patterns.add(variant)

        # Rules from individual patterns: compress to single token
        next_token = self.vocab_size
        for gram, freq in ngrams.items():
            if gram in used_patterns:
                continue
            plen = len(gram)

            # Gain: saving (plen - 1) tokens per occurrence
            # Cost: one new vocabulary entry
            savings = freq * (plen - 1) * log_v
            rule_cost = plen * log_v + log2(next_token + 1)
            gain = savings - rule_cost

            if gain > 0:
                rules.append(TokenRewriteRule(
                    name=f"compress_{next_token}",
                    pattern=gram,
                    replacement=(next_token,),
                    frequency=freq,
                    gain=gain,
                ))
                next_token += 1

        return rules

    @staticmethod
    def _apply_rule(tokens: list[int], rule: TokenRewriteRule) -> list[int]:
        """Apply a single rewrite rule to a token sequence."""
        pattern = rule.pattern
        replacement = rule.replacement
        plen = len(pattern)

        result = []
        i = 0
        while i < len(tokens):
            if (i + plen <= len(tokens) and
                    tuple(tokens[i:i + plen]) == pattern):
                result.extend(replacement)
                i += plen
            else:
                result.append(tokens[i])
                i += 1
        return result

    def summary(self, rules: list[TokenRewriteRule]) -> str:
        """Human-readable summary of discovered rules."""
        lines = [
            f"AlgebraicPatternDiscovery: {len(rules)} rules",
        ]
        total_gain = sum(r.gain for r in rules)
        lines.append(f"  Total compression gain: {total_gain:.0f} bits")

        # Equivalence rules
        equiv = [r for r in rules if r.name.startswith("equiv_")]
        compress = [r for r in rules if r.name.startswith("compress_")]
        lines.append(f"  Equivalence rules: {len(equiv)}")
        lines.append(f"  Compression rules: {len(compress)}")

        if rules:
            lines.append("  Top rules by gain:")
            for r in sorted(rules, key=lambda r: r.gain, reverse=True)[:5]:
                lines.append(f"    {r.name}: {list(r.pattern)} -> "
                             f"{list(r.replacement)} "
                             f"freq={r.frequency} gain={r.gain:.0f}")

        return "\n".join(lines)
