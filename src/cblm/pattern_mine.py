"""
Hierarchical Pattern Mining for CBLM.

Discovers recurring patterns in token sequences, scored by how much they
compress the data (MDL gain, not just frequency).

Patterns are stored in a trie for efficient O(|pattern|) lookup during
prediction.

Architecture
------------
1. Build suffix array for O(n log n) pattern discovery
2. Score patterns by compression gain:
     gain(p) = freq(p) * len(p) - freq(p) * ceil(log2(|patterns|)) - len(p)
3. Store in PatternTrie for fast matching
4. Use for prediction: P(next | context) boosted by matching patterns
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from src.cblm.compression import log2


# ═══════════════════════════════════════════════════════════════════
#  Pattern
# ═══════════════════════════════════════════════════════════════════

@dataclass
class Pattern:
    """A discovered pattern with compression statistics."""
    tokens: tuple[int, ...]
    frequency: int
    compression_gain: float  # bits saved by using this pattern
    length: int = field(init=False)

    def __post_init__(self):
        self.length = len(self.tokens)

    def __hash__(self):
        return hash(self.tokens)

    def __eq__(self, other):
        return isinstance(other, Pattern) and self.tokens == other.tokens


# ═══════════════════════════════════════════════════════════════════
#  Pattern Trie
# ═══════════════════════════════════════════════════════════════════

class TrieNode:
    """Node in a pattern trie."""
    __slots__ = ("children", "pattern", "count")

    def __init__(self):
        self.children: dict[int, TrieNode] = {}
        self.pattern: Optional[Pattern] = None
        self.count: int = 0


class PatternTrie:
    """
    Trie storing patterns for O(|pattern|) lookup.

    Also supports prefix matching: given a sequence, find all patterns
    that match at the current position.
    """

    def __init__(self):
        self.root = TrieNode()
        self._n_patterns = 0

    @property
    def n_patterns(self) -> int:
        return self._n_patterns

    def insert(self, pattern: Pattern) -> None:
        """Insert a pattern into the trie."""
        node = self.root
        for token in pattern.tokens:
            if token not in node.children:
                node.children[token] = TrieNode()
            node = node.children[token]
            node.count += 1
        node.pattern = pattern
        self._n_patterns += 1

    def match_at(self, data: Sequence[int], pos: int) -> list[Pattern]:
        """
        Find all patterns that match starting at position pos.

        Returns patterns ordered by length (longest first).
        """
        matches = []
        node = self.root
        i = pos
        while i < len(data) and data[i] in node.children:
            node = node.children[data[i]]
            i += 1
            if node.pattern is not None:
                matches.append(node.pattern)
        return list(reversed(matches))  # longest first

    def longest_match(self, data: Sequence[int], pos: int) -> Optional[Pattern]:
        """Find the longest pattern matching at position pos."""
        matches = self.match_at(data, pos)
        return matches[0] if matches else None

    def continuation_probs(
        self,
        context: Sequence[int],
        alphabet_size: int,
    ) -> np.ndarray:
        """
        Given a context, compute pattern-based continuation probabilities.

        For each possible next symbol s, sum the compression gains of
        patterns that would match if s were appended.

        Returns unnormalised scores (caller should normalise).
        """
        scores = np.zeros(alphabet_size)

        # Walk the trie along the context suffix
        for start in range(max(0, len(context) - 20), len(context)):
            node = self.root
            for i in range(start, len(context)):
                if context[i] not in node.children:
                    break
                node = node.children[context[i]]
            else:
                # We consumed the whole suffix; look at children
                for s, child in node.children.items():
                    if s < alphabet_size and child.pattern is not None:
                        scores[s] += child.pattern.compression_gain

            # Also check immediate children for one-step continuation
            if node is not self.root:
                for s, child in node.children.items():
                    if s < alphabet_size:
                        scores[s] += child.count * 0.1  # small bonus for prefix match

        return scores


# ═══════════════════════════════════════════════════════════════════
#  Pattern Library
# ═══════════════════════════════════════════════════════════════════

@dataclass
class PatternLibrary:
    """
    Collection of discovered patterns with lookup trie.

    This is the output of PatternMiner and the input to prediction.
    """
    patterns: list[Pattern]
    trie: PatternTrie
    total_gain: float
    alphabet_size: int

    @property
    def n_patterns(self) -> int:
        return len(self.patterns)

    def top_patterns(self, k: int = 20) -> list[Pattern]:
        """Return top-k patterns by compression gain."""
        return sorted(self.patterns, key=lambda p: p.compression_gain, reverse=True)[:k]

    def predict(self, context: list[int]) -> np.ndarray:
        """Get pattern-based prediction for next symbol."""
        return self.trie.continuation_probs(context, self.alphabet_size)

    def summary(self) -> str:
        lines = [
            f"PatternLibrary: {self.n_patterns} patterns, "
            f"total_gain={self.total_gain:.0f} bits",
        ]
        top = self.top_patterns(10)
        if top:
            lines.append("  Top patterns by compression gain:")
            for p in top:
                lines.append(f"    {list(p.tokens)} freq={p.frequency} "
                             f"gain={p.compression_gain:.1f}")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════
#  Pattern Miner
# ═══════════════════════════════════════════════════════════════════

class PatternMiner:
    """
    Discover compression-optimal patterns in token sequences.

    Uses suffix-based analysis to find recurring substrings, scored
    by MDL gain.

    Parameters
    ----------
    min_length : int
        Minimum pattern length.
    max_length : int
        Maximum pattern length.
    min_frequency : int
        Minimum number of occurrences.
    max_patterns : int
        Maximum number of patterns to keep.
    """

    def __init__(
        self,
        min_length: int = 2,
        max_length: int = 32,
        min_frequency: int = 3,
        max_patterns: int = 10000,
    ):
        self.min_length = min_length
        self.max_length = max_length
        self.min_frequency = min_frequency
        self.max_patterns = max_patterns

    def mine(
        self,
        data: list[int],
        alphabet_size: int = 256,
        verbose: int = 0,
    ) -> PatternLibrary:
        """
        Mine patterns from a token sequence.

        Parameters
        ----------
        data : list[int]
            Token sequence.
        alphabet_size : int
            Alphabet size (for scoring).
        verbose : int
            Verbosity level.

        Returns
        -------
        PatternLibrary
            Discovered patterns with trie.
        """
        n = len(data)
        if verbose >= 1:
            print(f"PatternMiner: mining patterns in {n} tokens")

        # Phase 1: Count all substrings up to max_length
        # Using a hash-based approach (faster than suffix array for moderate sizes)
        candidates: dict[tuple[int, ...], int] = {}

        for length in range(self.min_length, self.max_length + 1):
            for i in range(n - length + 1):
                subseq = tuple(data[i:i + length])
                candidates[subseq] = candidates.get(subseq, 0) + 1

            # Prune: remove below min_frequency early
            if length % 4 == 0:
                candidates = {k: v for k, v in candidates.items()
                              if v >= self.min_frequency}

        if verbose >= 1:
            print(f"  Found {len(candidates)} candidate substrings")

        # Phase 2: Score by compression gain
        patterns = []
        for subseq, freq in candidates.items():
            if freq < self.min_frequency:
                continue
            gain = self._compression_gain(subseq, freq, n, alphabet_size)
            if gain > 0:
                patterns.append(Pattern(
                    tokens=subseq,
                    frequency=freq,
                    compression_gain=gain,
                ))

        # Phase 3: Sort by gain and keep top
        patterns.sort(key=lambda p: p.compression_gain, reverse=True)
        patterns = patterns[:self.max_patterns]

        if verbose >= 1:
            print(f"  Kept {len(patterns)} patterns with positive gain")

        # Phase 4: Build trie
        trie = PatternTrie()
        for p in patterns:
            trie.insert(p)

        total_gain = sum(p.compression_gain for p in patterns)

        if verbose >= 1:
            print(f"  Total compression gain: {total_gain:.0f} bits")

        return PatternLibrary(
            patterns=patterns,
            trie=trie,
            total_gain=total_gain,
            alphabet_size=alphabet_size,
        )

    @staticmethod
    def _compression_gain(
        pattern: tuple[int, ...],
        frequency: int,
        corpus_length: int,
        alphabet_size: int,
    ) -> float:
        """
        MDL gain from adding this pattern to the model.

        Without pattern: each occurrence encoded as len(pattern) individual tokens.
          Cost = frequency * len(pattern) * log2(alphabet_size)

        With pattern: store pattern once + pointer per occurrence.
          Cost = len(pattern) * log2(alphabet_size)           [dictionary entry]
               + frequency * ceil(log2(n_patterns_estimate))  [pointers]

        Gain = cost_without - cost_with
        """
        plen = len(pattern)
        log_alpha = log2(alphabet_size)

        # Cost without pattern
        cost_without = frequency * plen * log_alpha

        # Cost with pattern
        dict_cost = plen * log_alpha  # store the pattern itself
        # Estimate ~1000 patterns; pointer cost per occurrence
        pointer_cost = frequency * log2(1000)

        cost_with = dict_cost + pointer_cost

        return cost_without - cost_with
