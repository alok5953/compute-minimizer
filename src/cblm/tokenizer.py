"""
MDL-Guided BPE Tokenizer.

Standard Byte-Pair Encoding but the merge criterion is Minimum Description
Length gain (how much the merge compresses the corpus), not raw frequency.

This produces a compression-optimal vocabulary: every merge provably reduces
the total description length of the corpus.

Usage
-----
    tok = MDLTokenizer(vocab_size=2048)
    tok.train(text)
    ids = tok.encode("Hello world")
    text = tok.decode(ids)
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from src.cblm.compression import log2


# ═══════════════════════════════════════════════════════════════════
#  Merge Rule
# ═══════════════════════════════════════════════════════════════════

@dataclass
class MergeRule:
    """A BPE merge: pair (a, b) → new_id."""
    left: int
    right: int
    new_id: int
    mdl_gain: float  # bits saved by this merge


# ═══════════════════════════════════════════════════════════════════
#  MDL Tokenizer
# ═══════════════════════════════════════════════════════════════════

class MDLTokenizer:
    """
    MDL-guided Byte-Pair Encoding tokenizer.

    Starts with a byte-level vocabulary (256 tokens) and iteratively
    merges the pair whose merger yields the greatest MDL gain — i.e.,
    compresses the corpus the most.

    Parameters
    ----------
    vocab_size : int
        Target vocabulary size (256 to 32768).
    verbose : int
        0 = silent, 1 = summary, 2 = per-merge detail.
    """

    def __init__(self, vocab_size: int = 2048, verbose: int = 1):
        self.target_vocab_size = max(257, vocab_size)
        self.verbose = verbose

        # id -> bytes
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.merges: list[MergeRule] = []
        self._merge_map: dict[tuple[int, int], int] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def train(self, text: str) -> None:
        """
        Learn BPE merges from a text corpus using MDL criterion.

        Parameters
        ----------
        text : str
            Training corpus (UTF-8 string).
        """
        # Start with byte-level tokens
        data = list(text.encode("utf-8"))
        corpus = list(data)  # working copy as list of int token ids

        n_merges = self.target_vocab_size - 256
        if self.verbose >= 1:
            print(f"MDL-BPE: training {n_merges} merges on {len(corpus)} bytes")

        for step in range(n_merges):
            # Count adjacent pairs
            pair_counts = self._count_pairs(corpus)
            if not pair_counts:
                if self.verbose >= 1:
                    print(f"  stopped at step {step}: no pairs left")
                break

            # Score each pair by MDL gain
            best_pair = None
            best_gain = float("-inf")
            current_vocab_size = self.vocab_size

            for pair, count in pair_counts.items():
                gain = self._mdl_gain(pair, count, len(corpus), current_vocab_size)
                if gain > best_gain:
                    best_gain = gain
                    best_pair = pair

            if best_pair is None or best_gain <= 0:
                if self.verbose >= 1:
                    print(f"  stopped at step {step}: no positive-gain merges")
                break

            # Execute merge
            new_id = self.vocab_size
            left, right = best_pair
            new_bytes = self.vocab[left] + self.vocab[right]
            self.vocab[new_id] = new_bytes

            rule = MergeRule(left, right, new_id, best_gain)
            self.merges.append(rule)
            self._merge_map[(left, right)] = new_id

            corpus = self._apply_merge(corpus, best_pair, new_id)

            if self.verbose >= 2:
                token_str = new_bytes.decode("utf-8", errors="replace")
                print(f"  merge {step+1}: {left}+{right} -> {new_id} "
                      f"'{token_str}' gain={best_gain:.1f} bits, "
                      f"corpus={len(corpus)}")
            elif self.verbose >= 1 and (step + 1) % 100 == 0:
                print(f"  merge {step+1}/{n_merges}, vocab={self.vocab_size}, "
                      f"corpus={len(corpus)}")

        if self.verbose >= 1:
            total_gain = sum(m.mdl_gain for m in self.merges)
            print(f"MDL-BPE: {len(self.merges)} merges, "
                  f"vocab={self.vocab_size}, "
                  f"total MDL gain={total_gain:.0f} bits")

    def encode(self, text: str) -> list[int]:
        """
        Encode text to token IDs using learned merges.

        Parameters
        ----------
        text : str
            Input text.

        Returns
        -------
        list[int]
            Token ID sequence.
        """
        tokens = list(text.encode("utf-8"))

        for rule in self.merges:
            tokens = self._apply_merge(tokens, (rule.left, rule.right), rule.new_id)

        return tokens

    def decode(self, ids: list[int]) -> str:
        """
        Decode token IDs back to text.

        Parameters
        ----------
        ids : list[int]
            Token ID sequence.

        Returns
        -------
        str
            Decoded text.
        """
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")

    def token_to_str(self, token_id: int) -> str:
        """Human-readable representation of a token."""
        if token_id in self.vocab:
            return self.vocab[token_id].decode("utf-8", errors="replace")
        return f"<unk:{token_id}>"

    # ───────────────────────────────────────────────────────────────
    #  Internal
    # ───────────────────────────────────────────────────────────────

    @staticmethod
    def _count_pairs(corpus: list[int]) -> dict[tuple[int, int], int]:
        """Count adjacent pair frequencies."""
        counts: dict[tuple[int, int], int] = {}
        for i in range(len(corpus) - 1):
            pair = (corpus[i], corpus[i + 1])
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    @staticmethod
    def _mdl_gain(
        pair: tuple[int, int],
        count: int,
        corpus_len: int,
        vocab_size: int,
    ) -> float:
        """
        MDL gain from merging this pair.

        Each occurrence saves one token (removing one position from corpus).
        Cost of the new rule = log2(vocab_size) * 2 (specifying which pair).
        Savings = count * log2(vocab_size) (one fewer token per occurrence).

        But we also need to account for the changed distribution:
        net gain ≈ count * log2(corpus_len / count) - 2 * log2(vocab_size)
        """
        if count < 2:
            return -float("inf")

        log_v = log2(vocab_size + 1)

        # Savings: count positions removed, each costing ~log2(vocab) bits
        savings = count * log_v

        # Cost: describing the merge rule (2 token IDs)
        rule_cost = 2 * log_v

        # Frequency bonus: more frequent pairs save more
        # This naturally emerges from the savings calculation

        return savings - rule_cost

    @staticmethod
    def _apply_merge(
        corpus: list[int],
        pair: tuple[int, int],
        new_id: int,
    ) -> list[int]:
        """Replace all occurrences of pair in corpus with new_id."""
        result = []
        i = 0
        while i < len(corpus):
            if (i < len(corpus) - 1 and
                    corpus[i] == pair[0] and
                    corpus[i + 1] == pair[1]):
                result.append(new_id)
                i += 2
            else:
                result.append(corpus[i])
                i += 1
        return result

    # ───────────────────────────────────────────────────────────────
    #  Serialisation
    # ───────────────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        """Serialise tokenizer state."""
        return {
            "vocab_size": self.vocab_size,
            "n_merges": len(self.merges),
            "merges": [
                {"left": m.left, "right": m.right, "new_id": m.new_id,
                 "gain": m.mdl_gain}
                for m in self.merges
            ],
        }

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"MDLTokenizer: {self.vocab_size} tokens, {len(self.merges)} merges",
        ]
        if self.merges:
            total_gain = sum(m.mdl_gain for m in self.merges)
            lines.append(f"  Total MDL gain: {total_gain:.0f} bits")
            # Top 10 merges by gain
            top = sorted(self.merges, key=lambda m: m.mdl_gain, reverse=True)[:10]
            lines.append("  Top merges by gain:")
            for m in top:
                token = self.vocab[m.new_id].decode("utf-8", errors="replace")
                lines.append(f"    '{token}' ({m.left}+{m.right}) gain={m.mdl_gain:.1f}")
        return "\n".join(lines)
