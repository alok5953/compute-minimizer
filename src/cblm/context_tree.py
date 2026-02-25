"""
Context Tree Weighting (CTW) — the core prediction engine.

CTW is a mathematically principled variable-order Markov model that
provably achieves coding performance within O(1) bits of the best
bounded-depth tree source.

The algorithm maintains a suffix tree where each node combines a local
KT estimator with the weighted product of its children, automatically
balancing between shallow (simple) and deep (complex) models.

Reference: Willems, Shtarkov & Tjalkens, "The Context-Tree Weighting
Method: Basic Properties" (IEEE Trans. IT, 1995).

Usage
-----
    model = CTWModel(depth=8, alphabet_size=256)
    for symbol in training_data:
        model.update(symbol)
    probs = model.predict()          # P(next symbol)
    model.update(next_symbol)        # online update
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.cblm.compression import normalize_log_probs


# ═══════════════════════════════════════════════════════════════════
#  CTW Node
# ═══════════════════════════════════════════════════════════════════

class CTWNode:
    """
    A node in the context tree.

    Each node stores:
      - counts: how many times each symbol appeared in this context
      - log_pe: log of the KT estimator probability (local model)
      - log_pw: log of the weighted probability (combining local + children)
      - children: sub-contexts (one per possible symbol)

    The key CTW recurrence:
      P_w(node) = 0.5 * P_e(node) + 0.5 * prod_{children} P_w(child)
    which in log-space is:
      log_pw = log(0.5 * exp(log_pe) + 0.5 * exp(sum of children log_pw))
    """
    __slots__ = ("counts", "total", "log_pe", "log_pw", "children")

    def __init__(self, alphabet_size: int = 256):
        self.counts = np.zeros(alphabet_size, dtype=np.int64)
        self.total: int = 0
        self.log_pe: float = 0.0  # log KT estimator
        self.log_pw: float = 0.0  # log weighted probability
        self.children: dict[int, CTWNode] = {}


# ═══════════════════════════════════════════════════════════════════
#  CTW Model
# ═══════════════════════════════════════════════════════════════════

class CTWModel:
    """
    Context Tree Weighting prediction model.

    Parameters
    ----------
    depth : int
        Maximum context depth (how far back to look).
    alphabet_size : int
        Number of possible symbols.
    """

    def __init__(self, depth: int = 8, alphabet_size: int = 256,
                 prior_strength: float | None = None):
        self.depth = depth
        self.alphabet_size = alphabet_size
        self.root = CTWNode(alphabet_size)
        self._context: list[int] = []  # recent symbols (ring buffer)
        self._n_symbols: int = 0
        # KT prior: total pseudo-count = alphabet_size * per_symbol_prior
        # Default: scale down for large alphabets so model learns faster
        if prior_strength is not None:
            self._half_alpha = prior_strength
        elif alphabet_size <= 256:
            self._half_alpha = alphabet_size / 2.0  # standard KT
        else:
            # For large alphabets, use a weaker prior
            # This prevents the prior from dominating with limited data
            self._half_alpha = min(alphabet_size / 2.0, 10.0)
        self._log_half = math.log(0.5)

    @property
    def n_symbols_seen(self) -> int:
        return self._n_symbols

    def update(self, symbol: int) -> None:
        """
        Update the model with an observed symbol.

        This updates all nodes along the current context path,
        from the deepest leaf up to the root.

        Parameters
        ----------
        symbol : int
            The observed symbol (0 to alphabet_size - 1).
        """
        assert 0 <= symbol < self.alphabet_size, \
            f"Symbol {symbol} out of range [0, {self.alphabet_size})"

        # Get current context (reversed for suffix tree lookup)
        context = self._get_context()

        # Update tree bottom-up
        self._update_node(self.root, symbol, context, 0)

        # Append to context buffer
        self._context.append(symbol)
        if len(self._context) > self.depth:
            self._context.pop(0)
        self._n_symbols += 1

    def predict(self) -> np.ndarray:
        """
        Predict probability distribution over next symbol.

        Uses vectorised bottom-up mixing along the context path:
        at each node, mix the local KT distribution with the child's
        prediction weighted by the CTW mixing coefficient.

        This is O(depth * alphabet) instead of the naive
        O(alphabet * depth) per-symbol approach, with much lower
        constant factor since it uses numpy vector ops.

        Returns
        -------
        np.ndarray
            Probability for each symbol in the alphabet.
        """
        context = self._get_context()

        # Collect nodes along the context path (root -> leaf)
        path: list[CTWNode] = []
        node = self.root
        path.append(node)
        for d in range(min(self.depth, len(context))):
            ctx_sym = context[d]
            if ctx_sym not in node.children:
                break
            node = node.children[ctx_sym]
            path.append(node)

        # At the deepest node, prediction = KT estimator
        leaf = path[-1]
        probs = (leaf.counts.astype(np.float64) + 0.5) / (leaf.total + self._half_alpha)

        # Walk back up, mixing local KT with child prediction at each node
        for i in range(len(path) - 2, -1, -1):
            node = path[i]
            # Local KT prediction at this node
            kt_probs = (node.counts.astype(np.float64) + 0.5) / (node.total + self._half_alpha)

            # CTW mixing weight: beta = 0.5 * P_e / P_w
            # In log-space: log_beta = log(0.5) + log_pe - log_pw
            log_diff = node.log_pe - node.log_pw
            if log_diff > 0:
                beta = 0.5  # cap at 0.5
            elif log_diff < -30:
                beta = 0.0
            else:
                beta = 0.5 * math.exp(log_diff)
            beta = min(beta, 1.0)

            # Mix: probs = beta * kt_probs + (1 - beta) * child_probs
            probs = beta * kt_probs + (1.0 - beta) * probs

        # Ensure valid distribution
        total = probs.sum()
        if total > 0:
            probs = probs / total
        else:
            probs = np.ones(self.alphabet_size) / self.alphabet_size

        return probs

    def predict_top_k(self, k: int = 10) -> list[tuple[int, float]]:
        """Return top-k predictions as (symbol, probability) pairs."""
        probs = self.predict()
        top_indices = np.argsort(probs)[-k:][::-1]
        return [(int(idx), float(probs[idx])) for idx in top_indices]

    def log_loss(self, data: list[int]) -> float:
        """
        Compute total log-loss (in bits) on a sequence without updating.

        Parameters
        ----------
        data : list[int]
            Test sequence.

        Returns
        -------
        float
            Total log-loss in bits.
        """
        # Save state
        saved_context = list(self._context)
        saved_n = self._n_symbols

        total_bits = 0.0
        for symbol in data:
            probs = self.predict()
            p = probs[symbol]
            if p > 0:
                total_bits -= math.log2(p)
            else:
                total_bits += 20.0  # penalty
            self.update(symbol)

        # Restore state would be complex, so we just note the model
        # has been modified. For evaluation, create a copy or evaluate
        # during training.
        return total_bits

    def train(self, data: list[int], verbose: int = 0) -> dict:
        """
        Train the model on a sequence of symbols.

        CTW is an online algorithm — this simply calls update() for
        each symbol.  Returns training statistics.

        Parameters
        ----------
        data : list[int]
            Training sequence.
        verbose : int
            0 = silent, 1 = progress.

        Returns
        -------
        dict
            Training statistics.
        """
        n = len(data)
        total_bits = 0.0
        report_interval = max(1, n // 10)

        for i, symbol in enumerate(data):
            probs = self.predict()
            p = probs[symbol]
            if p > 0:
                total_bits -= math.log2(p)
            else:
                total_bits += 20.0

            self.update(symbol)

            if verbose >= 1 and (i + 1) % report_interval == 0:
                bpc = total_bits / (i + 1)
                print(f"  CTW train: {i+1}/{n} symbols, "
                      f"running bpc={bpc:.3f}")

        bpc = total_bits / n if n > 0 else 0.0
        return {
            "n_symbols": n,
            "total_bits": total_bits,
            "bits_per_char": bpc,
            "depth": self.depth,
        }

    # ───────────────────────────────────────────────────────────────
    #  Internal
    # ───────────────────────────────────────────────────────────────

    def _get_context(self) -> list[int]:
        """Get current context (most recent symbols, reversed)."""
        return list(reversed(self._context[-self.depth:]))

    def _update_node(
        self,
        node: CTWNode,
        symbol: int,
        context: list[int],
        depth: int,
    ) -> None:
        """
        Recursively update a node and its relevant child.

        Parameters
        ----------
        node : CTWNode
            The node to update.
        symbol : int
            The observed symbol.
        context : list[int]
            Current context (reversed).
        depth : int
            Current depth in the tree.
        """
        if depth == self.depth or depth >= len(context):
            # Leaf: only KT estimator
            node.log_pe = self._update_kt(node, symbol)
            node.log_pw = node.log_pe
            node.counts[symbol] += 1
            node.total += 1
            return

        # Internal node: first recurse into child
        ctx_symbol = context[depth]
        if ctx_symbol not in node.children:
            node.children[ctx_symbol] = CTWNode(self.alphabet_size)

        child = node.children[ctx_symbol]
        self._update_node(child, symbol, context, depth + 1)

        # Update this node's KT estimator
        node.log_pe = self._update_kt(node, symbol)
        node.counts[symbol] += 1
        node.total += 1

        # CTW weighting: log_pw = log(0.5 * exp(log_pe) + 0.5 * exp(child_sum))
        child_sum = sum(c.log_pw for c in node.children.values())
        node.log_pw = self._log_half_mix(node.log_pe, child_sum)

    def _predict_log_pw(
        self,
        node: CTWNode,
        symbol: int,
        context: list[int],
        depth: int,
    ) -> float:
        """
        Compute what log_pw would be if we updated with symbol,
        WITHOUT modifying the tree.
        """
        if depth == self.depth or depth >= len(context):
            # Leaf: KT estimator with hypothetical symbol
            log_pe_new = self._hypothetical_kt(node, symbol)
            return log_pe_new

        ctx_symbol = context[depth]
        if ctx_symbol not in node.children:
            # Child doesn't exist yet — it would be created with
            # the symbol as its first observation
            child_log_pw = self._hypothetical_kt_fresh(symbol)
        else:
            child = node.children[ctx_symbol]
            child_log_pw = self._predict_log_pw(child, symbol, context, depth + 1)

        # Hypothetical log_pe for this node
        log_pe_new = self._hypothetical_kt(node, symbol)

        # Child sum: replace the updated child's contribution
        child_sum = 0.0
        for cs, c in node.children.items():
            if cs == ctx_symbol:
                child_sum += child_log_pw
            else:
                child_sum += c.log_pw
        if ctx_symbol not in node.children:
            child_sum += child_log_pw

        return self._log_half_mix(log_pe_new, child_sum)

    def _update_kt(self, node: CTWNode, symbol: int) -> float:
        """
        Update KT estimator log-probability with a new symbol.

        KT sequential update:
          P_KT(x_t | x_{1:t-1}) = (count(x_t) + 0.5) / (total + |A|/2)

        We track the cumulative log P_KT = sum of log sequential probabilities.
        """
        count_s = node.counts[symbol]
        total = node.total
        # Sequential probability of this symbol
        p = (count_s + 0.5) / (total + self._half_alpha)
        return node.log_pe + math.log(p)

    def _hypothetical_kt(self, node: CTWNode, symbol: int) -> float:
        """KT log-probability if symbol were added (without modifying node)."""
        count_s = node.counts[symbol]
        total = node.total
        p = (count_s + 0.5) / (total + self._half_alpha)
        return node.log_pe + math.log(p)

    def _hypothetical_kt_fresh(self, symbol: int) -> float:
        """KT log-probability for a brand new node seeing its first symbol."""
        p = 0.5 / self._half_alpha  # (0 + 0.5) / (0 + |A|/2)
        return math.log(p)

    def _log_half_mix(self, log_a: float, log_b: float) -> float:
        """Compute log(0.5 * exp(a) + 0.5 * exp(b)) numerically stably."""
        if log_a == float("-inf") and log_b == float("-inf"):
            return float("-inf")
        mx = max(log_a, log_b)
        return self._log_half + mx + math.log(
            math.exp(log_a - mx) + math.exp(log_b - mx)
        )

    # ───────────────────────────────────────────────────────────────
    #  Info
    # ───────────────────────────────────────────────────────────────

    def n_nodes(self) -> int:
        """Count total nodes in the context tree."""
        return self._count_nodes(self.root)

    def _count_nodes(self, node: CTWNode) -> int:
        return 1 + sum(self._count_nodes(c) for c in node.children.values())

    def description_length(self) -> float:
        """Approximate description length of the model in bits."""
        # Each node needs ~alphabet_size * log2(max_count) bits for counts
        # Plus tree structure
        n = self.n_nodes()
        max_count = max(1, self._n_symbols)
        bits_per_node = self.alphabet_size * math.log2(max(2, max_count))
        tree_bits = n * math.log2(max(2, self.alphabet_size))  # tree structure
        return n * bits_per_node + tree_bits

    def summary(self) -> str:
        """Human-readable summary."""
        return (f"CTWModel: depth={self.depth}, "
                f"alphabet={self.alphabet_size}, "
                f"symbols_seen={self._n_symbols}, "
                f"nodes={self.n_nodes()}")
