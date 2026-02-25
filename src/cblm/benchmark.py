"""
CBLM Benchmark — Phase 4: Scale + Evaluation.

Systematically compares the CBLM against baseline language models
at multiple corpus sizes.

Baselines:
  1. Uniform (random byte): 8.0 BPC
  2. Unigram: character frequency model
  3. Bigram: character-level bigram with Laplace smoothing
  4. Trigram: character-level trigram with interpolation
  5. 5-gram: character-level 5-gram with interpolation
  6. CBLM: full compression-based model (CTW + n-gram + patterns)

All models evaluated on bits-per-character (BPC) on held-out test data.

Usage
-----
    python -m src.cblm.benchmark          # full benchmark
    python -m src.cblm.benchmark --quick  # quick smoke test
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np

from src.cblm.corpus import load_corpus
from src.cblm.tokenizer import MDLTokenizer
from src.cblm.pattern_mine import PatternMiner
from src.cblm.predictor import SolomonoffPredictor
from src.cblm.dynamical_inference import DynamicalTokenModel


# ===================================================================
#  Character-Level Baselines
# ===================================================================

class UnigramBaseline:
    """Character-level unigram model."""

    def __init__(self):
        self._counts = np.zeros(256, dtype=np.float64)
        self._total = 0.0
        self.name = "Unigram"

    def train(self, text: str):
        for ch in text:
            b = ord(ch) & 0xFF
            self._counts[b] += 1
            self._total += 1

    def eval_bpc(self, text: str) -> float:
        if self._total == 0:
            return 8.0
        probs = (self._counts + 0.5) / (self._total + 128.0)
        total_bits = 0.0
        for ch in text:
            b = ord(ch) & 0xFF
            total_bits -= math.log2(max(probs[b], 1e-10))
        return total_bits / len(text) if text else 8.0


class NGramBaseline:
    """Character-level n-gram model with interpolated smoothing."""

    def __init__(self, n: int):
        self.n = n
        self.name = f"{n}-gram"
        # Counts for each order 1..n
        self._counts: list[dict[tuple, np.ndarray]] = [
            {} for _ in range(n)
        ]
        self._unigram = np.zeros(256, dtype=np.float64)
        self._total = 0.0
        # Interpolation weights: higher n gets more weight
        # lambda_k sums to 1
        self._lambdas = self._compute_lambdas(n)

    @staticmethod
    def _compute_lambdas(n: int) -> list[float]:
        """Compute interpolation weights for orders 0..n-1."""
        # Modified Jelinek-Mercer: exponentially increasing
        raw = [2.0 ** k for k in range(n)]
        total = sum(raw)
        return [r / total for r in raw]

    def train(self, text: str):
        data = [ord(ch) & 0xFF for ch in text]
        n = len(data)

        # Unigram
        for b in data:
            self._unigram[b] += 1
            self._total += 1

        # Higher orders
        for order in range(2, self.n + 1):
            counts = self._counts[order - 1]
            for i in range(n - order + 1):
                ctx = tuple(data[i:i + order - 1])
                if ctx not in counts:
                    counts[ctx] = np.zeros(256, dtype=np.float64)
                counts[ctx][data[i + order - 1]] += 1

    def eval_bpc(self, text: str) -> float:
        data = [ord(ch) & 0xFF for ch in text]
        n = len(data)
        if n == 0:
            return 8.0

        total_bits = 0.0
        for i in range(n):
            p = self._predict(data, i)
            total_bits -= math.log2(max(p, 1e-10))

        return total_bits / n

    def _predict(self, data: list[int], pos: int) -> float:
        """Predict P(data[pos] | context) using interpolation."""
        target = data[pos]

        # Order 0: uniform
        prob = 0.0

        # Order 1: unigram
        if self._total > 0:
            p1 = (self._unigram[target] + 0.5) / (self._total + 128.0)
        else:
            p1 = 1.0 / 256
        prob = self._lambdas[0] * p1

        # Higher orders
        for order in range(2, self.n + 1):
            if pos < order - 1:
                # Not enough context
                prob += self._lambdas[order - 1] * p1  # back off to unigram
                continue

            ctx = tuple(data[pos - order + 1:pos])
            counts = self._counts[order - 1]
            if ctx in counts:
                c = counts[ctx]
                total = c.sum()
                if total > 0:
                    pk = (c[target] + 0.1) / (total + 25.6)
                    prob += self._lambdas[order - 1] * pk
                    continue

            # Back off to unigram
            prob += self._lambdas[order - 1] * p1

        return prob


class MarkovBaseline:
    """Fixed-order Markov model (no interpolation, Laplace smoothing)."""

    def __init__(self, order: int = 1):
        self.order = order
        self.name = f"Markov-{order}"
        self._counts: dict[tuple, np.ndarray] = {}
        self._totals: dict[tuple, float] = {}

    def train(self, text: str):
        data = [ord(ch) & 0xFF for ch in text]
        for i in range(len(data) - self.order):
            ctx = tuple(data[i:i + self.order])
            if ctx not in self._counts:
                self._counts[ctx] = np.zeros(256, dtype=np.float64)
                self._totals[ctx] = 0.0
            self._counts[ctx][data[i + self.order]] += 1
            self._totals[ctx] += 1

    def eval_bpc(self, text: str) -> float:
        data = [ord(ch) & 0xFF for ch in text]
        n = len(data)
        if n <= self.order:
            return 8.0

        total_bits = 0.0
        count = 0
        for i in range(self.order, n):
            ctx = tuple(data[i - self.order:i])
            if ctx in self._counts:
                c = self._counts[ctx]
                t = self._totals[ctx]
                p = (c[data[i]] + 1.0) / (t + 256.0)
            else:
                p = 1.0 / 256
            total_bits -= math.log2(max(p, 1e-10))
            count += 1

        return total_bits / count if count > 0 else 8.0


# ===================================================================
#  Benchmark Result
# ===================================================================

@dataclass
class BenchmarkResult:
    """Result for a single model at a single corpus size."""
    model_name: str
    corpus_size: int     # chars
    train_size: int      # chars (90%)
    test_size: int       # chars (10%)
    bpc: float           # bits per character
    perplexity: float    # 2^BPC
    train_time: float    # seconds
    eval_time: float     # seconds
    n_params: str        # human-readable parameter count


@dataclass
class BenchmarkSuite:
    """Full benchmark results across models and sizes."""
    results: list[BenchmarkResult] = field(default_factory=list)
    corpus_name: str = ""

    def add(self, r: BenchmarkResult):
        self.results.append(r)

    def table(self) -> str:
        """Format results as a table."""
        lines = []
        lines.append(f"Benchmark: {self.corpus_name}")
        lines.append("")

        header = (f"{'Model':<18} {'Size':>8} {'Train':>8} {'Test':>6} "
                  f"{'BPC':>7} {'PPL':>7} {'Train(s)':>9} {'Eval(s)':>8} "
                  f"{'Params':>12}")
        lines.append(header)
        lines.append("-" * len(header))

        # Group by corpus size
        sizes = sorted(set(r.corpus_size for r in self.results))
        for size in sizes:
            size_results = [r for r in self.results if r.corpus_size == size]
            size_results.sort(key=lambda r: r.bpc)
            for r in size_results:
                lines.append(
                    f"{r.model_name:<18} {r.corpus_size:>8} "
                    f"{r.train_size:>8} {r.test_size:>6} "
                    f"{r.bpc:>7.3f} {r.perplexity:>7.1f} "
                    f"{r.train_time:>9.2f} {r.eval_time:>8.2f} "
                    f"{r.n_params:>12}"
                )
            lines.append("")

        return "\n".join(lines)

    def scaling_table(self) -> str:
        """Show how each model's BPC changes with corpus size."""
        lines = []
        lines.append("Scaling: BPC by corpus size")
        lines.append("")

        sizes = sorted(set(r.corpus_size for r in self.results))
        models = sorted(set(r.model_name for r in self.results))

        header = f"{'Model':<18}" + "".join(f" {s//1000:>5}K" for s in sizes)
        lines.append(header)
        lines.append("-" * len(header))

        for model in models:
            row = f"{model:<18}"
            for size in sizes:
                match = [r for r in self.results
                         if r.model_name == model and r.corpus_size == size]
                if match:
                    row += f" {match[0].bpc:>6.3f}"
                else:
                    row += "      -"
            lines.append(row)

        return "\n".join(lines)


# ===================================================================
#  CBLM Evaluator
# ===================================================================

def eval_cblm(
    train_text: str,
    test_text: str,
    vocab_size: int = 1000,
    ctw_depth: int = 8,
    ngrams: list[int] = None,
    verbose: int = 0,
) -> tuple[float, float, float, str]:
    """
    Train and evaluate CBLM. Returns (bpc, train_time, eval_time, params).
    """
    if ngrams is None:
        ngrams = [2, 3, 4]

    t0 = time.time()

    # Tokenizer
    tokenizer = MDLTokenizer(vocab_size=vocab_size, verbose=0)
    tokenizer.train(train_text)
    train_tokens = tokenizer.encode(train_text)
    test_tokens = tokenizer.encode(test_text)
    alpha = tokenizer.vocab_size

    # Pattern mining
    miner = PatternMiner(
        min_length=2, max_length=10,
        min_frequency=5, max_patterns=2000,
    )
    library = miner.mine(train_tokens, alphabet_size=alpha, verbose=0)

    # Build predictor
    predictor = SolomonoffPredictor(alphabet_size=alpha)
    predictor.add_ctw(depth=ctw_depth)
    for n in ngrams:
        predictor.add_ngram(n=n)
    predictor.add_patterns(library)
    predictor.train(train_tokens, verbose=0)

    train_time = time.time() - t0

    # Evaluate
    t0 = time.time()
    eval_pred = SolomonoffPredictor(alphabet_size=alpha)
    eval_pred.add_ctw(depth=ctw_depth)
    for n in ngrams:
        eval_pred.add_ngram(n=n)
    eval_pred.add_patterns(library)
    eval_pred.train(train_tokens, verbose=0)

    total_bits = 0.0
    for tok in test_tokens:
        probs = eval_pred.predict()
        p = max(probs[tok] if tok < len(probs) else 1e-10, 1e-10)
        total_bits -= np.log2(p)
        eval_pred.update(tok)

    bpc = total_bits / len(test_text) if test_text else 8.0
    eval_time = time.time() - t0

    ng_str = "+".join(str(n) for n in ngrams)
    n_params = (f"V={alpha}, P={library.n_patterns}, "
                f"CTW-d{ctw_depth}, {ng_str}g")

    return bpc, train_time, eval_time, n_params


# ===================================================================
#  Run Benchmark
# ===================================================================

def run_benchmark(
    corpus_path: str,
    corpus_name: str = "Alice in Wonderland",
    sizes: list[int] = None,
    quick: bool = False,
    verbose: int = 1,
) -> BenchmarkSuite:
    """
    Run full benchmark at multiple corpus sizes.

    Parameters
    ----------
    corpus_path : str
        Path to corpus text file.
    corpus_name : str
        Name for display.
    sizes : list[int]
        Corpus sizes to test. Default: [10K, 30K, 60K, 100K, 150K].
    quick : bool
        If True, only test smallest size with fewer models.
    verbose : int
        Verbosity level.

    Returns
    -------
    BenchmarkSuite
    """
    if sizes is None:
        if quick:
            sizes = [10000]
        else:
            sizes = [10000, 30000, 60000, 100000, 150000]

    suite = BenchmarkSuite(corpus_name=corpus_name)

    for size in sizes:
        if verbose >= 1:
            print(f"\n{'='*60}")
            print(f"  Corpus size: {size:,} characters")
            print(f"{'='*60}")

        # Load corpus at this size
        corpus = load_corpus(corpus_path, name=corpus_name, max_chars=size)
        train_text = corpus.train
        test_text = corpus.test

        if verbose >= 1:
            print(f"  Train: {len(train_text):,} chars, "
                  f"Test: {len(test_text):,} chars")

        # --- Baselines ---

        # 1. Unigram
        if verbose >= 1:
            print(f"  Running Unigram...")
        t0 = time.time()
        uni = UnigramBaseline()
        uni.train(train_text)
        t_train = time.time() - t0
        t0 = time.time()
        bpc = uni.eval_bpc(test_text)
        t_eval = time.time() - t0
        suite.add(BenchmarkResult(
            "Unigram", size, len(train_text), len(test_text),
            bpc, 2 ** bpc, t_train, t_eval, "256 counts",
        ))
        if verbose >= 1:
            print(f"    BPC: {bpc:.3f}")

        # 2. Bigram (character)
        if verbose >= 1:
            print(f"  Running Bigram...")
        t0 = time.time()
        bi = NGramBaseline(2)
        bi.train(train_text)
        t_train = time.time() - t0
        t0 = time.time()
        bpc = bi.eval_bpc(test_text)
        t_eval = time.time() - t0
        suite.add(BenchmarkResult(
            "Bigram", size, len(train_text), len(test_text),
            bpc, 2 ** bpc, t_train, t_eval, "65K counts",
        ))
        if verbose >= 1:
            print(f"    BPC: {bpc:.3f}")

        # 3. Trigram (character)
        if verbose >= 1:
            print(f"  Running Trigram...")
        t0 = time.time()
        tri = NGramBaseline(3)
        tri.train(train_text)
        t_train = time.time() - t0
        t0 = time.time()
        bpc = tri.eval_bpc(test_text)
        t_eval = time.time() - t0
        suite.add(BenchmarkResult(
            "Trigram", size, len(train_text), len(test_text),
            bpc, 2 ** bpc, t_train, t_eval, "16M counts",
        ))
        if verbose >= 1:
            print(f"    BPC: {bpc:.3f}")

        if not quick:
            # 4. 5-gram (character)
            if verbose >= 1:
                print(f"  Running 5-gram...")
            t0 = time.time()
            fg = NGramBaseline(5)
            fg.train(train_text)
            t_train = time.time() - t0
            t0 = time.time()
            bpc = fg.eval_bpc(test_text)
            t_eval = time.time() - t0
            suite.add(BenchmarkResult(
                "5-gram", size, len(train_text), len(test_text),
                bpc, 2 ** bpc, t_train, t_eval, "sparse",
            ))
            if verbose >= 1:
                print(f"    BPC: {bpc:.3f}")

            # 5. Markov-2 (fixed order, Laplace)
            if verbose >= 1:
                print(f"  Running Markov-2...")
            t0 = time.time()
            mk = MarkovBaseline(order=2)
            mk.train(train_text)
            t_train = time.time() - t0
            t0 = time.time()
            bpc = mk.eval_bpc(test_text)
            t_eval = time.time() - t0
            suite.add(BenchmarkResult(
                "Markov-2", size, len(train_text), len(test_text),
                bpc, 2 ** bpc, t_train, t_eval, "65K counts",
            ))
            if verbose >= 1:
                print(f"    BPC: {bpc:.3f}")

        # 6. CBLM (optimized: V=1000, CTW-8, 2+3+4-gram)
        if verbose >= 1:
            print(f"  Running CBLM...")
        bpc, t_train, t_eval, params = eval_cblm(
            train_text, test_text,
            vocab_size=min(1000, max(280, len(train_text) // 30)),
            ctw_depth=8,
            ngrams=[2, 3, 4],
            verbose=0,
        )
        suite.add(BenchmarkResult(
            "CBLM", size, len(train_text), len(test_text),
            bpc, 2 ** bpc, t_train, t_eval, params,
        ))
        if verbose >= 1:
            print(f"    BPC: {bpc:.3f}")

    return suite


def run_scaling_analysis(
    corpus_path: str,
    verbose: int = 1,
) -> BenchmarkSuite:
    """
    Run scaling analysis: how does CBLM performance change with data?

    Tests CBLM-only at many sizes to see the learning curve.
    """
    sizes = [5000, 10000, 20000, 30000, 50000, 75000, 100000, 150000]
    suite = BenchmarkSuite(corpus_name="Alice — CBLM scaling")

    if verbose >= 1:
        print("\nCBLM Scaling Analysis")
        print("=" * 50)

    for size in sizes:
        corpus = load_corpus(corpus_path, max_chars=size)
        bpc, t_train, t_eval, params = eval_cblm(
            corpus.train, corpus.test,
            vocab_size=min(1000, max(280, len(corpus.train) // 30)),
            ctw_depth=8,
            ngrams=[2, 3, 4],
        )
        suite.add(BenchmarkResult(
            "CBLM", size, len(corpus.train), len(corpus.test),
            bpc, 2 ** bpc, t_train, t_eval, params,
        ))
        if verbose >= 1:
            print(f"  {size//1000:>4}K chars: BPC={bpc:.3f}  "
                  f"PPL={2**bpc:.1f}  train={t_train:.1f}s")

    return suite


# ===================================================================
#  Main
# ===================================================================

def main():
    quick = "--quick" in sys.argv

    data_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        "data", "alice.txt"
    )
    if not os.path.exists(data_path):
        print(f"ERROR: Corpus not found at {data_path}")
        sys.exit(1)

    print()
    print("=" * 60)
    print("  CBLM Benchmark — Phase 4: Scale + Evaluation")
    print("=" * 60)

    if quick:
        print("  (Quick mode: reduced sizes)")
        suite = run_benchmark(data_path, quick=True)
    else:
        suite = run_benchmark(data_path)

    print()
    print(suite.table())
    print()
    print(suite.scaling_table())

    if not quick:
        # Also run CBLM-only scaling analysis
        scaling = run_scaling_analysis(data_path)
        print()
        print("CBLM Learning Curve:")
        print("-" * 50)
        for r in scaling.results:
            print(f"  {r.corpus_size//1000:>4}K: BPC={r.bpc:.3f}  "
                  f"PPL={r.perplexity:.1f}  "
                  f"train={r.train_time:.1f}s")

    # Summary
    print()
    print("=" * 60)
    best_cblm = min(
        (r for r in suite.results if r.model_name == "CBLM"),
        key=lambda r: r.bpc
    )
    best_baseline = min(
        (r for r in suite.results if r.model_name != "CBLM"),
        key=lambda r: r.bpc
    )
    print(f"  Best CBLM:     {best_cblm.bpc:.3f} BPC at "
          f"{best_cblm.corpus_size//1000}K chars")
    print(f"  Best baseline: {best_baseline.bpc:.3f} BPC "
          f"({best_baseline.model_name} at "
          f"{best_baseline.corpus_size//1000}K chars)")
    gap = best_baseline.bpc - best_cblm.bpc
    if gap > 0:
        print(f"  CBLM advantage: {gap:.3f} BPC ({gap/best_baseline.bpc*100:.1f}%)")
    else:
        print(f"  Baseline advantage: {-gap:.3f} BPC")
    print("=" * 60)


if __name__ == "__main__":
    main()
