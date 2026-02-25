"""
Multi-Corpus Training Pipeline for CBLM.

Orchestrates the full training process:
    1. Load multiple text files
    2. Train MDL-BPE tokenizer on a representative sample
    3. Tokenize full corpus
    4. Mine compression patterns
    5. Build and train Solomonoff ensemble predictor
    6. Build knowledge base index
    7. Save/load model checkpoints via pickle

Usage
-----
    # Train from scratch
    python -m src.cblm.train_pipeline

    # With custom config
    config = TrainingConfig(corpus_paths=["data/corpus/*.txt"], vocab_size=1000)
    pipeline = TrainingPipeline(config)
    model = pipeline.train(verbose=1)
    pipeline.save_checkpoint(model, "checkpoints/cblm_model.pkl")
"""

from __future__ import annotations

import glob
import math
import os
import pickle
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# Use Optional for type hints in dataclass
from typing import Optional as Opt

from src.cblm.corpus import _strip_gutenberg
from src.cblm.knowledge import KnowledgeBase
from src.cblm.tokenizer import MDLTokenizer
from src.cblm.pattern_mine import PatternMiner, PatternLibrary
from src.cblm.predictor import SolomonoffPredictor


# ===================================================================
#  Configuration
# ===================================================================

@dataclass
class TrainingConfig:
    """Configuration for a CBLM training run."""
    corpus_paths: list[str] = field(default_factory=list)
    corpus_dir: str = ""             # alternative: load all .txt from dir
    vocab_size: int = 1000
    ctw_depth: int = 8
    ngrams: list[int] = field(default_factory=lambda: [2, 3, 4])
    max_patterns: int = 2000
    tokenizer_sample_chars: int = 500_000
    pattern_sample_tokens: int = 200_000
    max_train_chars: int | None = None
    chunk_size: int = 512
    chunk_overlap: int = 128
    checkpoint_dir: str = "checkpoints"


# ===================================================================
#  Trained Model Container
# ===================================================================

@dataclass
class TrainedModel:
    """
    Complete trained model state — everything needed for inference.

    The predictor is NOT serialized (too large due to CTW tree).
    Instead we store the training tokens and rebuild the predictor
    on load (~6s for 200K tokens).
    """
    tokenizer: MDLTokenizer
    predictor: Optional[SolomonoffPredictor]  # None after deserialization
    library: PatternLibrary
    knowledge_base: KnowledgeBase
    config: TrainingConfig
    train_stats: dict
    train_tokens: list[int]   # stored for rebuilding predictor on load
    version: str = "0.3.0"

    def ensure_predictor(self, verbose: int = 0) -> SolomonoffPredictor:
        """Rebuild predictor from tokens if not already loaded."""
        if self.predictor is not None:
            return self.predictor
        if verbose >= 1:
            print("  Rebuilding predictor from tokens...")
        alpha = self.tokenizer.vocab_size
        predictor = SolomonoffPredictor(alphabet_size=alpha)
        predictor.add_ctw(depth=self.config.ctw_depth)
        for n in self.config.ngrams:
            predictor.add_ngram(n=n)
        predictor.add_patterns(self.library)
        predictor.train(self.train_tokens, verbose=0)
        self.predictor = predictor
        return predictor

    def __getstate__(self):
        """Exclude the large predictor from pickle serialization."""
        state = self.__dict__.copy()
        state['predictor'] = None  # don't serialize the CTW tree
        return state

    def summary(self) -> str:
        n_models = len(self.predictor.models) if self.predictor else "?"
        lines = [
            f"CBLM TrainedModel v{self.version}",
            f"  Vocab: {self.tokenizer.vocab_size} tokens (MDL-BPE)",
            f"  Models: {n_models} "
            f"(CTW-{self.config.ctw_depth} + "
            f"{'/'.join(str(n) for n in self.config.ngrams)}-gram + patterns)",
            f"  Patterns: {self.library.n_patterns}",
            f"  Knowledge: {self.knowledge_base.summary()}",
            f"  Train tokens: {len(self.train_tokens):,}",
            f"  Train BPC: {self.train_stats.get('best_bpc', '?'):.3f}",
        ]
        return "\n".join(lines)


# ===================================================================
#  Training Pipeline
# ===================================================================

class TrainingPipeline:
    """
    Multi-corpus training orchestrator.

    Handles the full pipeline from raw text files to a trained,
    serializable model checkpoint.
    """

    def __init__(self, config: TrainingConfig):
        self.config = config

    def train(self, verbose: int = 1) -> TrainedModel:
        """
        Run the full training pipeline.

        Returns a TrainedModel ready for inference and serialization.
        """
        t_total = time.time()

        # ── 1. Load corpus ──────────────────────────────────────
        if verbose >= 1:
            print("=" * 60)
            print("  CBLM Training Pipeline")
            print("=" * 60)
            print()

        corpus_text = self._load_all_corpus(verbose)
        if self.config.max_train_chars:
            corpus_text = corpus_text[:self.config.max_train_chars]

        if verbose >= 1:
            print(f"1. Loaded corpus: {len(corpus_text):,} chars")
            print()

        # ── 2. Train tokenizer on sample ────────────────────────
        if verbose >= 1:
            print("2. Training MDL-BPE tokenizer...")

        t0 = time.time()
        sample_size = min(self.config.tokenizer_sample_chars, len(corpus_text))
        sample = corpus_text[:sample_size]

        tokenizer = MDLTokenizer(vocab_size=self.config.vocab_size, verbose=0)
        tokenizer.train(sample)
        t_tok = time.time() - t0

        if verbose >= 1:
            print(f"   Vocab: {tokenizer.vocab_size} tokens, "
                  f"trained on {sample_size:,} chars ({t_tok:.1f}s)")

        # ── 3. Tokenize full corpus ─────────────────────────────
        if verbose >= 1:
            print("3. Tokenizing full corpus...")

        t0 = time.time()
        train_tokens = tokenizer.encode(corpus_text)
        alpha = tokenizer.vocab_size
        t_enc = time.time() - t0

        if verbose >= 1:
            ratio = len(train_tokens) / len(corpus_text)
            print(f"   {len(corpus_text):,} chars -> {len(train_tokens):,} tokens "
                  f"({ratio:.2f} tok/char, {t_enc:.1f}s)")

        # ── 4. Mine patterns ────────────────────────────────────
        if verbose >= 1:
            print("4. Mining compression patterns...")

        t0 = time.time()
        pattern_tokens = train_tokens[:self.config.pattern_sample_tokens]
        miner = PatternMiner(
            min_length=2, max_length=10,
            min_frequency=5, max_patterns=self.config.max_patterns,
        )
        library = miner.mine(pattern_tokens, alphabet_size=alpha, verbose=0)
        t_pat = time.time() - t0

        if verbose >= 1:
            print(f"   {library.n_patterns} patterns from "
                  f"{len(pattern_tokens):,} tokens ({t_pat:.1f}s)")

        # ── 5. Train predictor ──────────────────────────────────
        if verbose >= 1:
            print("5. Training Solomonoff ensemble...")

        t0 = time.time()
        predictor = SolomonoffPredictor(alphabet_size=alpha)
        predictor.add_ctw(depth=self.config.ctw_depth)
        for n in self.config.ngrams:
            predictor.add_ngram(n=n)
        predictor.add_patterns(library)

        stats = predictor.train(train_tokens, verbose=max(0, verbose - 1))
        t_train = time.time() - t0

        if verbose >= 1:
            print(f"   {len(predictor.models)} models, "
                  f"best BPC: {stats['best_bpc']:.3f} ({t_train:.1f}s)")
            print(f"   {predictor.summary()}")

        # ── 6. Build knowledge base ─────────────────────────────
        if verbose >= 1:
            print("6. Building knowledge base index...")

        t0 = time.time()
        kb = KnowledgeBase(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        # Index all loaded files individually for source tracking
        paths = self._resolve_paths()
        for path in paths:
            kb.add_file(path, strip_gutenberg=True)
        kb.build_index(verbose=0)
        t_kb = time.time() - t0

        if verbose >= 1:
            print(f"   {kb.summary()} ({t_kb:.1f}s)")

        # ── Done ────────────────────────────────────────────────
        t_total = time.time() - t_total
        if verbose >= 1:
            print()
            print(f"Training complete in {t_total:.1f}s")
            print("=" * 60)

        train_stats = {
            **stats,
            "corpus_chars": len(corpus_text),
            "corpus_tokens": len(train_tokens),
            "training_time": t_total,
        }

        return TrainedModel(
            tokenizer=tokenizer,
            predictor=predictor,
            library=library,
            knowledge_base=kb,
            config=self.config,
            train_stats=train_stats,
            train_tokens=train_tokens,
        )

    # ───────────────────────────────────────────────────────────
    #  Serialization
    # ───────────────────────────────────────────────────────────

    @staticmethod
    def save_checkpoint(model: TrainedModel, path: str) -> None:
        """Save trained model to disk via pickle."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load_checkpoint(path: str) -> TrainedModel:
        """Load trained model from pickle checkpoint."""
        with open(path, "rb") as f:
            return pickle.load(f)

    # ───────────────────────────────────────────────────────────
    #  Helpers
    # ───────────────────────────────────────────────────────────

    def _resolve_paths(self) -> list[str]:
        """Resolve all corpus paths (handles glob patterns)."""
        paths = []
        for p in self.config.corpus_paths:
            expanded = glob.glob(p)
            paths.extend(sorted(expanded))
        if self.config.corpus_dir:
            dir_paths = glob.glob(os.path.join(self.config.corpus_dir, "*.txt"))
            paths.extend(sorted(dir_paths))
        return paths

    def _load_all_corpus(self, verbose: int = 0) -> str:
        """Load and concatenate all corpus files."""
        paths = self._resolve_paths()
        if not paths:
            raise ValueError(
                "No corpus files found. Provide corpus_paths or corpus_dir."
            )

        texts = []
        for path in paths:
            name = os.path.basename(path)
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
            text = _strip_gutenberg(text)
            texts.append(text)
            if verbose >= 1:
                print(f"   Loaded {name}: {len(text):,} chars")

        return "\n\n".join(texts)


# ===================================================================
#  CLI Entry Point
# ===================================================================

def main():
    """Train CBLM on the full corpus and save checkpoint."""
    import argparse

    parser = argparse.ArgumentParser(description="Train CBLM model")
    parser.add_argument("--corpus-dir", default="data/corpus",
                        help="Directory containing .txt files")
    parser.add_argument("--extra", nargs="*", default=[],
                        help="Additional corpus files")
    parser.add_argument("--vocab-size", type=int, default=1000)
    parser.add_argument("--ctw-depth", type=int, default=8)
    parser.add_argument("--checkpoint", default="checkpoints/cblm_model.pkl",
                        help="Output checkpoint path")
    parser.add_argument("--max-chars", type=int, default=None,
                        help="Max training chars (for faster testing)")
    args = parser.parse_args()

    config = TrainingConfig(
        corpus_dir=args.corpus_dir,
        corpus_paths=args.extra,
        vocab_size=args.vocab_size,
        ctw_depth=args.ctw_depth,
        max_train_chars=args.max_chars,
    )

    # Also add the Q&A pairs if they exist
    qa_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        "data", "qa_pairs.txt"
    )
    if os.path.exists(qa_path):
        config.corpus_paths.append(qa_path)

    pipeline = TrainingPipeline(config)
    model = pipeline.train(verbose=1)

    print()
    print(f"Saving checkpoint to {args.checkpoint}...")
    pipeline.save_checkpoint(model, args.checkpoint)
    size_mb = os.path.getsize(args.checkpoint) / (1024 * 1024)
    print(f"Saved ({size_mb:.1f} MB)")
    print()
    print(model.summary())


if __name__ == "__main__":
    main()
