"""
CBLM — Compression-Based Language Model

A language model built on Solomonoff induction: the best predictor is the
best compressor.  No neural networks, no gradient descent — pure mathematics.

Architecture:
  1. MDL-guided BPE tokenizer (compression-optimal vocabulary)
  2. Hierarchical pattern mining (suffix-based, MDL-scored)
  3. Context Tree Weighting (provably optimal variable-order Markov)
  4. Solomonoff ensemble (Bayesian model averaging by description length)
  5. Text generation (greedy / temperature / top-k / nucleus / beam)
  6. Algebraic pattern discovery (Dir 3 quotient algebras)
  7. Categorical complexity scoring (Dir 1 K_C)
  8. Dynamical token inference (Dir 5 CAVI/ODE)
  9. Sheaf consistency checking (Dir 4 H^1 cohomology)
"""

from src.cblm.compression import mdl_score, description_length, lz77_references
from src.cblm.tokenizer import MDLTokenizer
from src.cblm.context_tree import CTWModel
from src.cblm.pattern_mine import PatternLibrary, PatternMiner
from src.cblm.predictor import SolomonoffPredictor
from src.cblm.generator import Generator
from src.cblm.evaluate import evaluate_bpc, evaluate_perplexity
from src.cblm.corpus import load_corpus
from src.cblm.algebraic_patterns import AlgebraicPatternDiscovery
from src.cblm.categorical_scoring import CategoricalPatternScorer
from src.cblm.dynamical_inference import DynamicalTokenModel, DynamicalPredictor
from src.cblm.consistency import ConsistencyChecker
from src.cblm.knowledge import KnowledgeBase
from src.cblm.train_pipeline import TrainingPipeline, TrainedModel, TrainingConfig
from src.cblm.conversation import ConversationEngine

__all__ = [
    "MDLTokenizer",
    "CTWModel",
    "PatternLibrary",
    "PatternMiner",
    "SolomonoffPredictor",
    "Generator",
    "evaluate_bpc",
    "evaluate_perplexity",
    "load_corpus",
    "mdl_score",
    "description_length",
    "lz77_references",
    "AlgebraicPatternDiscovery",
    "CategoricalPatternScorer",
    "DynamicalTokenModel",
    "DynamicalPredictor",
    "ConsistencyChecker",
    "KnowledgeBase",
    "TrainingPipeline",
    "TrainedModel",
    "TrainingConfig",
    "ConversationEngine",
]

__version__ = "0.3.0"
