"""
Problem specification for the Structured Reasoning Engine.

A StructuredProblem describes a problem from multiple mathematical
perspectives. The engine auto-detects which directions are applicable
based on which fields are populated.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Callable
import numpy as np


@dataclass
class StructuredProblem:
    """
    A problem analyzable from up to 5 mathematical perspectives.

    Populate the fields relevant to your problem; leave others as None.
    The engine will only run directions for which data is provided.
    """
    name: str = "unnamed"

    # --- Direction 2: Topological Analysis ---
    # Point cloud / observation data. Shape (n, d).
    data: Optional[np.ndarray] = None

    # --- Direction 4: Sheaf Cohomology (Knowledge Consistency) ---
    # contexts: list of context names (vertices)
    # overlaps: list of (ctx_a, ctx_b) pairs (edges)
    # knowledge: dict mapping context_name -> {proposition: bool}
    # triangles: optional list of (ctx_a, ctx_b, ctx_c) triples
    contexts: Optional[list] = None
    overlaps: Optional[list] = None
    knowledge: Optional[dict] = None
    triangles: Optional[list] = None

    # --- Direction 3: Program Synthesis ---
    # Input-output examples for function synthesis.
    examples: Optional[list] = None
    # The target function (required for synthesis verification)
    target_fn: Optional[Callable] = None
    # Variable names for synthesis
    variables: Optional[list] = None
    # Constants available to the synthesizer
    constants: Optional[list] = None
    # Maximum program size to search
    max_program_size: int = 9

    # --- Direction 1: Categorical Structure ---
    # A FiniteCategory object, or a symmetry hint string.
    # Strings: "cyclic_N", "discrete", "arrow", "triangle", "endomorphism_N"
    category: object = None
    symmetry: Optional[str] = None

    # --- Direction 5: Dynamical Inference ---
    # Graph-based model specification.
    graph_fields: Optional[np.ndarray] = None
    graph_couplings: Optional[np.ndarray] = None
    graph_neighbors: Optional[list] = None
    # Shorthand: "chain_N", "grid_RxC", "tree_N"
    graph_spec: Optional[str] = None

    # --- Engine Configuration ---
    # Which directions to run (None = auto-detect from populated fields)
    directions: Optional[list] = None
    seed: Optional[int] = None
    verbose: int = 1

    def applicable_directions(self) -> list:
        """Determine which directions have enough data to run."""
        if self.directions is not None:
            return self.directions
        result = []
        if self.category is not None or self.symmetry is not None:
            result.append(1)
        if self.data is not None and len(self.data) > 0:
            result.append(2)
        if self.examples is not None and len(self.examples) > 0:
            result.append(3)
        if (self.contexts is not None and self.knowledge is not None
                and self.overlaps is not None):
            result.append(4)
        if self.graph_fields is not None or self.graph_spec is not None:
            result.append(5)
        return result
