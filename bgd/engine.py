"""
StructuredReasoner: the core engine that orchestrates all 5 directions.
"""

from __future__ import annotations
import numpy as np
from typing import Optional

from bgd.problem import StructuredProblem
from bgd.analysis import UnifiedAnalysis
from bgd import _adapters


class StructuredReasoner:
    """
    The structured reasoning engine.

    Usage:
        reasoner = StructuredReasoner()
        problem = StructuredProblem(
            name="my problem",
            data=point_cloud,
            examples=[{"x": 1}, {"x": 2}],
            target_fn=lambda e: e["x"]**2,
            variables=["x"],
        )
        result = reasoner.analyze(problem)
        print(result.summary())
    """

    def __init__(self, default_seed: Optional[int] = 42):
        self.default_seed = default_seed

    def analyze(self, problem: StructuredProblem) -> UnifiedAnalysis:
        """Run all applicable directions and return a UnifiedAnalysis."""
        seed = problem.seed if problem.seed is not None else self.default_seed
        if seed is not None:
            np.random.seed(seed)

        directions = problem.applicable_directions()
        analysis = UnifiedAnalysis(
            problem_name=problem.name,
            directions_run=directions,
        )

        if problem.verbose >= 1:
            print(f"Analyzing '{problem.name}' with directions {directions}...")

        # Run in order: 2, 4, 3, 1, 5 (fast first, inference last)
        if 2 in directions:
            if problem.verbose >= 1:
                print("  [Dir 2] Topology analysis (persistent homology)...")
            analysis.topology = _adapters.run_topology(problem)

        if 4 in directions:
            if problem.verbose >= 1:
                print("  [Dir 4] Consistency analysis (sheaf cohomology)...")
            analysis.consistency = _adapters.build_presheaf(problem)

        if 3 in directions:
            if problem.verbose >= 1:
                print("  [Dir 3] Program synthesis (quotient search)...")
            analysis.program = _adapters.run_synthesis(problem)

        if 1 in directions:
            if problem.verbose >= 1:
                print("  [Dir 1] Structural analysis (categorical K_C)...")
            analysis.structure = _adapters.build_category(problem)

        if 5 in directions:
            if problem.verbose >= 1:
                print("  [Dir 5] Dynamical inference (ODE + CAVI)...")
            analysis.inference = _adapters.build_ising_model(problem)

        analysis.complexity = self._compute_complexity(analysis)

        if problem.verbose >= 1:
            print(f"  Done. Total complexity: "
                  f"{analysis.complexity['total']:.3f}")

        return analysis

    def _compute_complexity(self, analysis: UnifiedAnalysis) -> dict:
        """Compute the 5D unified complexity vector from results."""
        c = {
            "categorical": 0.0,
            "topological": 0.0,
            "algebraic": 0.0,
            "cohomological": 0.0,
            "dynamical": 0.0,
        }

        if analysis.structure is not None:
            kc = analysis.structure["kolmogorov"]
            n_morph = analysis.structure["category"].n_morphisms()
            c["categorical"] = kc["mean_complexity"] / max(np.log2(n_morph), 1)

        if analysis.topology is not None:
            c["topological"] = analysis.topology["total_persistence_h1"]

        if analysis.program is not None and analysis.program.get("compression"):
            comp = analysis.program["compression"]
            c["algebraic"] = comp.get("compression", 0.0)

        if analysis.consistency is not None:
            n_edge_inc = len(analysis.consistency["edge_inconsistencies"])
            coh = analysis.consistency["cohomology"]
            n_props = len(coh.get("all_propositions", []))
            h0_dim = analysis.consistency["h0_dim"]
            # Count edges from the space
            space = analysis.consistency["space"]
            n_edges = len(space.simplices.get(1, []))
            edge_ratio = n_edge_inc / max(n_edges, 1)
            global_failure = (1.0 - h0_dim / max(n_props, 1)
                              if n_props > 0 else 0.0)
            c["cohomological"] = edge_ratio + global_failure

        if analysis.inference is not None:
            c["dynamical"] = (
                analysis.inference.get("cavi_iterations", 0) / 1000.0
            )

        total = sum(c.values())
        dominant = max(c, key=c.get) if total > 0 else "none"
        c["total"] = total
        c["dominant"] = dominant

        return c
