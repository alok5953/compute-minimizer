"""
bgd: Beyond Gradient Descent - Structured Reasoning Engine

A system that applies 5 mathematical tools to analyze structured problems:
  1. Categorical compression (K_C)
  2. Topological features (persistent homology)
  3. Algebraic program synthesis (quotient search)
  4. Knowledge consistency (sheaf cohomology)
  5. Dynamical inference (ODE/CAVI)

Usage:
    from bgd import StructuredProblem, StructuredReasoner

    problem = StructuredProblem(
        name="my analysis",
        data=my_point_cloud,
        ...
    )
    result = StructuredReasoner().analyze(problem)
    print(result.summary())
"""

from bgd.problem import StructuredProblem
from bgd.engine import StructuredReasoner
from bgd.analysis import UnifiedAnalysis
from bgd.auto import auto_analyze

__all__ = ["StructuredProblem", "StructuredReasoner", "UnifiedAnalysis",
           "auto_analyze"]
__version__ = "0.5.0"
