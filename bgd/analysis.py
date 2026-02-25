"""
UnifiedAnalysis: the result object returned by StructuredReasoner.analyze().
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class UnifiedAnalysis:
    """
    Rich result object from StructuredReasoner.analyze().

    Access individual direction results via named attributes.
    Generate human-readable reports via .summary().
    Get serializable output via .to_dict().
    """
    problem_name: str = "unnamed"
    directions_run: list = field(default_factory=list)

    # Per-direction results (None if direction wasn't run)
    structure: Optional[dict] = None     # Direction 1
    topology: Optional[dict] = None      # Direction 2
    program: Optional[dict] = None       # Direction 3
    consistency: Optional[dict] = None   # Direction 4
    inference: Optional[dict] = None     # Direction 5

    # Unified 5D complexity
    complexity: Optional[dict] = None

    def summary(self) -> str:
        """Generate a formatted text report of all results."""
        lines = []
        lines.append(f"{'='*70}")
        lines.append(f"  Structured Analysis: {self.problem_name}")
        lines.append(f"  Directions applied: {self.directions_run}")
        lines.append(f"{'='*70}")
        lines.append("")

        if self.topology is not None:
            lines.append("TOPOLOGY (Direction 2: Persistent Homology)")
            lines.append(f"  Betti numbers: b0 ~ "
                         f"{self.topology['betti_0_estimate']}, "
                         f"b1 ~ {self.topology['betti_1_estimate']}")
            lines.append(f"  H0 intervals: "
                         f"{len(self.topology['h0_intervals'])} "
                         f"({len(self.topology['h0_significant'])} "
                         f"significant)")
            lines.append(f"  H1 intervals: "
                         f"{len(self.topology['h1_intervals'])} "
                         f"({len(self.topology['h1_significant'])} "
                         f"significant)")
            lines.append(f"  Total H1 persistence: "
                         f"{self.topology['total_persistence_h1']:.3f}")
            if self.topology['h1_significant']:
                best = max(self.topology['h1_significant'],
                           key=lambda iv: iv.persistence)
                lines.append(f"  Most persistent loop: "
                             f"birth={best.birth:.3f}, "
                             f"death={best.death:.3f}, "
                             f"persistence={best.persistence:.3f}")
            lines.append("")

        if self.consistency is not None:
            lines.append("CONSISTENCY (Direction 4: Sheaf Cohomology)")
            lines.append(f"  Global sections (H^0): "
                         f"{self.consistency['h0_dim']} propositions "
                         f"consistent everywhere")
            n_inc = len(self.consistency['edge_inconsistencies'])
            lines.append(f"  Edge inconsistencies: {n_inc}")
            for inc in self.consistency['edge_inconsistencies']:
                lines.append(f"    {inc['edge']}: "
                             f"'{inc['proposition']}' contradicts")
            if n_inc == 0:
                lines.append("  Knowledge is globally consistent.")
            lines.append("")

        if self.program is not None:
            lines.append("PROGRAM (Direction 3: Algebraic Synthesis)")
            if self.program['program'] is not None:
                lines.append(f"  Synthesized: {self.program['program_repr']}")
                lines.append(f"  Program size: "
                             f"{self.program['program_size']} nodes")
            else:
                lines.append(f"  No program found "
                             f"(try increasing max_program_size)")
            if self.program.get('compression'):
                c = self.program['compression']
                lines.append(f"  Search space: "
                             f"{c['free_size']} free -> "
                             f"{c['quotient_size']} quotient "
                             f"({c['speedup_factor']:.1f}x speedup)")
            lines.append("")

        if self.structure is not None:
            kc = self.structure['kolmogorov']
            cat = self.structure['category']
            lines.append("STRUCTURE (Direction 1: Categorical Complexity)")
            lines.append(f"  Category: {cat.n_objects()} objects, "
                         f"{cat.n_morphisms()} morphisms")
            lines.append(f"  Generators: {kc['generator_names']}")
            lines.append(f"  K_C: max={kc['max_complexity']}, "
                         f"mean={kc['mean_complexity']:.2f}")
            lines.append("")

        if self.inference is not None:
            if "error" in self.inference:
                lines.append(f"INFERENCE: {self.inference['error']}")
            else:
                lines.append("INFERENCE (Direction 5: Dynamical Engine)")
                lines.append(f"  ODE converged: "
                             f"{self.inference['ode_converged']}, "
                             f"time: {self.inference['ode_wall_time']:.4f}s")
                lines.append(f"  CAVI converged: "
                             f"{self.inference['cavi_converged']}, "
                             f"time: {self.inference['cavi_wall_time']:.4f}s")
                lines.append(f"  ODE-CAVI agreement: "
                             f"{self.inference['agreement']:.2e}")
                lines.append(f"  Free energy: "
                             f"{self.inference['free_energy']:.4f}")
            lines.append("")

        if self.complexity is not None:
            lines.append("UNIFIED COMPLEXITY")
            for name in ["categorical", "topological", "algebraic",
                          "cohomological", "dynamical"]:
                val = self.complexity.get(name, 0.0)
                bar = "#" * int(val * 20)
                lines.append(f"  {name:>15}: {val:.3f}  [{bar}]")
            lines.append(f"  {'TOTAL':>15}: "
                         f"{self.complexity['total']:.3f}")
            lines.append(f"  {'Dominant':>15}: "
                         f"{self.complexity['dominant']}")
            lines.append("")

        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Convert to a JSON-serializable dictionary."""
        result = {
            "problem_name": self.problem_name,
            "directions_run": self.directions_run,
        }

        if self.topology is not None:
            result["topology"] = {
                "betti_0": self.topology["betti_0_estimate"],
                "betti_1": self.topology["betti_1_estimate"],
                "h0_count": len(self.topology["h0_intervals"]),
                "h1_count": len(self.topology["h1_intervals"]),
                "h0_significant": len(self.topology["h0_significant"]),
                "h1_significant": len(self.topology["h1_significant"]),
                "total_persistence_h1":
                    self.topology["total_persistence_h1"],
            }

        if self.consistency is not None:
            result["consistency"] = {
                "h0_dim": self.consistency["h0_dim"],
                "n_edge_inconsistencies":
                    len(self.consistency["edge_inconsistencies"]),
                "n_disagreements": self.consistency["n_disagreements"],
                "global_sections":
                    [str(gs) for gs in self.consistency["global_sections"]],
            }

        if self.program is not None:
            result["program"] = {
                "found": self.program["program"] is not None,
                "repr": self.program["program_repr"],
                "size": self.program["program_size"],
            }
            if self.program.get("compression"):
                c = self.program["compression"]
                result["program"]["compression"] = c.get("compression", 0)
                result["program"]["speedup"] = c.get("speedup_factor", 1)

        if self.structure is not None:
            kc = self.structure["kolmogorov"]
            result["structure"] = {
                "n_objects": self.structure["category"].n_objects(),
                "n_morphisms": self.structure["category"].n_morphisms(),
                "max_K_C": kc["max_complexity"],
                "mean_K_C": kc["mean_complexity"],
                "generators": kc["generator_names"],
            }

        if self.inference is not None and "error" not in self.inference:
            result["inference"] = {
                "ode_converged": self.inference["ode_converged"],
                "cavi_converged": self.inference["cavi_converged"],
                "free_energy": self.inference["free_energy"],
                "agreement": self.inference["agreement"],
                "cavi_iterations": self.inference["cavi_iterations"],
            }

        if self.complexity is not None:
            result["complexity"] = {
                k: v for k, v in self.complexity.items()
                if k != "dominant" or isinstance(v, str)
            }

        return result
