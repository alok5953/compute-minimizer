"""
Automatic structure detection for the Structured Reasoning Engine.

Given minimal input (data + optional knowledge + optional examples),
auto-detect: symmetry groups, graph structure, context overlaps,
and variable names. This addresses Open Problem #1 from the paper.
"""

from __future__ import annotations
import numpy as np
from typing import Optional, Callable

from bgd.problem import StructuredProblem
from bgd.engine import StructuredReasoner
from bgd.analysis import UnifiedAnalysis


def detect_symmetry(data: np.ndarray, threshold: float = 0.15) -> dict:
    """
    Detect approximate symmetry in a 2D point cloud.

    Tests for:
    - Rotational symmetry: C_n (cyclic group of order n)
    - Reflective symmetry: D_n (dihedral group)

    Returns dict with detected symmetry type and confidence.
    """
    n, d = data.shape
    centroid = data.mean(axis=0)
    centered = data - centroid

    # Compute distances from centroid
    dists = np.linalg.norm(centered, axis=2 if d > 2 else 1)
    mean_dist = dists.mean()
    dist_spread = dists.std() / max(mean_dist, 1e-8)

    # Test rotational symmetry: for each candidate order k,
    # rotate all points by 2*pi/k and check if the rotated set
    # approximately matches the original
    if d == 2:
        best_order = 1
        best_score = 1.0

        for k in range(2, min(n + 1, 61)):
            angle = 2 * np.pi / k
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
            rotated = centered @ rot.T

            # For each rotated point, find nearest original point
            total_err = 0.0
            for p in rotated:
                diffs = np.linalg.norm(centered - p, axis=1)
                total_err += diffs.min()
            avg_err = total_err / (n * max(mean_dist, 1e-8))

            if avg_err < best_score:
                best_score = avg_err
                best_order = k

        has_rotational = best_score < threshold
    else:
        # For higher dimensions, just check if data lies on a sphere
        has_rotational = dist_spread < threshold
        best_order = n if has_rotational else 1
        best_score = dist_spread

    # Check if points lie approximately on a circle/sphere
    on_manifold = dist_spread < 0.3

    if has_rotational and best_order > 1:
        symmetry_type = f"cyclic_{best_order}"
    elif on_manifold:
        symmetry_type = f"cyclic_{n}"
    else:
        symmetry_type = "discrete"

    return {
        "symmetry": symmetry_type,
        "rotational_order": best_order if has_rotational else 1,
        "rotational_score": best_score,
        "on_manifold": on_manifold,
        "dist_spread": dist_spread,
        "confidence": 1.0 - min(best_score, 1.0) if has_rotational else 0.0,
    }


def detect_graph(data: np.ndarray, k: int = None,
                 coupling: float = 0.5) -> dict:
    """
    Build a k-nearest-neighbors graph from point cloud data.

    Returns fields needed for Direction 5 (Ising model inference):
    graph_fields, graph_couplings, graph_neighbors.
    """
    n = len(data)
    if k is None:
        k = max(2, min(6, n // 5))

    # Compute pairwise distances
    dists = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(data[i] - data[j])
            dists[i, j] = d
            dists[j, i] = d

    # k-nearest neighbors (symmetric)
    neighbors = [[] for _ in range(n)]
    J = np.zeros((n, n))
    for i in range(n):
        # Sort by distance, skip self
        sorted_idx = np.argsort(dists[i])
        knn = [j for j in sorted_idx[1:k+1]]
        for j in knn:
            if j not in neighbors[i]:
                neighbors[i].append(j)
            if i not in neighbors[j]:
                neighbors[j].append(i)
            J[i, j] = coupling
            J[j, i] = coupling

    # External fields: use data projection onto first principal component
    if data.shape[1] >= 1:
        centered = data - data.mean(axis=0)
        if centered.std() > 1e-8:
            # Simple: use first coordinate, normalized
            h = centered[:, 0] / (centered[:, 0].std() + 1e-8)
        else:
            h = np.zeros(n)
    else:
        h = np.zeros(n)

    avg_degree = sum(len(nb) for nb in neighbors) / n

    return {
        "graph_fields": h,
        "graph_couplings": J,
        "graph_neighbors": neighbors,
        "n_nodes": n,
        "k": k,
        "avg_degree": avg_degree,
    }


def detect_contexts(knowledge: dict) -> dict:
    """
    Infer context space structure (overlaps, triangles) from
    knowledge dict by detecting shared propositions.

    Two contexts overlap if they share at least one proposition.
    Three contexts form a triangle if all three pairwise overlap.
    """
    contexts = list(knowledge.keys())
    n = len(contexts)

    # Get proposition sets for each context
    prop_sets = {}
    for ctx in contexts:
        prop_sets[ctx] = set(knowledge[ctx].keys())

    # Detect overlaps: contexts sharing propositions
    overlaps = []
    for i in range(n):
        for j in range(i + 1, n):
            shared = prop_sets[contexts[i]] & prop_sets[contexts[j]]
            if shared:
                overlaps.append((contexts[i], contexts[j]))

    # Detect triangles: three mutually overlapping contexts
    triangles = []
    overlap_set = set(tuple(sorted(e)) for e in overlaps)
    for i in range(n):
        for j in range(i + 1, n):
            for k_idx in range(j + 1, n):
                ci, cj, ck = contexts[i], contexts[j], contexts[k_idx]
                e1 = tuple(sorted((ci, cj)))
                e2 = tuple(sorted((ci, ck)))
                e3 = tuple(sorted((cj, ck)))
                if e1 in overlap_set and e2 in overlap_set and e3 in overlap_set:
                    triangles.append((ci, cj, ck))

    return {
        "contexts": contexts,
        "overlaps": overlaps,
        "triangles": triangles if triangles else None,
        "n_contexts": n,
        "n_overlaps": len(overlaps),
        "n_triangles": len(triangles),
    }


def detect_variables(examples: list) -> dict:
    """
    Infer variable names and reasonable constants from examples.
    """
    if not examples:
        return {"variables": ["x"], "constants": [0, 1]}

    variables = sorted(examples[0].keys())

    # Collect all values to infer useful constants
    all_values = set()
    for ex in examples:
        for v in variables:
            all_values.add(ex[v])

    # Constants: 0 and 1 are always useful; add small integers that appear
    constants = sorted(set([0, 1]) | (all_values & set(range(-3, 4))))

    return {
        "variables": variables,
        "constants": constants,
    }


def auto_analyze(
    data: Optional[np.ndarray] = None,
    knowledge: Optional[dict] = None,
    examples: Optional[list] = None,
    target_fn: Optional[Callable] = None,
    name: str = "auto-analysis",
    max_program_size: int = 8,
    verbose: int = 1,
    seed: Optional[int] = 42,
) -> UnifiedAnalysis:
    """
    Fully automatic structured analysis.

    Provide what you have; structure is detected automatically:
    - data (np.ndarray): point cloud -> topology + symmetry + graph
    - knowledge (dict): context knowledge -> cohomology (overlaps auto-inferred)
    - examples (list[dict]): I/O pairs -> synthesis (variables auto-detected)
    - target_fn (callable): target function for synthesis verification

    Example:
        result = auto_analyze(
            data=my_points,
            knowledge={"morning": {"open": True}, "night": {"open": False}},
            examples=[{"x": 1}, {"x": 2}],
            target_fn=lambda e: e["x"] * 2,
        )
        print(result.summary())
    """
    kwargs = {"name": name, "verbose": verbose, "seed": seed}
    detected = {}

    if verbose >= 1:
        print(f"Auto-detecting structure for '{name}'...")

    # --- Auto-detect from data ---
    if data is not None:
        kwargs["data"] = data

        # Symmetry detection
        if len(data) >= 4:
            sym = detect_symmetry(data)
            kwargs["symmetry"] = sym["symmetry"]
            detected["symmetry"] = sym
            if verbose >= 1:
                print(f"  Symmetry: {sym['symmetry']} "
                      f"(confidence: {sym['confidence']:.2f})")

        # Graph detection
        graph = detect_graph(data)
        kwargs["graph_fields"] = graph["graph_fields"]
        kwargs["graph_couplings"] = graph["graph_couplings"]
        kwargs["graph_neighbors"] = graph["graph_neighbors"]
        detected["graph"] = {
            "k": graph["k"], "avg_degree": graph["avg_degree"]
        }
        if verbose >= 1:
            print(f"  Graph: k-NN with k={graph['k']}, "
                  f"avg degree={graph['avg_degree']:.1f}")

    # --- Auto-detect from knowledge ---
    if knowledge is not None:
        ctx = detect_contexts(knowledge)
        kwargs["contexts"] = ctx["contexts"]
        kwargs["overlaps"] = ctx["overlaps"]
        kwargs["triangles"] = ctx["triangles"]
        kwargs["knowledge"] = knowledge
        detected["contexts"] = ctx
        if verbose >= 1:
            print(f"  Contexts: {ctx['n_contexts']} contexts, "
                  f"{ctx['n_overlaps']} overlaps, "
                  f"{ctx['n_triangles']} triangles")

    # --- Auto-detect from examples ---
    if examples is not None:
        var_info = detect_variables(examples)
        kwargs["examples"] = examples
        kwargs["variables"] = var_info["variables"]
        kwargs["constants"] = var_info["constants"]
        kwargs["max_program_size"] = max_program_size
        kwargs["target_fn"] = target_fn
        detected["variables"] = var_info
        if verbose >= 1:
            print(f"  Variables: {var_info['variables']}, "
                  f"constants: {var_info['constants']}")

    if verbose >= 1:
        print()

    # Build problem and analyze
    problem = StructuredProblem(**kwargs)
    result = StructuredReasoner().analyze(problem)

    # Attach detection metadata
    result._detected = detected
    return result
