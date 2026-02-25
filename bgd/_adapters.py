"""
Internal adapters that convert StructuredProblem fields into
direction-specific objects from src/.
"""

import sys
import os
import numpy as np

# Ensure src is importable
_project_root = os.path.join(os.path.dirname(__file__), '..')
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


def build_category(problem):
    """Convert symmetry hint or category field into FiniteCategory + K_C."""
    from src.direction1_categorical.category import (
        FiniteCategory, categorical_kolmogorov,
    )
    if problem.category is not None:
        cat = problem.category
    elif problem.symmetry is not None:
        sym = problem.symmetry
        if sym.startswith("cyclic_"):
            n = int(sym.split("_")[1])
            cat = FiniteCategory.cyclic_group(n)
        elif sym == "discrete":
            n = len(problem.contexts) if problem.contexts else 3
            cat = FiniteCategory.discrete([str(i) for i in range(n)])
        elif sym == "arrow":
            cat = FiniteCategory.arrow()
        elif sym == "triangle":
            cat = FiniteCategory.triangle()
        elif sym.startswith("endomorphism_"):
            n = int(sym.split("_")[1])
            cat = FiniteCategory.finite_set_category(n)
        else:
            cat = FiniteCategory.discrete(["a", "b", "c"])
    else:
        return None

    kc = categorical_kolmogorov(cat)
    return {"category": cat, "kolmogorov": kc}


def run_topology(problem):
    """Run persistent homology on point cloud data."""
    from src.direction2_topological.topological_fep import persistent_homology

    data = problem.data
    n_sub = min(len(data), 100)
    ph = persistent_homology(data, max_dim=1, n_subsample=n_sub)

    h0 = ph.get(0, [])
    h1 = ph.get(1, [])
    h0_significant = [iv for iv in h0 if iv.persistence > 0.15]
    h1_significant = [iv for iv in h1 if iv.persistence > 0.2]

    return {
        "ph": ph,
        "h0_intervals": h0,
        "h1_intervals": h1,
        "h0_significant": h0_significant,
        "h1_significant": h1_significant,
        "betti_0_estimate": len(h0_significant) + 1,
        "betti_1_estimate": len(h1_significant),
        "total_persistence_h1": sum(iv.persistence for iv in h1_significant),
    }


def run_synthesis(problem):
    """Run algebraic program synthesis from examples."""
    from src.direction3_synthesis.term_algebra import (
        synthesize, measure_compression_ratio,
    )

    variables = problem.variables or ["x"]
    constants = problem.constants if problem.constants is not None else [0, 1]
    max_size = problem.max_program_size

    if problem.target_fn is None:
        return {"program": None, "program_repr": None, "program_size": None,
                "compression": None, "error": "target_fn required"}

    program = synthesize(
        problem.target_fn, problem.examples, variables, constants,
        max_size=max_size, use_quotient=True
    )

    compression = None
    if max_size <= 9:
        compression = measure_compression_ratio(
            variables, constants, min(max_size, 7)
        )

    return {
        "program": program,
        "program_repr": repr(program) if program else None,
        "program_size": program.size() if program else None,
        "compression": compression,
    }


def build_presheaf(problem):
    """Convert contexts/knowledge dicts into ContextSpace + cohomology."""
    from src.direction4_sheaf.sheaf_reasoning import (
        ContextSpace, KnowledgePresheaf, Theory, Proposition,
        compute_cech_cohomology,
    )

    space = ContextSpace.from_graph(
        vertices=problem.contexts,
        edges=problem.overlaps,
        triangles=problem.triangles,
    )

    sections = {}
    relevance = {}
    for ctx_name, props in problem.knowledge.items():
        prop_set = frozenset(
            Proposition(name, negated=(not val))
            for name, val in props.items()
        )
        sections[frozenset([ctx_name])] = Theory(prop_set)
        relevance[frozenset([ctx_name])] = set(props.keys())

    presheaf = KnowledgePresheaf(
        space=space, sections=sections, relevance=relevance
    )
    coh = compute_cech_cohomology(presheaf)

    return {
        "space": space,
        "presheaf": presheaf,
        "cohomology": coh,
        "global_sections": coh["H0"],
        "h0_dim": len(coh["H0"]),
        "edge_inconsistencies": coh["H1_from_edges"],
        "n_disagreements": coh["n_disagreements"],
        "h1_obstructions": coh.get("H1_obstructions", []),
    }


def build_ising_model(problem):
    """Convert graph specification into IsingModel + run inference."""
    from src.direction5_dynamical.inference_ode import (
        IsingModel, solve_inference_ode, cavi, mean_field_free_energy,
    )

    if problem.graph_spec is not None:
        spec = problem.graph_spec
        if spec.startswith("chain_"):
            n = int(spec.split("_")[1])
            model = IsingModel.chain(n, coupling=0.5, field_noise=0.3)
        elif spec.startswith("grid_"):
            dims = spec.split("_")[1]
            r, c = dims.split("x")
            model = IsingModel.grid(int(r), int(c), coupling=0.5, field_noise=0.3)
        elif spec.startswith("tree_"):
            n = int(spec.split("_")[1])
            model = IsingModel.random_tree(n, coupling=0.5, field_noise=0.3)
        else:
            return {"error": f"Unknown graph_spec: {spec}"}
    elif problem.graph_fields is not None:
        n = len(problem.graph_fields)
        neighbors = problem.graph_neighbors or [[] for _ in range(n)]
        couplings = (problem.graph_couplings
                     if problem.graph_couplings is not None
                     else np.zeros((n, n)))
        model = IsingModel(n=n, h=problem.graph_fields,
                           J=couplings, neighbors=neighbors)
    else:
        return {"error": "No graph specification provided"}

    m0 = np.clip(np.random.randn(model.n) * 0.1, -0.9, 0.9)

    ode_result = solve_inference_ode(model, m0=m0.copy(), t_max=20.0)
    cavi_result = cavi(model, m0=m0.copy())
    fe_final = mean_field_free_energy(ode_result["marginals"], model)
    agreement = float(np.max(np.abs(
        ode_result["marginals"] - cavi_result["marginals"]
    )))

    return {
        "model": model,
        "marginals_ode": ode_result["marginals"],
        "marginals_cavi": cavi_result["marginals"],
        "ode_converged": ode_result["converged"],
        "cavi_converged": cavi_result["converged"],
        "cavi_iterations": cavi_result["n_iterations"],
        "ode_wall_time": ode_result["wall_time"],
        "cavi_wall_time": cavi_result["wall_time"],
        "free_energy": fe_final,
        "agreement": agreement,
        "free_energy_trajectory": ode_result["free_energy"],
    }
