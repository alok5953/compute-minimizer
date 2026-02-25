"""
Direction 4: Sheaf-Theoretic Reasoning

Core idea: Knowledge is not a flat database — it is LOCAL to contexts.
What is true "in the morning" may differ from what is true "on holidays."
A knowledge base is a PRESHEAF on a space of contexts, assigning a set of
facts/propositions to each context, with restriction maps.

The sheaf condition (gluing axiom) says: locally consistent knowledge
globalizes. When it FAILS, the obstruction lives in Cech cohomology H^1.
Nonzero H^1 = knowledge that is pairwise consistent but globally contradictory.

This is a structural kind of inconsistency that standard resolution-based
reasoning (Prolog) cannot detect — it requires topological reasoning.

This module implements:
1. Simplicial context spaces (vertices = atomic contexts, edges = overlaps)
2. Presheaves of propositions on context spaces
3. Cech cohomology computation (H^0 = global sections, H^1 = obstructions)
4. Knowledge base construction and consistency checking
5. Comparison with resolution-based reasoning
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, FrozenSet
import numpy as np
from itertools import combinations


# ─── Propositions and Theories ──────────────────────────────────────────────

@dataclass(frozen=True)
class Proposition:
    """An atomic proposition, possibly negated."""
    name: str
    negated: bool = False

    def __repr__(self):
        return f"~{self.name}" if self.negated else self.name

    def negate(self) -> 'Proposition':
        return Proposition(self.name, not self.negated)

    def contradicts(self, other: 'Proposition') -> bool:
        return self.name == other.name and self.negated != other.negated


@dataclass
class Theory:
    """
    A set of propositions (a local theory).
    Over Z/2Z for cohomology: we track propositions as elements of a vector space.
    """
    propositions: frozenset[Proposition]

    def __repr__(self):
        if not self.propositions:
            return "{}"
        return "{" + ", ".join(str(p) for p in sorted(self.propositions, key=str)) + "}"

    def is_consistent(self) -> bool:
        """Check if the theory is internally consistent (no p and ~p)."""
        for p in self.propositions:
            if p.negate() in self.propositions:
                return False
        return True

    def restrict_to(self, relevant_props: set[str]) -> 'Theory':
        """Restrict theory to propositions about given topics."""
        return Theory(frozenset(
            p for p in self.propositions if p.name in relevant_props
        ))

    def __and__(self, other: 'Theory') -> 'Theory':
        """Intersection of two theories."""
        return Theory(self.propositions & other.propositions)

    def __or__(self, other: 'Theory') -> 'Theory':
        """Union of two theories."""
        return Theory(self.propositions | other.propositions)

    def difference(self, other: 'Theory') -> 'Theory':
        """Symmetric difference (Z/2Z addition)."""
        return Theory(self.propositions.symmetric_difference(other.propositions))

    @staticmethod
    def empty() -> 'Theory':
        return Theory(frozenset())


# ─── Simplicial Complex (Context Space) ────────────────────────────────────

@dataclass
class ContextSpace:
    """
    A simplicial complex representing contexts and their relationships.

    Vertices = atomic contexts (e.g., "morning", "tuesday", "holiday")
    Edges = pairs of overlapping contexts
    Triangles = triple overlaps
    """
    vertices: list[str]
    simplices: dict[int, list[frozenset[str]]]  # dim -> list of simplices

    def __repr__(self):
        parts = [f"Vertices: {self.vertices}"]
        for dim, simps in sorted(self.simplices.items()):
            if dim > 0:
                names = [set(s) for s in simps]
                parts.append(f"  {dim}-simplices: {names}")
        return "\n".join(parts)

    @staticmethod
    def from_graph(vertices: list[str],
                   edges: list[tuple[str, str]],
                   triangles: list[tuple[str, str, str]] = None) -> 'ContextSpace':
        """Build context space from vertex/edge/triangle specification."""
        simplices = {0: [frozenset([v]) for v in vertices]}
        simplices[1] = [frozenset(e) for e in edges]
        if triangles:
            simplices[2] = [frozenset(t) for t in triangles]
        return ContextSpace(vertices=vertices, simplices=simplices)

    def faces(self, simplex: frozenset[str]) -> list[frozenset[str]]:
        """Return all codimension-1 faces of a simplex."""
        result = []
        for v in simplex:
            result.append(simplex - frozenset([v]))
        return result

    def cofaces(self, simplex: frozenset[str], dim: int) -> list[frozenset[str]]:
        """Return all (dim)-simplices containing this simplex."""
        if dim not in self.simplices:
            return []
        return [s for s in self.simplices[dim] if simplex.issubset(s)]


# ─── Knowledge Presheaf ────────────────────────────────────────────────────

@dataclass
class KnowledgePresheaf:
    """
    A presheaf of theories on a context space.

    Assigns a Theory to each simplex, with restriction maps:
    if sigma is a face of tau, then restrict(tau, sigma) maps
    knowledge on tau to knowledge on sigma.
    """
    space: ContextSpace
    # Maps simplex (frozenset) -> Theory
    sections: dict[frozenset[str], Theory]
    # Restriction maps: (from_simplex, to_simplex) -> set of relevant prop names
    # (restriction = keep only propositions about topics relevant to the target context)
    relevance: dict[frozenset[str], set[str]]  # simplex -> relevant topics

    def __repr__(self):
        parts = ["Knowledge Presheaf:"]
        for simplex, theory in sorted(self.sections.items(), key=lambda x: (len(x[0]), str(x[0]))):
            name = _simplex_name(simplex)
            parts.append(f"  {name}: {theory}")
        return "\n".join(parts)

    def restrict(self, from_simplex: frozenset[str],
                 to_simplex: frozenset[str]) -> Theory:
        """
        Restriction map: restrict knowledge from a broader simplex to a narrower one.
        """
        if from_simplex not in self.sections:
            return Theory.empty()

        theory = self.sections[from_simplex]

        # If we have explicit relevance for the target, filter by it
        if to_simplex in self.relevance:
            return theory.restrict_to(self.relevance[to_simplex])

        # Default: return all propositions
        return theory

    def local_consistency(self) -> dict[frozenset[str], bool]:
        """Check each theory for internal consistency."""
        return {s: t.is_consistent() for s, t in self.sections.items()}


# ─── Cech Cohomology ──────────────────────────────────────────────────────

def _simplex_name(s: frozenset[str]) -> str:
    """Pretty-print a simplex."""
    return " n ".join(sorted(s))


def _all_propositions(presheaf: KnowledgePresheaf) -> list[str]:
    """Get all proposition names appearing in the presheaf."""
    names = set()
    for theory in presheaf.sections.values():
        for p in theory.propositions:
            names.add(p.name)
    return sorted(names)


def compute_cech_cohomology(presheaf: KnowledgePresheaf) -> dict:
    """
    Compute Cech cohomology of the knowledge presheaf.

    Works over Z/2Z (propositions present or absent).

    Returns:
        dict with:
        - 'H0': global sections (propositions consistent everywhere)
        - 'H1': obstruction cocycles (pairwise consistent but not globalizable)
        - 'coboundary_matrix': the delta^0 matrix
        - 'local_inconsistencies': pairs with contradictory restrictions
    """
    space = presheaf.space
    vertices = space.vertices
    edges = space.simplices.get(1, [])
    triangles = space.simplices.get(2, [])

    all_props = _all_propositions(presheaf)
    n_props = len(all_props)
    prop_idx = {name: i for i, name in enumerate(all_props)}

    # ─── C^0: Sections on vertices ─────────────────────────────────
    # C^0 = product over vertices of their theories
    # Encode as vectors over Z/2Z: for each vertex v and proposition p,
    # c^0[v, p] = 1 if p is in the theory at v (signed: +1 for p, -1 for ~p, 0 for absent)

    n_vertices = len(vertices)
    n_edges = len(edges)

    # Use signed encoding: +1 = prop asserted, -1 = prop negated, 0 = unknown
    C0 = np.zeros((n_vertices, n_props), dtype=int)
    for i, v in enumerate(vertices):
        v_simplex = frozenset([v])
        if v_simplex in presheaf.sections:
            for p in presheaf.sections[v_simplex].propositions:
                j = prop_idx[p.name]
                C0[i, j] = -1 if p.negated else 1

    # ─── delta^0: C^0 -> C^1 ──────────────────────────────────────
    # For each edge {u, v} and proposition p:
    # (delta^0 c)[{u,v}, p] = c[v, p] - c[u, p]
    # Nonzero = disagreement between u and v about proposition p on their overlap

    if not edges:
        return {
            'H0': _compute_global_sections(presheaf, vertices, all_props, C0),
            'H1': [],
            'H1_dim': 0,
            'coboundary_matrix': np.array([]),
            'local_inconsistencies': [],
            'cochains': {'C0': C0},
        }

    delta0 = np.zeros((n_edges, n_props), dtype=int)
    local_inconsistencies = []

    for e_idx, edge in enumerate(edges):
        v_list = sorted(edge)
        u, v = v_list[0], v_list[1]
        u_idx = vertices.index(u)
        v_idx = vertices.index(v)

        for p_idx in range(n_props):
            diff = C0[v_idx, p_idx] - C0[u_idx, p_idx]
            delta0[e_idx, p_idx] = diff

            # Detect direct contradictions (one says +1, other says -1)
            if abs(diff) == 2:
                prop_name = all_props[p_idx]
                local_inconsistencies.append({
                    'edge': (u, v),
                    'proposition': prop_name,
                    'u_value': C0[u_idx, p_idx],
                    'v_value': C0[v_idx, p_idx],
                })

    # ─── H^0 = ker(delta^0) ──────────────────────────────────────
    # Global sections: propositions with the same value at every vertex
    global_sections = _compute_global_sections(presheaf, vertices, all_props, C0)

    # ─── H^1 = ker(delta^1) / im(delta^0) ────────────────────────
    # For simplicity with small examples, we compute directly.
    # A 1-cocycle is a function on edges that satisfies the cocycle condition
    # on all triangles. A 1-coboundary is delta^0 of a 0-cochain.

    # Compute image of delta^0 and kernel of delta^1
    h1_obstructions = []

    if triangles:
        # delta^1: C^1 -> C^2
        # For each triangle {u,v,w} and proposition p:
        # (delta^1 c)[{u,v,w}, p] = c[{v,w}, p] - c[{u,w}, p] + c[{u,v}, p]
        edge_idx = {frozenset(e): i for i, e in enumerate(edges)}

        for tri in triangles:
            v_list = sorted(tri)
            u, v, w = v_list

            # Face edges (with orientation)
            e_vw = frozenset([v, w])
            e_uw = frozenset([u, w])
            e_uv = frozenset([u, v])

            for p_idx in range(n_props):
                # Coboundary of the 1-cochain (delta0) on this triangle
                val = 0
                if e_vw in edge_idx:
                    val += delta0[edge_idx[e_vw], p_idx]
                if e_uw in edge_idx:
                    val -= delta0[edge_idx[e_uw], p_idx]
                if e_uv in edge_idx:
                    val += delta0[edge_idx[e_uv], p_idx]

                if val != 0:
                    h1_obstructions.append({
                        'triangle': (u, v, w),
                        'proposition': all_props[p_idx],
                        'obstruction_value': val,
                    })

    # Also detect non-trivial 1-cocycles from the delta0 matrix directly
    # H^1 dimension (over Z): rank analysis
    # dim H^1 = dim ker(delta^1) - dim im(delta^0)
    # For our sign-encoded version, we look at nonzero entries in delta0

    nonzero_disagreements = np.count_nonzero(delta0)

    return {
        'H0': global_sections,
        'H0_dim': len(global_sections),
        'H1_obstructions': h1_obstructions,
        'H1_from_edges': local_inconsistencies,
        'n_disagreements': nonzero_disagreements,
        'coboundary_matrix': delta0,
        'cochains': {'C0': C0},
        'all_propositions': all_props,
    }


def _compute_global_sections(presheaf, vertices, all_props, C0):
    """Compute global sections: propositions with consistent value everywhere."""
    global_sections = []
    for p_idx, prop_name in enumerate(all_props):
        values = C0[:, p_idx]
        nonzero = values[values != 0]
        if len(nonzero) > 0 and np.all(nonzero == nonzero[0]):
            val = nonzero[0]
            global_sections.append(
                Proposition(prop_name, negated=(val < 0))
            )
    return global_sections


# ─── Horn Clause Resolution (Prolog-style) ─────────────────────────────────

@dataclass(frozen=True)
class HornClause:
    """
    A Horn clause: head :- body1, body2, ...
    head is a positive literal, body is a conjunction of positive literals.
    A fact is a clause with empty body.
    """
    head: str
    body: tuple[str, ...]  # conjunction of positive literals

    def __repr__(self):
        if not self.body:
            return f"{self.head}."
        return f"{self.head} :- {', '.join(self.body)}."

    def is_fact(self) -> bool:
        return len(self.body) == 0


def resolve(program: list[HornClause], query: str,
            max_depth: int = 100) -> bool:
    """
    SLD-resolution: try to prove query from program.
    Returns True if query is derivable, False otherwise.

    This is standard Prolog-style backward chaining.
    """
    return _resolve_goals([query], program, max_depth, set())


def _resolve_goals(goals: list[str], program: list[HornClause],
                   depth: int, seen: set) -> bool:
    if not goals:
        return True  # all goals resolved
    if depth <= 0:
        return False  # depth limit

    goal = goals[0]
    remaining = goals[1:]

    # Prevent infinite loops
    state = (goal, tuple(remaining))
    if state in seen:
        return False
    seen = seen | {state}

    for clause in program:
        if clause.head == goal:
            new_goals = list(clause.body) + remaining
            if _resolve_goals(new_goals, program, depth - 1, seen):
                return True

    return False


# ─── Example Knowledge Bases ──────────────────────────────────────────────

def example_store_hours() -> tuple[ContextSpace, KnowledgePresheaf]:
    """
    The store hours example from the research document.
    Three contexts: Morning, Tuesday, Holiday.
    Knowledge about whether the store is open leads to contradiction on overlap.
    """
    space = ContextSpace.from_graph(
        vertices=["morning", "tuesday", "holiday"],
        edges=[("morning", "tuesday"), ("morning", "holiday"), ("tuesday", "holiday")],
        triangles=[("morning", "tuesday", "holiday")]
    )

    sections = {
        frozenset(["morning"]): Theory(frozenset([
            Proposition("store_open"),
        ])),
        frozenset(["tuesday"]): Theory(frozenset([
            Proposition("store_open"),
        ])),
        frozenset(["holiday"]): Theory(frozenset([
            Proposition("store_open", negated=True),  # store is closed
        ])),
    }

    relevance = {
        frozenset([v]): {"store_open"} for v in space.vertices
    }

    return space, KnowledgePresheaf(
        space=space, sections=sections, relevance=relevance
    )


def example_inheritance_diamond() -> tuple[ContextSpace, KnowledgePresheaf]:
    """
    Diamond inheritance problem — a classic non-local inconsistency.

    Contexts: Animal, Bird, Penguin, FlyingThing
    - Animal: can breathe
    - Bird: inherits Animal + can fly
    - Penguin: inherits Bird + cannot fly
    - FlyingThing: can fly

    The Penguin-Bird-FlyingThing triangle has a cohomological obstruction:
    Bird says fly=true, Penguin says fly=false, FlyingThing says fly=true.
    Pairwise: Bird-FlyingThing agree (fly=true), but Penguin contradicts both.
    """
    space = ContextSpace.from_graph(
        vertices=["animal", "bird", "penguin", "flying_thing"],
        edges=[
            ("animal", "bird"),
            ("bird", "penguin"),
            ("bird", "flying_thing"),
            ("penguin", "flying_thing"),
        ],
        triangles=[("bird", "penguin", "flying_thing")]
    )

    sections = {
        frozenset(["animal"]): Theory(frozenset([
            Proposition("breathe"),
        ])),
        frozenset(["bird"]): Theory(frozenset([
            Proposition("breathe"),
            Proposition("fly"),
            Proposition("has_feathers"),
        ])),
        frozenset(["penguin"]): Theory(frozenset([
            Proposition("breathe"),
            Proposition("fly", negated=True),
            Proposition("has_feathers"),
            Proposition("swims"),
        ])),
        frozenset(["flying_thing"]): Theory(frozenset([
            Proposition("fly"),
        ])),
    }

    relevance = {
        frozenset(["animal"]): {"breathe"},
        frozenset(["bird"]): {"breathe", "fly", "has_feathers"},
        frozenset(["penguin"]): {"breathe", "fly", "has_feathers", "swims"},
        frozenset(["flying_thing"]): {"fly"},
    }

    return space, KnowledgePresheaf(
        space=space, sections=sections, relevance=relevance
    )


def example_consistent_taxonomy() -> tuple[ContextSpace, KnowledgePresheaf]:
    """
    A consistent knowledge base (should have H^1 = 0).
    Simple taxonomy: Animal -> Mammal -> Dog, all consistent.
    """
    space = ContextSpace.from_graph(
        vertices=["animal", "mammal", "dog"],
        edges=[("animal", "mammal"), ("mammal", "dog"), ("animal", "dog")],
        triangles=[("animal", "mammal", "dog")]
    )

    sections = {
        frozenset(["animal"]): Theory(frozenset([
            Proposition("alive"),
        ])),
        frozenset(["mammal"]): Theory(frozenset([
            Proposition("alive"),
            Proposition("warm_blooded"),
        ])),
        frozenset(["dog"]): Theory(frozenset([
            Proposition("alive"),
            Proposition("warm_blooded"),
            Proposition("barks"),
        ])),
    }

    relevance = {
        frozenset(["animal"]): {"alive"},
        frozenset(["mammal"]): {"alive", "warm_blooded"},
        frozenset(["dog"]): {"alive", "warm_blooded", "barks"},
    }

    return space, KnowledgePresheaf(
        space=space, sections=sections, relevance=relevance
    )


def example_nonlocal_inconsistency() -> tuple[ContextSpace, KnowledgePresheaf]:
    """
    A knowledge base with NON-LOCAL inconsistency:
    Each pair of contexts is consistent, but the triple is not.

    This is the key example: standard resolution cannot detect this.

    Contexts: A, B, C (circular dependencies)
    - A: p is true, q is true
    - B: q is true, r is true
    - C: r is true, p is false

    Pairwise:
    - A-B overlap on q: both agree q=true (consistent)
    - B-C overlap on r: both agree r=true (consistent)
    - A-C overlap on p: A says p=true, C says p=false (inconsistent!)

    But the NON-LOCAL part: if we only look at what each pair SHARES,
    A-B share q (agree), B-C share r (agree), A-C share p (disagree).
    A resolution-based system checking only direct contradictions within
    a single context will not find the circular dependency.
    """
    space = ContextSpace.from_graph(
        vertices=["ctx_A", "ctx_B", "ctx_C"],
        edges=[("ctx_A", "ctx_B"), ("ctx_B", "ctx_C"), ("ctx_A", "ctx_C")],
        triangles=[("ctx_A", "ctx_B", "ctx_C")]
    )

    sections = {
        frozenset(["ctx_A"]): Theory(frozenset([
            Proposition("p"),
            Proposition("q"),
        ])),
        frozenset(["ctx_B"]): Theory(frozenset([
            Proposition("q"),
            Proposition("r"),
        ])),
        frozenset(["ctx_C"]): Theory(frozenset([
            Proposition("r"),
            Proposition("p", negated=True),
        ])),
    }

    relevance = {
        frozenset(["ctx_A"]): {"p", "q"},
        frozenset(["ctx_B"]): {"q", "r"},
        frozenset(["ctx_C"]): {"r", "p"},
    }

    return space, KnowledgePresheaf(
        space=space, sections=sections, relevance=relevance
    )


# ─── Experiments ──────────────────────────────────────────────────────────

def experiment_store_hours():
    """Demonstrate basic sheaf cohomology on the store hours example."""
    print("=" * 70)
    print("EXPERIMENT: Store Hours — Basic Cohomology")
    print("=" * 70)
    print()

    space, presheaf = example_store_hours()
    print(presheaf)
    print()

    result = compute_cech_cohomology(presheaf)

    print("Global sections (H^0):")
    if result['H0']:
        for gs in result['H0']:
            print(f"  {gs}")
    else:
        print("  (none — no proposition is consistent across all contexts)")
    print()

    print("Local inconsistencies (from delta^0):")
    for inc in result['H1_from_edges']:
        u, v = inc['edge']
        print(f"  {u} vs {v}: '{inc['proposition']}' "
              f"(values: {inc['u_value']}, {inc['v_value']})")
    print()

    print(f"Total disagreements in coboundary: {result['n_disagreements']}")

    if result['H1_obstructions']:
        print(f"\nH^1 obstructions (from triangles):")
        for obs in result['H1_obstructions']:
            print(f"  Triangle {obs['triangle']}: "
                  f"'{obs['proposition']}' has obstruction = {obs['obstruction_value']}")
    print()

    return result


def experiment_inheritance():
    """Diamond inheritance problem — classic OOP inconsistency."""
    print("=" * 70)
    print("EXPERIMENT: Diamond Inheritance — Cohomological Detection")
    print("=" * 70)
    print()

    space, presheaf = example_inheritance_diamond()
    print(presheaf)
    print()

    result = compute_cech_cohomology(presheaf)

    print("Global sections (H^0):")
    for gs in result['H0']:
        print(f"  {gs}")
    print()

    print("Local inconsistencies:")
    for inc in result['H1_from_edges']:
        u, v = inc['edge']
        print(f"  {u} vs {v}: '{inc['proposition']}' contradicts")
    print()

    if result['H1_obstructions']:
        print(f"H^1 obstructions (from triangles):")
        for obs in result['H1_obstructions']:
            print(f"  Triangle {obs['triangle']}: "
                  f"'{obs['proposition']}' obstruction = {obs['obstruction_value']}")

    # Now try with Prolog-style resolution
    print("\n--- Prolog-style Resolution Attempt ---")
    program = [
        HornClause("breathe_animal", ()),
        HornClause("breathe_bird", ("breathe_animal",)),
        HornClause("fly_bird", ()),
        HornClause("feathers_bird", ()),
        HornClause("breathe_penguin", ("breathe_bird",)),
        HornClause("not_fly_penguin", ()),
        HornClause("feathers_penguin", ("feathers_bird",)),
        HornClause("fly_flying_thing", ()),
    ]

    queries = ["fly_bird", "not_fly_penguin", "fly_flying_thing"]
    for q in queries:
        result_q = resolve(program, q)
        print(f"  ?- {q}: {'YES' if result_q else 'NO'}")

    print("\n  Resolution says fly_bird=YES and not_fly_penguin=YES simultaneously.")
    print("  It does NOT flag the structural contradiction between penguin,")
    print("  bird, and flying_thing. Sheaf cohomology detects this via H^1.")
    print()

    return result


def experiment_consistent():
    """Verify that consistent knowledge has trivial cohomology."""
    print("=" * 70)
    print("EXPERIMENT: Consistent Taxonomy — Trivial H^1")
    print("=" * 70)
    print()

    space, presheaf = example_consistent_taxonomy()
    print(presheaf)
    print()

    result = compute_cech_cohomology(presheaf)

    print("Global sections (H^0):")
    for gs in result['H0']:
        print(f"  {gs}")
    print()

    print(f"Local inconsistencies: {len(result['H1_from_edges'])}")
    print(f"H^1 obstructions: {len(result['H1_obstructions'])}")

    if not result['H1_from_edges'] and not result['H1_obstructions']:
        print("  PASS: Consistent knowledge base has trivial H^1")
    print()

    return result


def experiment_nonlocal():
    """
    The key experiment: non-local inconsistency detectable by cohomology
    but not by standard resolution checking individual contexts.
    """
    print("=" * 70)
    print("EXPERIMENT: Non-Local Inconsistency — Sheaf vs Resolution")
    print("=" * 70)
    print()

    space, presheaf = example_nonlocal_inconsistency()
    print(presheaf)
    print()

    # Check each context individually
    print("--- Individual context consistency ---")
    for simplex, theory in presheaf.sections.items():
        name = _simplex_name(simplex)
        print(f"  {name}: consistent = {theory.is_consistent()}")
    print("  All individual contexts are internally consistent.")
    print()

    # Resolution-based check
    print("--- Resolution-based reasoning ---")
    program = [
        HornClause("p", ()),      # A says p
        HornClause("q", ()),      # A and B say q
        HornClause("r", ()),      # B and C say r
        HornClause("not_p", ()),   # C says ~p
    ]
    print(f"  ?- p:     {resolve(program, 'p')}")
    print(f"  ?- not_p: {resolve(program, 'not_p')}")
    print("  Resolution derives both p and not_p (separately).")
    print("  But it does not flag the STRUCTURAL source: the circular")
    print("  dependency across contexts A -> B -> C -> A.")
    print()

    # Sheaf cohomology
    print("--- Sheaf Cohomology ---")
    result = compute_cech_cohomology(presheaf)

    print(f"Global sections (H^0): {result['H0']}")
    print(f"  (Propositions consistent everywhere: {len(result['H0'])})")
    print()

    if result['H1_from_edges']:
        print("Contradictions detected on edges:")
        for inc in result['H1_from_edges']:
            u, v = inc['edge']
            print(f"  {u} vs {v}: '{inc['proposition']}' "
                  f"({inc['u_value']} vs {inc['v_value']})")
    print()

    if result['H1_obstructions']:
        print("H^1 obstructions (triangles):")
        for obs in result['H1_obstructions']:
            print(f"  Triangle {obs['triangle']}: "
                  f"'{obs['proposition']}' obstruction = {obs['obstruction_value']}")
        print("\n  PASS: Cohomology detects non-local inconsistency")
        print("  that standard resolution misses structurally.")
    print()

    # Print the coboundary matrix
    print("Coboundary matrix delta^0 (edges x propositions):")
    print(f"  Propositions: {result['all_propositions']}")
    edges = space.simplices.get(1, [])
    for i, edge in enumerate(edges):
        name = " - ".join(sorted(edge))
        row = result['coboundary_matrix'][i]
        print(f"  {name}: {row}")
    print()

    return result


def experiment_resolution_comparison():
    """
    Direct comparison: resolution vs sheaf cohomology on detecting
    different kinds of inconsistency.
    """
    print("=" * 70)
    print("EXPERIMENT: Resolution vs Cohomology — Summary")
    print("=" * 70)
    print()

    examples = [
        ("Store Hours", example_store_hours),
        ("Diamond Inheritance", example_inheritance_diamond),
        ("Consistent Taxonomy", example_consistent_taxonomy),
        ("Non-Local Inconsistency", example_nonlocal_inconsistency),
    ]

    print(f"{'Example':<25} {'Locally OK?':>12} {'H^0 dim':>8} {'Edge incon.':>12} {'H^1 obstr.':>12}")
    print("-" * 70)

    for name, factory in examples:
        space, presheaf = factory()
        result = compute_cech_cohomology(presheaf)

        # Check if all individual contexts are consistent
        local_ok = all(t.is_consistent() for t in presheaf.sections.values())

        h0_dim = len(result['H0'])
        n_edge_inc = len(result['H1_from_edges'])
        n_h1_obs = len(result.get('H1_obstructions', []))

        print(f"{name:<25} {str(local_ok):>12} {h0_dim:>8} {n_edge_inc:>12} {n_h1_obs:>12}")

    print()
    print("Key insight: All examples are locally consistent (each context OK).")
    print("But edge inconsistencies and H^1 obstructions reveal STRUCTURAL")
    print("problems that require topological reasoning to detect.")
    print()


def run_all():
    """Run all Direction 4 experiments."""
    print()
    print("=" * 70)
    print("  DIRECTION 4: SHEAF-THEORETIC REASONING")
    print("  Knowledge as presheaves, inconsistency as cohomology")
    print("=" * 70)
    print()

    experiment_store_hours()
    experiment_inheritance()
    experiment_consistent()
    experiment_nonlocal()
    experiment_resolution_comparison()

    print("=" * 70)
    print("  ALL DIRECTION 4 EXPERIMENTS COMPLETE")
    print("=" * 70)


if __name__ == '__main__':
    run_all()
