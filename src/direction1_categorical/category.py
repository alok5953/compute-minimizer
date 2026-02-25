"""
Direction 1: Categorical Compression Theory

Core idea: Define Kolmogorov complexity for morphisms in a category, not
just for strings. This measures the complexity of RELATIONSHIPS and
TRANSFORMATIONS, not just data.

K_C(f) = min{|p| : p is a "program morphism" in C and eval(p) = f}

Key properties to verify:
1. Invariance: K_C(f) is invariant (up to additive constant) under
   equivalence of categories
2. Subadditivity: K_C(g ∘ f) ≤ K_C(g) + K_C(f) + O(1)
3. Functorial bound: K_D(F(f)) ≤ K_C(f) + K(F) for functor F: C → D

This module implements:
1. Finite category data structures
2. Category generators and relations
3. Categorical Kolmogorov complexity computation
4. Verification of invariance under equivalence
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
from itertools import product
import numpy as np


@dataclass
class FiniteCategory:
    """
    A finite category specified by:
    - A finite set of objects
    - A finite set of morphisms (each with source and target)
    - A composition table
    - Identity morphisms for each object

    Morphisms are identified by integer indices.
    """
    objects: list[str]
    morphisms: list[dict]  # [{name, source, target}, ...]
    composition: dict       # {(f_idx, g_idx): h_idx} where h = g ∘ f
    identities: dict        # {obj_name: morph_idx}

    def n_objects(self) -> int:
        return len(self.objects)

    def n_morphisms(self) -> int:
        return len(self.morphisms)

    def source(self, f_idx: int) -> str:
        return self.morphisms[f_idx]['source']

    def target(self, f_idx: int) -> str:
        return self.morphisms[f_idx]['target']

    def name(self, f_idx: int) -> str:
        return self.morphisms[f_idx]['name']

    def compose(self, f_idx: int, g_idx: int) -> Optional[int]:
        """Compose g ∘ f (f first, then g). Returns None if not composable."""
        if self.target(f_idx) != self.source(g_idx):
            return None
        return self.composition.get((f_idx, g_idx))

    def hom(self, source: str, target: str) -> list[int]:
        """Return indices of all morphisms from source to target."""
        return [i for i, m in enumerate(self.morphisms)
                if m['source'] == source and m['target'] == target]

    def verify_axioms(self) -> list[str]:
        """Verify category axioms. Returns list of violations."""
        violations = []

        # Check identities
        for obj in self.objects:
            if obj not in self.identities:
                violations.append(f"Missing identity for {obj}")
                continue
            id_idx = self.identities[obj]
            if self.source(id_idx) != obj or self.target(id_idx) != obj:
                violations.append(f"Identity for {obj} has wrong source/target")

        # Check identity laws: f ∘ id = f and id ∘ f = f
        for f_idx in range(len(self.morphisms)):
            src_id = self.identities.get(self.source(f_idx))
            tgt_id = self.identities.get(self.target(f_idx))
            if src_id is not None:
                result = self.compose(src_id, f_idx)
                if result != f_idx:
                    violations.append(
                        f"Left identity fails: id_{self.source(f_idx)} ; "
                        f"{self.name(f_idx)} = {result}, expected {f_idx}")
            if tgt_id is not None:
                result = self.compose(f_idx, tgt_id)
                if result != f_idx:
                    violations.append(
                        f"Right identity fails: {self.name(f_idx)} ; "
                        f"id_{self.target(f_idx)} = {result}, expected {f_idx}")

        # Check associativity: (h ∘ g) ∘ f = h ∘ (g ∘ f)
        n = len(self.morphisms)
        for f_idx in range(n):
            for g_idx in range(n):
                gf = self.compose(f_idx, g_idx)
                if gf is None:
                    continue
                for h_idx in range(n):
                    hg = self.compose(g_idx, h_idx)
                    hgf_left = self.compose(f_idx, h_idx) if hg is not None else None
                    # Wait, let me redo this properly
                    # h ∘ (g ∘ f)
                    h_gf = self.compose(gf, h_idx) if gf is not None else None
                    # (h ∘ g) ∘ f
                    hg = self.compose(g_idx, h_idx)
                    hg_f = self.compose(f_idx, hg) if hg is not None else None

                    if h_gf is not None and hg_f is not None:
                        if h_gf != hg_f:
                            violations.append(
                                f"Associativity fails: "
                                f"({self.name(h_idx)} ∘ {self.name(g_idx)}) ∘ "
                                f"{self.name(f_idx)} ≠ "
                                f"{self.name(h_idx)} ∘ ({self.name(g_idx)} ∘ "
                                f"{self.name(f_idx)})")

        return violations

    @classmethod
    def discrete(cls, objects: list[str]) -> 'FiniteCategory':
        """Discrete category: only identity morphisms."""
        morphisms = [{'name': f'id_{o}', 'source': o, 'target': o}
                     for o in objects]
        identities = {o: i for i, o in enumerate(objects)}
        composition = {}
        for i, o in enumerate(objects):
            composition[(i, i)] = i  # id ∘ id = id
        return cls(objects=objects, morphisms=morphisms,
                   composition=composition, identities=identities)

    @classmethod
    def arrow(cls) -> 'FiniteCategory':
        """The arrow category: 0 → 1 (two objects, one non-identity morphism)."""
        objects = ['0', '1']
        morphisms = [
            {'name': 'id_0', 'source': '0', 'target': '0'},
            {'name': 'id_1', 'source': '1', 'target': '1'},
            {'name': 'f', 'source': '0', 'target': '1'},
        ]
        identities = {'0': 0, '1': 1}
        composition = {
            (0, 0): 0,  # id_0 ∘ id_0 = id_0
            (1, 1): 1,  # id_1 ∘ id_1 = id_1
            (0, 2): 2,  # f ∘ id_0 = f
            (2, 1): 2,  # id_1 ∘ f = f
        }
        return cls(objects=objects, morphisms=morphisms,
                   composition=composition, identities=identities)

    @classmethod
    def triangle(cls) -> 'FiniteCategory':
        """
        The triangle category: 0 → 1 → 2 with 0 → 2 being the composite.
        Objects: {0, 1, 2}
        Non-identity morphisms: f: 0→1, g: 1→2, g∘f: 0→2
        """
        objects = ['0', '1', '2']
        morphisms = [
            {'name': 'id_0', 'source': '0', 'target': '0'},
            {'name': 'id_1', 'source': '1', 'target': '1'},
            {'name': 'id_2', 'source': '2', 'target': '2'},
            {'name': 'f', 'source': '0', 'target': '1'},
            {'name': 'g', 'source': '1', 'target': '2'},
            {'name': 'gf', 'source': '0', 'target': '2'},
        ]
        identities = {'0': 0, '1': 1, '2': 2}
        composition = {
            (0, 0): 0, (1, 1): 1, (2, 2): 2,
            (0, 3): 3, (3, 1): 3,  # f ∘ id = f = id ∘ f
            (1, 4): 4, (4, 2): 4,  # g ∘ id = g = id ∘ g
            (0, 5): 5, (5, 2): 5,  # gf ∘ id = gf = id ∘ gf
            (3, 4): 5,              # g ∘ f = gf
        }
        return cls(objects=objects, morphisms=morphisms,
                   composition=composition, identities=identities)

    @classmethod
    def cyclic_group(cls, n: int) -> 'FiniteCategory':
        """
        The cyclic group Z/nZ viewed as a category with one object.
        One object, n morphisms (group elements), composition is addition mod n.
        """
        objects = ['*']
        morphisms = [{'name': f'g^{i}', 'source': '*', 'target': '*'}
                     for i in range(n)]
        identities = {'*': 0}  # g^0 = identity
        composition = {}
        for i in range(n):
            for j in range(n):
                composition[(i, j)] = (i + j) % n
        return cls(objects=objects, morphisms=morphisms,
                   composition=composition, identities=identities)

    @classmethod
    def finite_set_category(cls, n: int) -> 'FiniteCategory':
        """
        Category of all functions between {0,...,n-1}.
        WARNING: Number of morphisms is n^n * n objects (huge for n > 3).
        For n=2: 4+4 = 8 morphisms. For n=3: 27+27+27 = 81 morphisms.
        Use only for small n.
        """
        if n > 3:
            raise ValueError(f"n={n} too large, would have {sum(n**n for _ in range(n))} morphisms")

        objects = [str(i) for i in range(n)]
        morphisms = []
        identities = {}

        # For each pair (source_set, target_set), enumerate all functions
        # In the category of sets, a morphism A → B is a function from A to B
        # For simplicity, we work with the *monoid* of endomorphisms on {0,...,n-1}
        # (a category with one object representing the set {0,...,n-1})
        objects = ['S']
        morphisms = []

        # Each endomorphism is a function {0,...,n-1} → {0,...,n-1}
        for f_tuple in product(range(n), repeat=n):
            name = ''.join(str(x) for x in f_tuple)
            morphisms.append({'name': name, 'source': 'S', 'target': 'S',
                              'function': f_tuple})

        identities = {'S': None}  # find identity
        for i, m in enumerate(morphisms):
            if m['function'] == tuple(range(n)):
                identities['S'] = i
                break

        composition = {}
        for i, f in enumerate(morphisms):
            for j, g in enumerate(morphisms):
                # g ∘ f: apply f first, then g
                composed = tuple(g['function'][f['function'][x]] for x in range(n))
                # Find this in morphisms list
                for k, h in enumerate(morphisms):
                    if h['function'] == composed:
                        composition[(i, j)] = k
                        break

        return cls(objects=objects, morphisms=morphisms,
                   composition=composition, identities=identities)


# ─── Categorical Kolmogorov Complexity ───────────────────────────────────────

@dataclass
class CategoryGenerators:
    """
    A presentation of a category by generators and relations.

    Generators are a subset of morphisms from which all others can be
    obtained by composition. The complexity of a morphism is the length
    of the shortest composition sequence using generators.
    """
    category: FiniteCategory
    generators: list[int]  # indices of generator morphisms

    def shortest_expression(self, target_idx: int) -> Optional[list[int]]:
        """
        Find the shortest sequence of generators whose composition equals
        the target morphism. This is categorical Kolmogorov complexity.

        Uses BFS by expression length. At each level k, we compute all
        morphisms expressible as a composition of k generators.
        """
        # Level 0: identities
        reachable = {}  # morph_idx -> length
        for obj, id_idx in self.category.identities.items():
            reachable[id_idx] = 0

        if target_idx in reachable:
            return []

        # Level 1: generators
        for g in self.generators:
            if g not in reachable:
                reachable[g] = 1

        if target_idx in reachable:
            return [target_idx]

        # BFS by composing known morphisms with generators
        max_len = len(self.category.morphisms) + 1  # upper bound
        for length in range(2, max_len):
            new_found = {}
            # Compose everything at level (length-1) with generators
            for m_idx, m_len in list(reachable.items()):
                if m_len != length - 1:
                    continue
                for g in self.generators:
                    # m ∘ g (g first, then m)
                    result = self.category.compose(g, m_idx)
                    if result is not None and result not in reachable and result not in new_found:
                        new_found[result] = length

                    # g ∘ m (m first, then g)
                    result = self.category.compose(m_idx, g)
                    if result is not None and result not in reachable and result not in new_found:
                        new_found[result] = length

            if not new_found:
                break  # no new morphisms found

            reachable.update(new_found)

            if target_idx in reachable:
                return [0] * reachable[target_idx]  # placeholder list of correct length

        return None  # unreachable

    def complexity(self, target_idx: int) -> int:
        """
        Categorical Kolmogorov complexity: length of shortest generator sequence.
        Returns -1 if target is unreachable.
        """
        # Identity morphisms have complexity 0
        if target_idx in self.category.identities.values():
            return 0

        seq = self.shortest_expression(target_idx)
        if seq is None:
            return -1
        return len(seq)

    def all_complexities(self) -> dict:
        """Compute complexity of every morphism in the category."""
        return {i: self.complexity(i) for i in range(len(self.category.morphisms))}


def find_minimal_generators(cat: FiniteCategory) -> list[int]:
    """
    Find a minimal generating set for a finite category.

    Strategy: start with all non-identity morphisms as candidates.
    Iteratively remove any morphism that can be expressed as a composition
    of *other* candidates (excluding identity compositions).

    For groups (single-object categories), we find a minimal generating set
    of the group using a greedy approach.
    """
    n = len(cat.morphisms)
    identity_set = set(cat.identities.values())
    non_identity = [i for i in range(n) if i not in identity_set]

    if not non_identity:
        return []

    # Greedy approach: start with smallest set that generates everything
    # Try single generators first, then pairs, etc.
    from itertools import combinations

    all_morphs = set(range(n))

    for size in range(1, len(non_identity) + 1):
        for gen_combo in combinations(non_identity, size):
            gen_set = list(gen_combo)
            # Check if this generates everything
            reachable = set(identity_set)  # identities are always reachable
            reachable.update(gen_set)
            changed = True
            while changed:
                changed = False
                new = set()
                for a in reachable:
                    for b in reachable:
                        result = cat.compose(a, b)
                        if result is not None and result not in reachable:
                            new.add(result)
                            changed = True
                reachable.update(new)

            if reachable == all_morphs:
                return gen_set

    return non_identity  # fallback: all non-identity morphisms


def categorical_kolmogorov(cat: FiniteCategory) -> dict:
    """
    Compute categorical Kolmogorov complexity for all morphisms
    using the minimal generator set.
    """
    generators = find_minimal_generators(cat)
    gen_system = CategoryGenerators(cat, generators)
    complexities = gen_system.all_complexities()

    return {
        'generators': generators,
        'generator_names': [cat.name(g) for g in generators],
        'complexities': complexities,
        'complexity_by_name': {cat.name(i): c for i, c in complexities.items()},
        'max_complexity': max(complexities.values()),
        'mean_complexity': np.mean(list(complexities.values())),
    }


# ─── Functors and Invariance ────────────────────────────────────────────────

@dataclass
class Functor:
    """
    A functor F: C → D between finite categories.
    Specified by mappings on objects and morphisms.
    """
    source: FiniteCategory
    target: FiniteCategory
    object_map: dict       # {src_obj: tgt_obj}
    morphism_map: dict     # {src_morph_idx: tgt_morph_idx}

    def verify(self) -> list[str]:
        """Verify functor axioms."""
        violations = []

        # Check identity preservation: F(id_A) = id_{F(A)}
        for obj, id_idx in self.source.identities.items():
            f_obj = self.object_map[obj]
            f_id = self.morphism_map[id_idx]
            expected_id = self.target.identities[f_obj]
            if f_id != expected_id:
                violations.append(
                    f"Identity not preserved: F(id_{obj}) = "
                    f"{self.target.name(f_id)}, expected id_{f_obj}")

        # Check composition preservation: F(g ∘ f) = F(g) ∘ F(f)
        for (f_idx, g_idx), h_idx in self.source.composition.items():
            f_f = self.morphism_map[f_idx]
            f_g = self.morphism_map[g_idx]
            f_h = self.morphism_map[h_idx]

            composed = self.target.compose(f_f, f_g)
            if composed != f_h:
                violations.append(
                    f"Composition not preserved: "
                    f"F({self.source.name(g_idx)} ∘ {self.source.name(f_idx)}) = "
                    f"{self.target.name(f_h)}, but "
                    f"F({self.source.name(g_idx)}) ∘ F({self.source.name(f_idx)}) = "
                    f"{self.target.name(composed) if composed is not None else 'undefined'}")

        return violations


def verify_complexity_invariance(cat1: FiniteCategory, cat2: FiniteCategory,
                                  functor: Functor) -> dict:
    """
    Verify that categorical Kolmogorov complexity is approximately preserved
    by a functor (especially an equivalence).

    For an equivalence F: C → D, we expect:
        |K_C(f) - K_D(F(f))| ≤ constant

    for all morphisms f in C.
    """
    kc1 = categorical_kolmogorov(cat1)
    kc2 = categorical_kolmogorov(cat2)

    differences = {}
    for f_idx, k1 in kc1['complexities'].items():
        f_image = functor.morphism_map.get(f_idx)
        if f_image is not None:
            k2 = kc2['complexities'].get(f_image, -1)
            differences[cat1.name(f_idx)] = {
                'K_C': k1,
                'K_D': k2,
                'diff': abs(k1 - k2),
            }

    max_diff = max(d['diff'] for d in differences.values()) if differences else 0

    return {
        'differences': differences,
        'max_difference': max_diff,
        'invariance_holds': max_diff <= 2,  # should be bounded by a constant
    }
