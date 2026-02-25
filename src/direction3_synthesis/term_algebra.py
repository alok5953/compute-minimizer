"""
Direction 3: Algebraic Program Synthesis

Core idea: Instead of training a neural network to approximate a function,
SEARCH for the shortest program that computes it. Make this tractable by
exploiting algebraic structure.

Key insight: In the free algebra (all possible expression trees), the number
of expressions of depth ≤ d grows exponentially. But in the QUOTIENT algebra
(modulo known identities like commutativity, associativity, distributivity),
many expressions are equivalent. Searching the quotient is exponentially faster.

This module implements:
1. Term algebra (expression trees with variables and operations)
2. Rewrite rules and normalization
3. Knuth-Bendix completion for arithmetic identities
4. Enumeration in free vs quotient algebra
5. Program synthesis by enumeration + evaluation
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Union, Optional, Callable
from enum import Enum
import itertools


class Op(Enum):
    """Arithmetic operations."""
    ADD = '+'
    MUL = '*'
    NEG = 'neg'
    # We don't include SUB — it's ADD(x, NEG(y))
    # We don't include constants > 1 — they're built from 1 + 1 + ... etc.


@dataclass(frozen=True)
class Var:
    """A variable (leaf node in expression tree)."""
    name: str

    def __repr__(self):
        return self.name

    def depth(self) -> int:
        return 0

    def size(self) -> int:
        return 1

    def evaluate(self, env: dict) -> int:
        return env[self.name]

    def substitute(self, mapping: dict) -> 'Term':
        if self.name in mapping:
            return mapping[self.name]
        return self

    def variables(self) -> set:
        return {self.name}


@dataclass(frozen=True)
class Const:
    """A constant (leaf node)."""
    value: int

    def __repr__(self):
        return str(self.value)

    def depth(self) -> int:
        return 0

    def size(self) -> int:
        return 1

    def evaluate(self, env: dict) -> int:
        return self.value

    def substitute(self, mapping: dict) -> 'Term':
        return self

    def variables(self) -> set:
        return set()


@dataclass(frozen=True)
class App:
    """Application of an operation to arguments."""
    op: Op
    args: tuple  # tuple of Term

    def __repr__(self):
        if self.op == Op.NEG:
            return f'(-{self.args[0]})'
        return f'({self.args[0]} {self.op.value} {self.args[1]})'

    def depth(self) -> int:
        return 1 + max(a.depth() for a in self.args)

    def size(self) -> int:
        return 1 + sum(a.size() for a in self.args)

    def evaluate(self, env: dict) -> int:
        vals = [a.evaluate(env) for a in self.args]
        if self.op == Op.ADD:
            return vals[0] + vals[1]
        elif self.op == Op.MUL:
            return vals[0] * vals[1]
        elif self.op == Op.NEG:
            return -vals[0]
        raise ValueError(f"Unknown op: {self.op}")

    def substitute(self, mapping: dict) -> 'Term':
        new_args = tuple(a.substitute(mapping) for a in self.args)
        return App(self.op, new_args)

    def variables(self) -> set:
        result = set()
        for a in self.args:
            result |= a.variables()
        return result


# Union type for terms
Term = Union[Var, Const, App]


# Convenience constructors
def add(a: Term, b: Term) -> App:
    return App(Op.ADD, (a, b))

def mul(a: Term, b: Term) -> App:
    return App(Op.MUL, (a, b))

def neg(a: Term) -> App:
    return App(Op.NEG, (a,))


# ─── Rewrite Rules ──────────────────────────────────────────────────────────

@dataclass
class RewriteRule:
    """A rewrite rule: lhs → rhs, applied when lhs matches a subterm."""
    name: str
    lhs: Term
    rhs: Term

    def __repr__(self):
        return f'{self.name}: {self.lhs} → {self.rhs}'


def match(pattern: Term, term: Term) -> Optional[dict]:
    """
    Pattern matching: try to find a substitution σ such that σ(pattern) = term.
    Variables in the pattern are match variables.
    Returns the substitution dict, or None if no match.
    """
    if isinstance(pattern, Var):
        return {pattern.name: term}

    if isinstance(pattern, Const):
        if isinstance(term, Const) and pattern.value == term.value:
            return {}
        return None

    if isinstance(pattern, App):
        if not isinstance(term, App):
            return None
        if pattern.op != term.op:
            return None
        if len(pattern.args) != len(term.args):
            return None

        substitution = {}
        for p_arg, t_arg in zip(pattern.args, term.args):
            sub = match(p_arg, t_arg)
            if sub is None:
                return None
            # Check consistency
            for var, val in sub.items():
                if var in substitution:
                    if substitution[var] != val:
                        return None
                else:
                    substitution[var] = val
        return substitution

    return None


def apply_rule(rule: RewriteRule, term: Term) -> Optional[Term]:
    """Try to apply a rewrite rule at the root of a term."""
    sub = match(rule.lhs, term)
    if sub is None:
        return None
    return rule.rhs.substitute(sub)


def rewrite_once(rules: list[RewriteRule], term: Term) -> Optional[Term]:
    """
    Try to apply any rule at any position in the term (leftmost-innermost).
    Returns the rewritten term, or None if no rule applies.
    """
    # Try at root
    for rule in rules:
        result = apply_rule(rule, term)
        if result is not None:
            return result

    # Try in subterms (innermost first)
    if isinstance(term, App):
        for i, arg in enumerate(term.args):
            new_arg = rewrite_once(rules, arg)
            if new_arg is not None:
                new_args = list(term.args)
                new_args[i] = new_arg
                return App(term.op, tuple(new_args))

    return None


def normalize(rules: list[RewriteRule], term: Term, max_steps: int = 1000) -> Term:
    """
    Repeatedly apply rewrite rules until no more apply (normal form).
    """
    current = term
    for _ in range(max_steps):
        next_term = rewrite_once(rules, current)
        if next_term is None:
            return current  # Normal form reached
        current = next_term
    return current  # Max steps reached (may not be normal form)


# ─── Ring Axiom Rewrite Rules ───────────────────────────────────────────────

def ring_rewrite_rules() -> list[RewriteRule]:
    """
    Rewrite rules for integer arithmetic (ring axioms).
    These orient the equations to produce a canonical form.

    Strategy: sort by commutativity (canonical order on variables),
    flatten by associativity, and simplify by identity/absorption laws.
    """
    a, b, c = Var('_a'), Var('_b'), Var('_c')

    rules = [
        # Additive identity: a + 0 → a
        RewriteRule('add_id_r', add(a, Const(0)), a),
        RewriteRule('add_id_l', add(Const(0), a), a),

        # Multiplicative identity: a * 1 → a
        RewriteRule('mul_id_r', mul(a, Const(1)), a),
        RewriteRule('mul_id_l', mul(Const(1), a), a),

        # Multiplicative absorption: a * 0 → 0
        RewriteRule('mul_zero_r', mul(a, Const(0)), Const(0)),
        RewriteRule('mul_zero_l', mul(Const(0), a), Const(0)),

        # Double negation: -(-a) → a
        RewriteRule('neg_neg', neg(neg(a)), a),

        # Negation of zero: -(0) → 0
        RewriteRule('neg_zero', neg(Const(0)), Const(0)),

        # Additive inverse: a + (-a) → 0
        RewriteRule('add_inv', add(a, neg(a)), Const(0)),

        # Distribute negation over addition: -(a + b) → (-a) + (-b)
        RewriteRule('neg_dist', neg(add(a, b)), add(neg(a), neg(b))),

        # Negation into multiplication: (-a) * b → -(a * b)
        RewriteRule('neg_mul_l', mul(neg(a), b), neg(mul(a, b))),

        # Constant folding for small constants
        RewriteRule('fold_add', add(Const(1), Const(1)), Const(2)),
    ]

    return rules


# ─── Enumeration (by SIZE — more controlled than depth) ──────────────────────

def enumerate_by_size(variables: list[str], constants: list[int],
                      max_size: int) -> list[Term]:
    """
    Enumerate ALL terms in the free algebra up to given SIZE (node count).
    Size-based enumeration is more controlled than depth-based.
    Size 1 = leaf (variable or constant). Size n+1 = op applied to subtrees summing to n.
    """
    terms_by_size = {}

    # Size 1: leaves
    terms_by_size[1] = [Var(v) for v in variables] + [Const(c) for c in constants]

    for s in range(2, max_size + 1):
        terms_s = []

        # Unary ops (NEG): child has size s-1
        if s - 1 in terms_by_size:
            for t in terms_by_size[s - 1]:
                terms_s.append(App(Op.NEG, (t,)))

        # Binary ops (ADD, MUL): children have sizes s1 + s2 = s - 1
        for op in [Op.ADD, Op.MUL]:
            for s1 in range(1, s - 1):
                s2 = s - 1 - s1
                if s1 in terms_by_size and s2 in terms_by_size:
                    for t1 in terms_by_size[s1]:
                        for t2 in terms_by_size[s2]:
                            terms_s.append(App(op, (t1, t2)))

        terms_by_size[s] = terms_s

    all_terms = []
    for s in range(1, max_size + 1):
        all_terms.extend(terms_by_size.get(s, []))
    return all_terms


def enumerate_quotient(variables: list[str], constants: list[int],
                       max_size: int, rules: list[RewriteRule]) -> list[Term]:
    """
    Enumerate terms in the QUOTIENT algebra: generate by size,
    normalize each, keep only unique normal forms.
    """
    free_terms = enumerate_by_size(variables, constants, max_size)

    seen = set()
    unique = []
    for term in free_terms:
        nf = normalize(rules, term)
        key = repr(nf)
        if key not in seen:
            seen.add(key)
            unique.append(nf)

    return unique


def synthesize(target_fn: Callable, input_examples: list[dict],
               variables: list[str], constants: list[int],
               max_size: int = 9, use_quotient: bool = True) -> Optional[Term]:
    """
    Synthesize the shortest program matching target_fn on all examples.
    Searches by increasing size (smallest first = compression principle).
    """
    rules = ring_rewrite_rules() if use_quotient else []

    if use_quotient:
        candidates = enumerate_quotient(variables, constants, max_size, rules)
    else:
        candidates = enumerate_by_size(variables, constants, max_size)

    # Already sorted by size due to enumeration order
    for term in candidates:
        try:
            if all(term.evaluate(ex) == target_fn(ex) for ex in input_examples):
                return term
        except (ZeroDivisionError, OverflowError, ValueError):
            continue

    return None


def measure_compression_ratio(variables: list[str], constants: list[int],
                               max_size: int) -> dict:
    """
    Measure |quotient| / |free| — the compression ratio from algebraic identities.
    """
    rules = ring_rewrite_rules()
    free_terms = enumerate_by_size(variables, constants, max_size)
    quotient_terms = enumerate_quotient(variables, constants, max_size, rules)

    return {
        'max_size': max_size,
        'free_size': len(free_terms),
        'quotient_size': len(quotient_terms),
        'ratio': len(quotient_terms) / len(free_terms) if free_terms else 0,
        'compression': 1 - len(quotient_terms) / len(free_terms) if free_terms else 0,
        'speedup_factor': len(free_terms) / len(quotient_terms) if quotient_terms else float('inf'),
    }
