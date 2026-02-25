"""
Direction 3 Extension: List Processing Synthesis

Extends algebraic program synthesis from arithmetic to list processing.
Operations: cons, head, tail, map, fold, reverse, append, filter
Identities: map-map fusion, filter-filter fusion, append associativity, etc.

Key insight: The identities of functional programming (e.g. map f . map g = map (f.g))
create equivalence classes in the term algebra. Searching the quotient is
exponentially faster than searching the free algebra.

This is Problem 4.6 from the research document.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Union, Optional, Callable, Any
from enum import Enum
import itertools


# ─── Types ──────────────────────────────────────────────────────────────────

class LType(Enum):
    """Simple type system for list operations."""
    INT = 'Int'
    LIST = 'List[Int]'
    FUNC = 'Int -> Int'        # int-to-int function
    PRED = 'Int -> Bool'       # predicate


class LOp(Enum):
    """List operations."""
    # Constructors
    NIL = 'nil'          # -> List
    CONS = 'cons'        # Int, List -> List

    # Destructors
    HEAD = 'head'        # List -> Int
    TAIL = 'tail'        # List -> List

    # Higher-order
    MAP = 'map'          # (Int -> Int), List -> List
    FILTER = 'filter'    # (Int -> Bool), List -> List
    FOLDL = 'foldl'      # (Int, Int -> Int), Int, List -> Int

    # Structural
    REVERSE = 'reverse'  # List -> List
    APPEND = 'append'    # List, List -> List
    LENGTH = 'length'    # List -> Int
    SUM = 'sum'          # List -> Int

    # Arithmetic (reuse from term_algebra but inline for self-containment)
    ADD = '+'
    MUL = '*'
    NEG = 'neg'
    SUCC = 'succ'        # +1
    DOUBLE = 'double'    # *2
    SQUARE = 'square'    # x^2
    EVEN = 'even?'       # predicate: is even
    POS = 'pos?'         # predicate: is positive


# ─── Term AST ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class LVar:
    """A variable."""
    name: str

    def __repr__(self):
        return self.name

    def size(self) -> int:
        return 1

    def evaluate(self, env: dict) -> Any:
        return env[self.name]

    def variables(self) -> set:
        return {self.name}


@dataclass(frozen=True)
class LConst:
    """A constant (integer or empty list)."""
    value: Any  # int or []

    def __repr__(self):
        return str(self.value)

    def size(self) -> int:
        return 1

    def evaluate(self, env: dict) -> Any:
        return self.value

    def variables(self) -> set:
        return set()


@dataclass(frozen=True)
class LApp:
    """Application of an operation."""
    op: LOp
    args: tuple  # tuple of LTerm

    def __repr__(self):
        if self.op in (LOp.ADD, LOp.MUL):
            return f"({self.args[0]} {self.op.value} {self.args[1]})"
        if not self.args:
            return self.op.value
        arg_strs = ", ".join(str(a) for a in self.args)
        return f"{self.op.value}({arg_strs})"

    def size(self) -> int:
        return 1 + sum(a.size() for a in self.args)

    def evaluate(self, env: dict) -> Any:
        # Evaluate arguments first
        vals = [a.evaluate(env) for a in self.args]

        if self.op == LOp.NIL:
            return []
        elif self.op == LOp.CONS:
            return [vals[0]] + vals[1]
        elif self.op == LOp.HEAD:
            return vals[0][0] if vals[0] else 0
        elif self.op == LOp.TAIL:
            return vals[0][1:] if vals[0] else []
        elif self.op == LOp.REVERSE:
            return list(reversed(vals[0]))
        elif self.op == LOp.APPEND:
            return vals[0] + vals[1]
        elif self.op == LOp.LENGTH:
            return len(vals[0])
        elif self.op == LOp.SUM:
            return sum(vals[0])
        elif self.op == LOp.ADD:
            return vals[0] + vals[1]
        elif self.op == LOp.MUL:
            return vals[0] * vals[1]
        elif self.op == LOp.NEG:
            return -vals[0]
        elif self.op == LOp.SUCC:
            return vals[0] + 1
        elif self.op == LOp.DOUBLE:
            return vals[0] * 2
        elif self.op == LOp.SQUARE:
            return vals[0] ** 2
        elif self.op == LOp.MAP:
            func = vals[0]  # should be a callable
            lst = vals[1]
            return [func(x) for x in lst]
        elif self.op == LOp.FILTER:
            pred = vals[0]  # should be a callable
            lst = vals[1]
            return [x for x in lst if pred(x)]
        elif self.op == LOp.FOLDL:
            func = vals[0]
            acc = vals[1]
            lst = vals[2]
            for x in lst:
                acc = func(acc, x)
            return acc
        elif self.op == LOp.EVEN:
            return vals[0] % 2 == 0
        elif self.op == LOp.POS:
            return vals[0] > 0

        raise ValueError(f"Unknown op: {self.op}")

    def variables(self) -> set:
        result = set()
        for a in self.args:
            result |= a.variables()
        return result


# Union type
LTerm = Union[LVar, LConst, LApp]


# ─── Built-in Functions (as first-class values) ────────────────────────────

BUILTINS = {
    'succ': lambda x: x + 1,
    'double': lambda x: x * 2,
    'square': lambda x: x ** 2,
    'negate': lambda x: -x,
    'even?': lambda x: x % 2 == 0,
    'pos?': lambda x: x > 0,
    'add': lambda a, b: a + b,
    'mul': lambda a, b: a * b,
}


# ─── Rewrite Rules for Lists ──────────────────────────────────────────────

@dataclass
class LRewriteRule:
    """A rewrite rule for list terms."""
    name: str
    matches: Callable[[LTerm], Optional[LTerm]]  # function-based matching

    def apply(self, term: LTerm) -> Optional[LTerm]:
        return self.matches(term)


def list_rewrite_rules() -> list[LRewriteRule]:
    """
    Algebraic identities for list operations.
    These are the key identities that make quotient search faster.
    """
    rules = []

    # 1. map-map fusion: map(f, map(g, xs)) -> map(f.g, xs)
    # (We handle this structurally since we don't have full lambda calculus)
    def map_map_fusion(term):
        if (isinstance(term, LApp) and term.op == LOp.MAP
                and len(term.args) == 2
                and isinstance(term.args[1], LApp)
                and term.args[1].op == LOp.MAP):
            # map(f, map(g, xs)) — mark as reducible
            # In our simplified setting, we just normalize to the inner form
            # (since we can't compose arbitrary functions, we flag it as redundant)
            return None  # Can't simplify without function composition
        return None
    rules.append(LRewriteRule('map_map', map_map_fusion))

    # 2. reverse(reverse(xs)) -> xs
    def rev_rev(term):
        if (isinstance(term, LApp) and term.op == LOp.REVERSE
                and len(term.args) == 1
                and isinstance(term.args[0], LApp)
                and term.args[0].op == LOp.REVERSE):
            return term.args[0].args[0]
        return None
    rules.append(LRewriteRule('rev_rev', rev_rev))

    # 3. append(xs, nil) -> xs
    def append_nil_r(term):
        if (isinstance(term, LApp) and term.op == LOp.APPEND
                and len(term.args) == 2
                and isinstance(term.args[1], LConst)
                and term.args[1].value == []):
            return term.args[0]
        return None
    rules.append(LRewriteRule('append_nil_r', append_nil_r))

    # 4. append(nil, xs) -> xs
    def append_nil_l(term):
        if (isinstance(term, LApp) and term.op == LOp.APPEND
                and len(term.args) == 2
                and isinstance(term.args[0], LConst)
                and term.args[0].value == []):
            return term.args[1]
        return None
    rules.append(LRewriteRule('append_nil_l', append_nil_l))

    # 5. head(cons(x, xs)) -> x
    def head_cons(term):
        if (isinstance(term, LApp) and term.op == LOp.HEAD
                and len(term.args) == 1
                and isinstance(term.args[0], LApp)
                and term.args[0].op == LOp.CONS):
            return term.args[0].args[0]
        return None
    rules.append(LRewriteRule('head_cons', head_cons))

    # 6. tail(cons(x, xs)) -> xs
    def tail_cons(term):
        if (isinstance(term, LApp) and term.op == LOp.TAIL
                and len(term.args) == 1
                and isinstance(term.args[0], LApp)
                and term.args[0].op == LOp.CONS):
            return term.args[0].args[1]
        return None
    rules.append(LRewriteRule('tail_cons', tail_cons))

    # 7. length(nil) -> 0
    def length_nil(term):
        if (isinstance(term, LApp) and term.op == LOp.LENGTH
                and len(term.args) == 1
                and isinstance(term.args[0], LConst)
                and term.args[0].value == []):
            return LConst(0)
        return None
    rules.append(LRewriteRule('length_nil', length_nil))

    # 8. sum(nil) -> 0
    def sum_nil(term):
        if (isinstance(term, LApp) and term.op == LOp.SUM
                and len(term.args) == 1
                and isinstance(term.args[0], LConst)
                and term.args[0].value == []):
            return LConst(0)
        return None
    rules.append(LRewriteRule('sum_nil', sum_nil))

    # 9. map(f, nil) -> nil
    def map_nil(term):
        if (isinstance(term, LApp) and term.op == LOp.MAP
                and len(term.args) == 2
                and isinstance(term.args[1], LConst)
                and term.args[1].value == []):
            return LConst([])
        return None
    rules.append(LRewriteRule('map_nil', map_nil))

    # 10. filter(p, nil) -> nil
    def filter_nil(term):
        if (isinstance(term, LApp) and term.op == LOp.FILTER
                and len(term.args) == 2
                and isinstance(term.args[1], LConst)
                and term.args[1].value == []):
            return LConst([])
        return None
    rules.append(LRewriteRule('filter_nil', filter_nil))

    # 11. reverse(nil) -> nil
    def rev_nil(term):
        if (isinstance(term, LApp) and term.op == LOp.REVERSE
                and len(term.args) == 1
                and isinstance(term.args[0], LConst)
                and term.args[0].value == []):
            return LConst([])
        return None
    rules.append(LRewriteRule('rev_nil', rev_nil))

    # 12. neg(neg(x)) -> x
    def neg_neg(term):
        if (isinstance(term, LApp) and term.op == LOp.NEG
                and len(term.args) == 1
                and isinstance(term.args[0], LApp)
                and term.args[0].op == LOp.NEG):
            return term.args[0].args[0]
        return None
    rules.append(LRewriteRule('neg_neg', neg_neg))

    return rules


def l_rewrite_once(rules: list[LRewriteRule], term: LTerm) -> Optional[LTerm]:
    """Try to apply any rule at any position (leftmost-innermost)."""
    # Try at root
    for rule in rules:
        result = rule.apply(term)
        if result is not None:
            return result

    # Try in subterms
    if isinstance(term, LApp):
        for i, arg in enumerate(term.args):
            new_arg = l_rewrite_once(rules, arg)
            if new_arg is not None:
                new_args = list(term.args)
                new_args[i] = new_arg
                return LApp(term.op, tuple(new_args))

    return None


def l_normalize(rules: list[LRewriteRule], term: LTerm, max_steps: int = 100) -> LTerm:
    """Normalize a list term under rewrite rules."""
    current = term
    for _ in range(max_steps):
        next_term = l_rewrite_once(rules, current)
        if next_term is None:
            return current
        current = next_term
    return current


# ─── Enumeration ──────────────────────────────────────────────────────────

def enumerate_list_terms(list_vars: list[str], int_vars: list[str],
                         func_names: list[str], pred_names: list[str],
                         max_size: int) -> list[LTerm]:
    """
    Enumerate list-processing terms by size.

    We separate terms by type:
    - list_terms: terms that produce lists
    - int_terms: terms that produce ints
    - func_terms: function constants (succ, double, square, negate)
    - pred_terms: predicate constants (even?, pos?)
    """
    list_by_size = {}  # size -> list of list-producing terms
    int_by_size = {}   # size -> list of int-producing terms

    # Size 1: leaves
    list_by_size[1] = [LVar(v) for v in list_vars] + [LConst([])]
    int_by_size[1] = [LVar(v) for v in int_vars] + [LConst(0), LConst(1)]

    # Function/predicate atoms (size 1 each)
    func_atoms = {name: LConst(BUILTINS[name]) for name in func_names if name in BUILTINS}
    pred_atoms = {name: LConst(BUILTINS[name]) for name in pred_names if name in BUILTINS}

    all_terms = []
    all_terms.extend(list_by_size[1])
    all_terms.extend(int_by_size[1])

    for s in range(2, max_size + 1):
        list_s = []
        int_s = []

        # ── List-producing operations ──

        # reverse(list) — size = 1 + child_size
        child_size = s - 1
        if child_size in list_by_size:
            for t in list_by_size[child_size]:
                list_s.append(LApp(LOp.REVERSE, (t,)))

        # tail(list) — size = 1 + child_size
        if child_size in list_by_size:
            for t in list_by_size[child_size]:
                list_s.append(LApp(LOp.TAIL, (t,)))

        # cons(int, list) — size = 1 + s1 + s2
        for s1 in range(1, s - 1):
            s2 = s - 1 - s1
            if s1 in int_by_size and s2 in list_by_size:
                for t1 in int_by_size[s1]:
                    for t2 in list_by_size[s2]:
                        list_s.append(LApp(LOp.CONS, (t1, t2)))

        # append(list, list) — size = 1 + s1 + s2
        for s1 in range(1, s - 1):
            s2 = s - 1 - s1
            if s1 in list_by_size and s2 in list_by_size:
                for t1 in list_by_size[s1]:
                    for t2 in list_by_size[s2]:
                        list_s.append(LApp(LOp.APPEND, (t1, t2)))

        # map(func, list) — func is size 1, list is size s-2
        if s >= 3:
            list_child_size = s - 2  # 1 for op + 1 for func atom + rest for list
            if list_child_size in list_by_size:
                for fname, fatom in func_atoms.items():
                    for t in list_by_size[list_child_size]:
                        list_s.append(LApp(LOp.MAP, (fatom, t)))

        # filter(pred, list) — pred is size 1, list is size s-2
        if s >= 3:
            list_child_size = s - 2
            if list_child_size in list_by_size:
                for pname, patom in pred_atoms.items():
                    for t in list_by_size[list_child_size]:
                        list_s.append(LApp(LOp.FILTER, (patom, t)))

        # ── Int-producing operations ──

        # head(list)
        if child_size in list_by_size:
            for t in list_by_size[child_size]:
                int_s.append(LApp(LOp.HEAD, (t,)))

        # length(list)
        if child_size in list_by_size:
            for t in list_by_size[child_size]:
                int_s.append(LApp(LOp.LENGTH, (t,)))

        # sum(list)
        if child_size in list_by_size:
            for t in list_by_size[child_size]:
                int_s.append(LApp(LOp.SUM, (t,)))

        # neg(int)
        if child_size in int_by_size:
            for t in int_by_size[child_size]:
                int_s.append(LApp(LOp.NEG, (t,)))

        # succ(int)
        if child_size in int_by_size:
            for t in int_by_size[child_size]:
                int_s.append(LApp(LOp.SUCC, (t,)))

        # double(int)
        if child_size in int_by_size:
            for t in int_by_size[child_size]:
                int_s.append(LApp(LOp.DOUBLE, (t,)))

        # square(int)
        if child_size in int_by_size:
            for t in int_by_size[child_size]:
                int_s.append(LApp(LOp.SQUARE, (t,)))

        # add(int, int)
        for s1 in range(1, s - 1):
            s2 = s - 1 - s1
            if s1 in int_by_size and s2 in int_by_size:
                for t1 in int_by_size[s1]:
                    for t2 in int_by_size[s2]:
                        int_s.append(LApp(LOp.ADD, (t1, t2)))

        # mul(int, int)
        for s1 in range(1, s - 1):
            s2 = s - 1 - s1
            if s1 in int_by_size and s2 in int_by_size:
                for t1 in int_by_size[s1]:
                    for t2 in int_by_size[s2]:
                        int_s.append(LApp(LOp.MUL, (t1, t2)))

        # foldl(func, int, list) — func is size 1, int + list share remaining
        if s >= 4:
            for s1 in range(1, s - 2):
                s2 = s - 2 - s1  # 1 for op + 1 for func + s1 for init + s2 for list
                if s1 in int_by_size and s2 in list_by_size:
                    for fname in ['add', 'mul']:
                        if fname in BUILTINS:
                            fatom = LConst(BUILTINS[fname])
                            for t1 in int_by_size[s1]:
                                for t2 in list_by_size[s2]:
                                    int_s.append(LApp(LOp.FOLDL, (fatom, t1, t2)))

        if list_s:
            list_by_size[s] = list_s
        if int_s:
            int_by_size[s] = int_s
        all_terms.extend(list_s)
        all_terms.extend(int_s)

    return all_terms


def enumerate_list_quotient(list_vars: list[str], int_vars: list[str],
                            func_names: list[str], pred_names: list[str],
                            max_size: int) -> list[LTerm]:
    """Enumerate in quotient algebra: normalize + deduplicate."""
    rules = list_rewrite_rules()
    free_terms = enumerate_list_terms(list_vars, int_vars, func_names, pred_names, max_size)

    seen = set()
    unique = []
    for term in free_terms:
        nf = l_normalize(rules, term)
        key = repr(nf)
        if key not in seen:
            seen.add(key)
            unique.append(nf)

    return unique


def list_synthesize(target_fn: Callable, input_examples: list[dict],
                    list_vars: list[str], int_vars: list[str],
                    func_names: list[str] = None,
                    pred_names: list[str] = None,
                    max_size: int = 7,
                    use_quotient: bool = True) -> Optional[LTerm]:
    """
    Synthesize a list-processing program matching target_fn on examples.
    """
    if func_names is None:
        func_names = ['succ', 'double', 'square', 'negate']
    if pred_names is None:
        pred_names = ['even?', 'pos?']

    if use_quotient:
        candidates = enumerate_list_quotient(list_vars, int_vars, func_names,
                                              pred_names, max_size)
    else:
        candidates = enumerate_list_terms(list_vars, int_vars, func_names,
                                           pred_names, max_size)

    for term in candidates:
        try:
            if all(term.evaluate(ex) == target_fn(ex) for ex in input_examples):
                return term
        except (IndexError, TypeError, ZeroDivisionError, OverflowError):
            continue

    return None


def list_compression_ratio(list_vars, int_vars, func_names, pred_names,
                           max_size) -> dict:
    """Measure compression ratio for list operations."""
    free = enumerate_list_terms(list_vars, int_vars, func_names, pred_names, max_size)
    quotient = enumerate_list_quotient(list_vars, int_vars, func_names, pred_names, max_size)

    return {
        'max_size': max_size,
        'free_size': len(free),
        'quotient_size': len(quotient),
        'ratio': len(quotient) / len(free) if free else 0,
        'compression': 1 - len(quotient) / len(free) if free else 0,
        'speedup': len(free) / len(quotient) if quotient else float('inf'),
    }


# ─── Experiments ──────────────────────────────────────────────────────────

def experiment_compression():
    """Measure compression from list rewrite rules."""
    print("=" * 70)
    print("EXPERIMENT: List Algebra Compression Ratios")
    print("=" * 70)
    print()

    list_vars = ['xs']
    int_vars = ['n']
    func_names = ['succ', 'double']
    pred_names = ['even?']

    print(f"{'Size':>6} {'Free':>10} {'Quotient':>10} {'Compression':>12} {'Speedup':>10}")
    print("-" * 52)

    for max_size in range(1, 7):
        result = list_compression_ratio(list_vars, int_vars, func_names,
                                        pred_names, max_size)
        print(f"{max_size:>6} {result['free_size']:>10} {result['quotient_size']:>10} "
              f"{result['compression']:>11.1%} {result['speedup']:>9.1f}x")

    print()


def experiment_synthesis():
    """Synthesize list-processing programs."""
    print("=" * 70)
    print("EXPERIMENT: List Processing Synthesis")
    print("=" * 70)
    print()

    examples_xs = [
        {'xs': [1, 2, 3]},
        {'xs': [4, 5]},
        {'xs': [10]},
        {'xs': []},
    ]

    tasks = [
        ("reverse(xs)", lambda e: list(reversed(e['xs']))),
        ("length(xs)", lambda e: len(e['xs'])),
        ("sum(xs)", lambda e: sum(e['xs'])),
        ("map(succ, xs)", lambda e: [x + 1 for x in e['xs']]),
        ("map(double, xs)", lambda e: [x * 2 for x in e['xs']]),
        ("filter(even?, xs)", lambda e: [x for x in e['xs'] if x % 2 == 0]),
    ]

    for name, target_fn in tasks:
        print(f"  Target: {name}")

        # Quotient search
        result_q = list_synthesize(
            target_fn, examples_xs,
            list_vars=['xs'], int_vars=[],
            func_names=['succ', 'double', 'negate'],
            pred_names=['even?', 'pos?'],
            max_size=5, use_quotient=True
        )

        # Free search
        result_f = list_synthesize(
            target_fn, examples_xs,
            list_vars=['xs'], int_vars=[],
            func_names=['succ', 'double', 'negate'],
            pred_names=['even?', 'pos?'],
            max_size=5, use_quotient=False
        )

        q_str = repr(result_q) if result_q else "NOT FOUND"
        f_str = repr(result_f) if result_f else "NOT FOUND"
        q_size = result_q.size() if result_q else "-"
        f_size = result_f.size() if result_f else "-"

        print(f"    Quotient: {q_str} (size {q_size})")
        print(f"    Free:     {f_str} (size {f_size})")
        print()


def experiment_fold_synthesis():
    """Synthesize fold-based programs (more complex)."""
    print("=" * 70)
    print("EXPERIMENT: Fold-Based Synthesis")
    print("=" * 70)
    print()

    examples = [
        {'xs': [1, 2, 3], 'n': 0},
        {'xs': [4, 5], 'n': 0},
        {'xs': [10, 20, 30], 'n': 0},
        {'xs': [], 'n': 0},
    ]

    tasks = [
        ("sum(xs) via foldl", lambda e: sum(e['xs'])),
        ("length(xs)", lambda e: len(e['xs'])),
    ]

    for name, target_fn in tasks:
        print(f"  Target: {name}")
        result = list_synthesize(
            target_fn, examples,
            list_vars=['xs'], int_vars=['n'],
            func_names=['succ', 'double'],
            pred_names=['even?'],
            max_size=6, use_quotient=True
        )
        if result:
            print(f"    Found: {result} (size {result.size()})")
        else:
            print(f"    NOT FOUND (try larger max_size)")
        print()


def run_all():
    """Run all list synthesis experiments."""
    print()
    print("=" * 70)
    print("  DIRECTION 3 EXTENSION: LIST PROCESSING SYNTHESIS")
    print("  Algebraic quotient search for functional programs")
    print("=" * 70)
    print()

    experiment_compression()
    experiment_synthesis()
    experiment_fold_synthesis()

    print("=" * 70)
    print("  ALL LIST SYNTHESIS EXPERIMENTS COMPLETE")
    print("=" * 70)


if __name__ == '__main__':
    run_all()
