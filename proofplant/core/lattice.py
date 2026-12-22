"""Premise lattices: minimal supports, necessary premises and minimal corrections.

Everything here works on a monotone property of premise sets: if `holds(S)` and S is a
subset of T, then `holds(T)`. "The premises entail the answer", "the clues force a unique
value" and "the clues refute x = 3" are all of this kind. A minimal support is an
inclusion-minimal set on which the property holds (a MUS when the property is
unsatisfiability); a minimal correction is an inclusion-minimal set whose removal breaks it
(an MCS). Necessary premises are the ones in every minimal support. The two families are
minimal hitting sets of each other, which is what the enumeration below exploits.
"""
from __future__ import annotations

from collections import Counter
from typing import Callable, Iterable, Optional

import z3


class Oracle:
    """A monotone property over frozensets of premises, with call accounting.

    `core(S)`, when given, returns a subset of S on which the property still holds (for
    instance the premises in an unsat core), or None when it does not hold on S. Core-guided
    algorithms use it to drop many premises per call.

    `miss(S)`, when given, is the dual of `core(S)`: it returns a failing superset T >= S on
    which the property still fails (for instance F(s*) & F(s') for a shortcut state s' in
    planning), or None when the property holds on S. Search algorithms use it to emit a
    hitting-set blocking clause in 1 call instead of an O(|items|) grow loop.
    """

    def __init__(self, holds: Callable[[frozenset], bool],
                 core: Optional[Callable[[frozenset], Optional[frozenset]]] = None,
                 miss: Optional[Callable[[frozenset], Optional[frozenset]]] = None):
        self._holds, self._core, self._miss = holds, core, miss
        self.calls = 0
        self._cache = {}

    def holds(self, s) -> bool:
        s = frozenset(s)
        if s not in self._cache:
            self.calls += 1
            self._cache[s] = bool(self._holds(s))
        return self._cache[s]

    def core(self, s) -> Optional[frozenset]:
        s = frozenset(s)
        if self._core is None:
            return s if self.holds(s) else None
        if self._cache.get(s) is False:
            return None
        self.calls += 1
        c = self._core(s)
        self._cache[s] = c is not None
        if c is not None:
            self._cache[frozenset(c)] = True
        return None if c is None else frozenset(c)

    def miss(self, s) -> Optional[frozenset]:
        s = frozenset(s)
        if self._miss is None:
            return None if self.holds(s) else s
        if self._cache.get(s) is True:
            return None
        self.calls += 1
        t = self._miss(s)
        self._cache[s] = t is None
        if t is not None:
            t = frozenset(t)
            if not (s <= t):
                raise ValueError("Oracle.miss(S) must return a superset of S")
            self._cache[t] = False
        return t


def deletion(items: Iterable, oracle: Oracle, use_core=True) -> Optional[frozenset]:
    """One minimal support by linear deletion; with cores, each success also drops what the core omits."""
    order = list(items)
    current = oracle.core(order) if use_core else (frozenset(order) if oracle.holds(order) else None)
    if current is None:
        return None
    for x in order:
        if x not in current:
            continue
        trial = current - {x}
        if use_core:
            c = oracle.core(trial)
            if c is not None:
                current = c
        elif oracle.holds(trial):
            current = trial
    return current


def quickxplain(items: Iterable, oracle: Oracle, background=frozenset()) -> Optional[frozenset]:
    """One minimal support (Junker 2004): O(k log(n/k)) checks for a support of size k among n."""
    items = list(items)
    background = frozenset(background)
    if not oracle.holds(background | set(items)):
        return None
    if oracle.holds(background):
        return frozenset()

    def qx(b, delta, c):
        if delta and oracle.holds(b):
            return frozenset()
        if len(c) == 1:
            return frozenset(c)
        c1, c2 = c[:len(c) // 2], c[len(c) // 2:]
        d2 = qx(b | set(c1), bool(c1), c2)
        d1 = qx(b | d2, bool(d2), c1)
        return d1 | d2

    return qx(background, False, items)


def necessary(items: Iterable, oracle: Oracle, support: Optional[frozenset] = None) -> frozenset:
    """Premises in every minimal support. Only members of one support can qualify, so k checks, not n."""
    items = frozenset(items)
    support = quickxplain(items, oracle) if support is None else support
    if support is None:
        return frozenset()
    return frozenset(x for x in support if not oracle.holds(items - {x}))


def enumerate_lattice(items: Iterable, oracle: Oracle, limit=None, shrink=quickxplain):
    """MARCO (Liffiton et al.): enumerate minimal supports and minimal corrections together.

    Returns (supports, corrections, complete). With complete=True the lists are exhaustive, so the
    smallest support is the true minimum and the necessary premises are the intersection of all of
    them. `limit` bounds the number of supports.
    """
    items = list(items)
    var = {x: z3.Bool(f"m{i}") for i, x in enumerate(items)}
    seeds = z3.Solver()
    supports, corrections = [], []
    while limit is None or len(supports) < limit:
        if seeds.check() != z3.sat:
            return supports, corrections, True
        model = seeds.model()
        seed = {x for x in items if z3.is_true(model.eval(var[x], model_completion=True))}
        if oracle.holds(seed):
            s = shrink(seed, oracle)
            supports.append(s)
            seeds.add(z3.Or([z3.Not(var[x]) for x in s]) if s else z3.BoolVal(False))
        else:
            for x in items:
                if x not in seed and not oracle.holds(seed | {x}):
                    seed.add(x)
            mcs = frozenset(items) - seed
            corrections.append(mcs)
            seeds.add(z3.Or([var[x] for x in mcs]) if mcs else z3.BoolVal(False))
    return supports, corrections, False


def minimum_support(items: Iterable, oracle: Oracle, weight: Optional[Callable] = None) -> Optional[frozenset]:
    """A cardinality-minimum support, as a minimum hitting set of the minimal corrections (implicit hitting sets).
    With `weight` (item -> positive int), a support of least total weight instead: every support hits every
    correction, so the cheapest hitting set that is a support is a cheapest support."""
    items = list(dict.fromkeys(items))
    if not oracle.holds(items):
        return None
    if oracle.holds(frozenset()):
        return frozenset()
    var = {x: z3.Bool(f"h{i}") for i, x in enumerate(items)}
    corrections = []
    while True:
        opt = z3.Optimize()
        for mcs in corrections:
            opt.add(z3.Or([var[x] for x in mcs]))
        opt.minimize(z3.Sum([z3.If(var[x], 1 if weight is None else weight(x), 0) for x in items]))
        if opt.check() != z3.sat:  # a hitting set always exists; unknown means z3 gave up
            raise RuntimeError(f"minimum_support: z3 Optimize returned {opt.reason_unknown()}")
        model = opt.model()
        hit = {x for x in items if z3.is_true(model.eval(var[x], model_completion=True))}
        if oracle.holds(hit):
            return frozenset(hit)
        for x in items:
            if x not in hit and not oracle.holds(hit | {x}):
                hit.add(x)
        corrections.append(frozenset(items) - hit)


def find_constrained_support(
    items: Iterable,
    upward: Oracle,
    forbidden: Iterable[Oracle] = (),
    *,
    size: Optional[tuple[Optional[int], Optional[int]]] = None,
    extra_clauses: Optional[Callable[[dict, z3.Context], Iterable]] = None,
    minimize: bool = False,
    shrink: bool = True,
    max_iters: int = 64,
    rlimit: Optional[int] = None,
    stats: Optional[Counter] = None,
) -> Optional[frozenset]:
    """Implicit hitting-set search for a subset S of `items` satisfying an upward-closed property `upward`
    while avoiding every upward-closed `forbidden` property (equivalently satisfying downward-closed
    predicates `not f(S)`), plus optional cardinality bounds `size=(lo, hi)` (either end may be `None`)
    and boolean `extra_clauses(vars_by_item, ctx)`.

    Generalizes `minimum_support` (OCUS / MARCO / monotone-predicate intersection):
      - if any `f` in `forbidden` holds on S, extract a failing support `W = f.core(S)` and block
        `Or(Not(x_p) for p in W)`;
      - if `upward` fails on S, obtain a failing superset T >= S via `upward.miss(S)` in 1 call when
        available, or else grow S to a maximal failing set T, and block `Or(x_p for p not in T)`.
    With `minimize=True`, uses `z3.Optimize` to minimize `|S|`; otherwise uses `z3.Solver` and, when
    `shrink=True` and `extra_clauses is None`, greedily deletes redundant items down to `lo` while keeping
    `upward` (which automatically preserves `not f(S)` by monotonicity of `forbidden` and keeps `|S| <= hi`).
    When `stats` is given, records termination status (`sat`, `unsat`, `unknown`, `exhausted`)."""
    size_lo, size_hi = (None, None) if size is None else size
    if size_lo is not None and size_lo < 0:
        raise ValueError("size lower bound must be >= 0")
    if size_hi is not None and size_hi < 0:
        raise ValueError("size upper bound must be >= 0")
    if size_lo is not None and size_hi is not None and size_lo > size_hi:
        raise ValueError("size lower bound must be <= upper bound")

    items = list(dict.fromkeys(items))
    forbidden = tuple(forbidden)

    def _finish(tag: str, result: Optional[frozenset]) -> Optional[frozenset]:
        if stats is not None:
            stats[tag] += 1
        return result

    if not items:
        if size_lo is not None and size_lo > 0:
            return _finish("unsat", None)
        if extra_clauses is not None:
            ctx = z3.Context()
            s = z3.Solver(ctx=ctx)
            if rlimit is not None:
                s.set("rlimit", rlimit)
            for clause in extra_clauses({}, ctx):
                s.add(clause)
            r = s.check()
            if r == z3.unknown:
                return _finish("unknown", None)
            if r != z3.sat:
                return _finish("unsat", None)
        ok = upward.holds(frozenset()) and all(not f.holds(frozenset()) for f in forbidden)
        return _finish("sat", frozenset()) if ok else _finish("unsat", None)
    if size_lo is not None and size_lo > len(items):
        return _finish("unsat", None)
    if not upward.holds(items):
        return _finish("unsat", None)
    ctx = z3.Context()
    var = {x: z3.Bool(f"c{i}", ctx=ctx) for i, x in enumerate(items)}
    solver = z3.Optimize(ctx=ctx) if minimize else z3.Solver(ctx=ctx)
    if rlimit is not None:
        solver.set("rlimit", rlimit)
    if minimize:
        solver.minimize(z3.Sum([z3.If(var[x], 1, 0, ctx=ctx) for x in items]))
    xs = [var[x] for x in items]
    if size_hi is not None and size_hi < len(items):
        solver.add(z3.AtMost(*xs, size_hi))
    if size_lo is not None and size_lo > 0:
        solver.add(z3.AtLeast(*xs, size_lo))
    if extra_clauses is not None:
        for clause in extra_clauses(var, ctx):
            solver.add(clause)

    min_size = 0 if size_lo is None else size_lo
    for _ in range(max_iters):
        r = solver.check()
        if r == z3.unsat:
            return _finish("unsat", None)
        if r != z3.sat:
            return _finish("unknown", None)
        model = solver.model()
        cand = {x for x in items if z3.is_true(model.eval(var[x], model_completion=True))}
        bad = False
        for forb in forbidden:
            witness = forb.core(cand)
            if witness is not None:
                if not witness:
                    return _finish("unsat", None)
                solver.add(z3.Or([z3.Not(var[x], ctx=ctx) for x in items if x in witness]))
                bad = True
                break
        if bad:
            continue
        if upward._miss is not None:
            t = upward.miss(cand)
            ok = t is None
        else:
            ok = upward.holds(cand)
            t = None
        if ok:
            if shrink and not minimize and extra_clauses is None:
                cur = frozenset(cand)
                for x in items:
                    if len(cur) <= min_size:
                        break
                    if x in cur and upward.holds(cur - {x}):
                        cur = cur - {x}
                return _finish("sat", cur)
            return _finish("sat", frozenset(cand))
        if t is None:
            # Grow failing set cand to a maximal failing set T (MCS complement gives the hitting-set clause).
            t = set(cand)
            for x in items:
                if x not in t and not upward.holds(t | {x}):
                    t.add(x)
        comp = [x for x in items if x not in t]
        if not comp:
            return _finish("unsat", None)
        solver.add(z3.Or([var[x] for x in comp]))
    return _finish("exhausted", None)
