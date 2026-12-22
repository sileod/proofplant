"""Formulas as nested tuples, with metavariables and unification.

A formula is an atom (a string not starting with "?") or a tuple (connective, *arguments). Strings
starting with "?" are metavariables, used in rule schemas and in partially built derivations.
Connectives are free: a pack decides which ones exist and what they mean.
"""
from __future__ import annotations

from itertools import permutations, product
from typing import Iterator, Optional, Union

Formula = Union[str, tuple]
Subst = dict


def is_var(x) -> bool:
    return isinstance(x, str) and x.startswith("?")


def walk(x, s: Subst):
    while is_var(x) and x in s:
        x = s[x]
    return x


def subst(x, s: Subst):
    while isinstance(x, str) and x[:1] == "?" and x in s:  # walk, inlined: the chase calls this millions of times
        x = s[x]
    if isinstance(x, tuple) and x:
        return (x[0], *[subst(a, s) for a in x[1:]])
    return x


def variables(x) -> set:
    if is_var(x):
        return {x}
    return set().union(*(variables(a) for a in x[1:])) if isinstance(x, tuple) else set()


def is_ground(x) -> bool:
    if isinstance(x, tuple):
        return all(is_ground(a) for a in x[1:])
    return not (isinstance(x, str) and x[:1] == "?")


def _occurs(v, x, s) -> bool:
    x = walk(x, s)
    return x == v or (isinstance(x, tuple) and any(_occurs(v, a, s) for a in x[1:]))


def _orders(x, unordered):
    """x with its unordered argument groups permuted in every way (x itself first)."""
    groups = (unordered or {}).get(x[0], ())
    if not groups:
        yield x
        return
    if len(groups) == 1 and len(groups[0]) == 2:  # one symmetric pair, the common case: as permutations would
        i, j = groups[0]
        yield x
        y = list(x)
        y[i], y[j] = x[j], x[i]
        yield tuple(y)
        return
    pools = [permutations([x[i] for i in g]) for g in groups]
    for choice in product(*pools):
        y = list(x)
        for g, vals in zip(groups, choice):
            for i, v in zip(g, vals):
                y[i] = v
        yield tuple(y)


def matches(p, f, s: Subst, unordered: Optional[dict] = None) -> Iterator[Subst]:
    """One-way matching of a pattern against a ground formula: every extension of s with
    subst(p, s') == f, modulo `unordered` argument groups (as in `unifiers`, but no occurs check and
    no variables on the right, which makes it the fast path of the chase)."""
    b = dict(s)
    one = _match_one(p, f, b, unordered)
    if one is not None:  # no unordered group on the way: at most one match, found without generators
        if one:
            yield b if len(b) != len(s) else s  # nothing bound: the caller's dict, as before
        return
    # None: p and f are tuples with the same head and length, and an unordered group lies at or below p
    if unordered and p[0] in unordered:
        seen = []
        for ff in _orders(f, unordered):
            b, one = dict(s), True
            for i in range(1, len(p)):
                one = _match_one(p[i], ff[i], b, unordered)
                if one is not True:
                    break
            for s2 in _match_args(p, ff, 1, s, unordered) if one is None else (b,) if one else ():
                if s2 not in seen:
                    seen.append(s2)
                    yield s2
    else:
        yield from _match_args(p, f, 1, s, unordered)


_UNBOUND = object()


def _match_one(p, f, b, unordered):
    """`matches` for patterns whose matched part has no unordered argument group: True (b extended in place to
    the single match) or False; None as soon as an unordered group is reached (the caller enumerates instead)."""
    if isinstance(p, str):
        if p[:1] == "?":
            v = b.get(p, _UNBOUND)
            if v is _UNBOUND:
                b[p] = f
                return True
            return v == f
        return p == f
    if not isinstance(p, tuple):
        return p == f
    if not (isinstance(f, tuple) and len(p) == len(f) and p[0] == f[0]):
        return False
    if unordered and p[0] in unordered:
        return None
    for i in range(1, len(p)):
        r = _match_one(p[i], f[i], b, unordered)
        if r is not True:
            return r
    return True


def _match_args(p, f, i, s, unordered):
    if i == len(p):
        yield s
        return
    for s2 in matches(p[i], f[i], s, unordered):
        yield from _match_args(p, f, i + 1, s2, unordered)


def unifiers(a, b, s: Optional[Subst] = None, unordered: Optional[dict] = None) -> Iterator[Subst]:
    """Every most general unifier extending s; `unordered` maps a head symbol to groups of argument
    positions whose order does not matter (symmetric relations, sets), unified modulo permutation."""
    s = {} if s is None else s
    a, b = walk(a, s), walk(b, s)
    if a == b:
        yield s
        return
    if is_var(a):
        if not _occurs(a, b, s):
            yield {**s, a: b}
        return
    if is_var(b):
        if not _occurs(b, a, s):
            yield {**s, b: a}
        return
    if not (isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b) and a[0] == b[0]):
        return
    seen = []
    for bb in _orders(b, unordered):
        for r in _unify_args(a[1:], bb[1:], s, unordered):
            if r not in seen:
                seen.append(r)
                yield r


def _unify_args(xs, ys, s, unordered):
    if not xs:
        yield s
        return
    for s2 in unifiers(xs[0], ys[0], s, unordered):
        yield from _unify_args(xs[1:], ys[1:], s2, unordered)


def unify(a, b, s: Optional[Subst] = None, unordered: Optional[dict] = None) -> Optional[Subst]:
    """A most general unifier extending s, or None."""
    return next(unifiers(a, b, s, unordered), None)


def canonical(x, unordered: Optional[dict] = None):
    """Ground formula with unordered argument groups sorted, so equal-modulo-symmetry means equal."""
    if not isinstance(x, tuple):
        return x
    y = [x[0], *[canonical(a, unordered) for a in x[1:]]]
    for g in (unordered.get(x[0], ()) if unordered else ()):
        if len(g) == 2:  # sorted() is stable: swap only when strictly out of order
            i, j = g
            if repr(y[j]) < repr(y[i]):
                y[i], y[j] = y[j], y[i]
            continue
        for i, v in zip(g, sorted((y[i] for i in g), key=repr)):
            y[i] = v
    return tuple(y)


def rename(x, tag: str):
    """Rename metavariables apart: ?A -> ?A#tag."""
    if is_var(x):
        return f"{x}#{tag}"
    return tuple(rename(a, tag) if i else a for i, a in enumerate(x)) if isinstance(x, tuple) else x


def subterms(x) -> Iterator[Formula]:
    """Every subterm of x, descending into all tuple arguments (predicate arguments and entity constants included)."""
    yield x
    if isinstance(x, tuple):
        for a in x[1:]:
            yield from subterms(a)


def subformulas(x, connectives=None, *, nested=None) -> Iterator[Formula]:
    """Subformulas of x. Without `connectives` or `nested`, descends into every tuple argument (same as
    `subterms`, for callers that want the generic walk). With `connectives` (e.g. `("not", "and", "or", "->")`)
    and optional `nested` (`{symbol: (formula_arg_indices, ...)}`), descends only through those connectives and
    formula-typed positions, stopping at atomic formulas instead of yielding entity arguments."""
    if connectives is None and nested is None:
        yield from subterms(x)
        return
    yield x
    if not isinstance(x, tuple):
        return
    h = x[0]
    if h == "not" or (connectives is not None and h in connectives):
        for a in x[1:]:
            yield from subformulas(a, connectives, nested=nested)
    elif nested and h in nested:
        for i in nested[h]:
            if 0 <= i < len(x) - 1:
                yield from subformulas(x[i + 1], connectives, nested=nested)


def atoms(x) -> set:
    return {f for f in subterms(x) if isinstance(f, str)}


def constants(f) -> set:
    """Names in f that are not metavariables (argument positions only: a head is never a constant)."""
    if isinstance(f, tuple):
        return set().union(*map(constants, f[1:])) if len(f) > 1 else set()
    return set() if is_var(f) else {f}


def size(x) -> int:
    return 1 + sum(size(a) for a in x[1:]) if isinstance(x, tuple) else 1
