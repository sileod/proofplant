"""Structural subtyping: a dyadic preorder over compound terms with covariance and contravariance.

Types are terms built from fictional base type names with `pair` (covariant in both components) and
`arrow` (contravariant in its input, covariant in its output). Unlike associative order chains, variance
rules combine two sub-derivations with direction reversals on function inputs, giving non-associative joins
and refutations. Base type names are fictional so world knowledge cannot decide subtyping.

Semantics: each base type is a unary predicate over an internal value sort `Val`; `sub(A, B)` is inclusion
(∀v. A(v) → B(v)), `pair(A, B)(v)` is `A(fst(v)) ∧ B(snd(v))`, and `arrow(A, B)(v)` is
`A(dom(v)) → B(cod(v))` with uninterpreted projections `fst`, `snd`, `dom`, `cod`. Reflexivity,
transitivity, pair covariance and arrow variance hold without multi-variable quantified axioms, so z3
decides queries and finds finite countermodels in milliseconds.
"""
from __future__ import annotations

import z3

from ..pack import declare
from ..signature import Signature, Sort, Symbol, rule

TYPES = ("Arden", "Bex", "Corin", "Dax", "Elen", "Fyn", "Gale", "Hux", "Ivor", "Jex", "Kael", "Lira",
         "Mox", "Nyx", "Orin", "Pax", "Quen", "Rix", "Sola", "Tarn", "Uva", "Vex", "Wren", "Zel")


def _sub(m, a, b):
    v = m.var("Val")
    return z3.ForAll([v], z3.Implies(a(v), b(v)))


def _pair(m, a, b):
    fst, snd = m.fn("fst", "Val", "Val"), m.fn("snd", "Val", "Val")
    return lambda v: z3.And(a(fst(v)), b(snd(v)))


def _arrow(m, a, b):
    dom, cod = m.fn("dom", "Val", "Val"), m.fn("cod", "Val", "Val")
    return lambda v: z3.Implies(a(dom(v)), b(cod(v)))


THEORY = (
    "Every type is a subtype of itself.",
    "Subtyping is transitive: if A is a subtype of B and B is a subtype of C, then A is a subtype of C.",
    "Pairs are covariant: if A1 is a subtype of B1 and A2 is a subtype of B2, then pair of A1 and A2 is a subtype of pair of B1 and B2.",
    "Functions are contravariant in their input and covariant in their output: if B1 is a subtype of A1 and A2 is a subtype of B2, then function from A1 to A2 is a subtype of function from B1 to B2.",
)

SIGNATURE = Signature.of(
    sorts=[Sort("Val", ("v0",), distinct=False), Sort("Type", TYPES, kind="predicate", over="Val")],
    symbols=[
        Symbol("sub", ("Type", "Type"), ("{0} is a subtype of {1}",), ("{0} is not a subtype of {1}",), _sub),
        Symbol("pair", ("Type", "Type"), ("pair of {0} and {1}",), z3=_pair, leaf=False, ret="Type"),
        Symbol("arrow", ("Type", "Type"), ("function from {0} to {1}",), z3=_arrow, leaf=False, ret="Type"),
    ],
    connectives=("not",),
    theory=THEORY,
)

RULES = [
    rule("trans", "(sub A B), (sub B C) |- sub A C"),
    rule("pair_co", "(sub A1 B1), (sub A2 B2) |- sub (pair A1 A2) (pair B1 B2)"),
    rule("arrow_var", "(sub B1 A1), (sub A2 B2) |- sub (arrow A1 A2) (arrow B1 B2)"),
    rule("trans_refute_left", "(sub A B), not (sub A C) |- not (sub B C)"),
    rule("trans_refute_right", "(sub B C), not (sub A C) |- not (sub A B)"),
    rule("pair_refute_left", "(sub A2 B2), not (sub (pair A1 A2) (pair B1 B2)) |- not (sub A1 B1)"),
    rule("pair_refute_right", "(sub A1 B1), not (sub (pair A1 A2) (pair B1 B2)) |- not (sub A2 B2)"),
    rule("arrow_refute_in", "(sub A2 B2), not (sub (arrow A1 A2) (arrow B1 B2)) |- not (sub B1 A1)"),
    rule("arrow_refute_out", "(sub B1 A1), not (sub (arrow A1 A2) (arrow B1 B2)) |- not (sub A2 B2)"),
]

PACK = declare("subtyping", SIGNATURE, RULES, atlas_size=2)
