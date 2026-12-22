"""Dyadic relation algebra in the EPR (universal) fragment: reified binary relations with term constructors.

Relations are first-class terms over `Node × Node`. Besides named relations there are converse (`inv R`:
"the reverse of R") and intersection (`inter_rel R S`: "both R and S"). Relation-level laws are stated per
instance (`subrel`, `disjoint_rel`, `sym`, `asym`, `trans`, `chain`). Every law is purely universal (∀*),
with no existential relation composition on the right of an inclusion, so the fragment stays decidable with
the finite model property: z3 settles labels and `oracle.countermodel` certifies consistency and neutrality.
"""
from __future__ import annotations

import z3

from ..pack import declare
from ..signature import Signature, Sort, Symbol, rule

NODES = ("Ada", "Bo", "Cy", "Dee", "Eli", "Fay", "Gus", "Hal", "Ida", "Jon", "Kay", "Lou", "Mo", "Ned",
         "Oz", "Pia", "Quin", "Rue", "Sol", "Tam", "Uma", "Vic", "Wim", "Xia", "Yan", "Zoe")
RELS = ("trust", "supply", "relay", "mentor", "escort", "guard", "route", "audit", "sponsor", "backup",
        "mirror", "bridge")


def _subrel(m, r, s):
    x, y = m.var("Node"), m.var("Node")
    return z3.ForAll([x, y], z3.Implies(r(x, y), s(x, y)))


def _disjoint_rel(m, r, s):
    x, y = m.var("Node"), m.var("Node")
    return z3.ForAll([x, y], z3.Not(z3.And(r(x, y), s(x, y))))


def _sym(m, r):
    x, y = m.var("Node"), m.var("Node")
    return z3.ForAll([x, y], z3.Implies(r(x, y), r(y, x)))


def _asym(m, r):
    x, y = m.var("Node"), m.var("Node")
    return z3.ForAll([x, y], z3.Implies(r(x, y), z3.Not(r(y, x))))


def _trans(m, r):
    x, y, z = m.var("Node"), m.var("Node"), m.var("Node")
    return z3.ForAll([x, y, z], z3.Implies(z3.And(r(x, y), r(y, z)), r(x, z)))


def _chain(m, r, s, t):
    x, y, z = m.var("Node"), m.var("Node"), m.var("Node")
    return z3.ForAll([x, y, z], z3.Implies(z3.And(r(x, y), s(y, z)), t(x, z)))


SIGNATURE = Signature.of(
    sorts=[Sort("Node", NODES), Sort("Rel", RELS, kind="relation", over="Node")],
    symbols=[
        Symbol("rel", ("Rel", "Node", "Node"), ("{1} is linked by {0} to {2}",),
               ("{1} is not linked by {0} to {2}",), lambda m, r, a, b: r(a, b)),
        Symbol("subrel", ("Rel", "Rel"),
               ("whenever someone is linked by {0} to another, they are linked by {1} to them",),
               ("it is not the case that whenever someone is linked by {0} to another, they are linked by {1} to them",),
               _subrel, leaf=False),
        Symbol("disjoint_rel", ("Rel", "Rel"),
               ("no one is linked by {0} and also by {1} to the same person",),
               ("someone is linked by {0} and also by {1} to the same person",),
               _disjoint_rel, unordered=((0, 1),), leaf=False),
        Symbol("sym", ("Rel",), ("being linked by {0} is symmetric",), ("being linked by {0} is not symmetric",), _sym, leaf=False),
        Symbol("asym", ("Rel",), ("being linked by {0} is asymmetric",), ("being linked by {0} is not asymmetric",), _asym, leaf=False),
        Symbol("trans", ("Rel",), ("being linked by {0} is transitive",), ("being linked by {0} is not transitive",), _trans, leaf=False),
        Symbol("chain", ("Rel", "Rel", "Rel"),
               ("whenever someone is linked by {0} to a second who is linked by {1} to a third, the first is linked by {2} to the third",),
               ("it is not the case that whenever someone is linked by {0} to a second who is linked by {1} to a third, the first is linked by {2} to the third",),
               _chain, leaf=False),
        # term constructors: Rel-valued, quantifier-free (stay strictly inside EPR)
        Symbol("inv", ("Rel",), ("the reverse of {0}",),
               z3=lambda m, r: (lambda x, y: r(y, x)), leaf=False, ret="Rel"),
        Symbol("inter_rel", ("Rel", "Rel"), ("both {0} and {1}",),
               z3=lambda m, r, s: (lambda x, y: z3.And(r(x, y), s(x, y))),
               unordered=((0, 1),), leaf=False, ret="Rel"),
    ],
    connectives=("not",),
)

RULES = [
    rule("subrel_elim", "(subrel R S), (rel R X Y) |- rel S X Y"),
    rule("subrel_tollens", "(subrel R S), not (rel S X Y) |- not (rel R X Y)"),
    rule("subrel_trans", "(subrel R S), (subrel S T) |- subrel R T"),
    rule("subrel_counterexample", "(rel R X Y), not (rel S X Y) |- not (subrel R S)"),
    rule("disjoint_elim", "(disjoint_rel R S), (rel R X Y) |- not (rel S X Y)"),
    rule("sym_elim", "(sym R), (rel R X Y) |- rel R Y X"),
    rule("sym_tollens", "(sym R), not (rel R Y X) |- not (rel R X Y)"),
    rule("asym_elim", "(asym R), (rel R X Y) |- not (rel R Y X)"),
    rule("trans_elim", "(trans R), (rel R X Y), (rel R Y Z) |- rel R X Z"),
    rule("chain", "(chain R S T), (rel R X Y), (rel S Y Z) |- rel T X Z"),
    rule("chain_tollens_left", "(chain R S T), (rel R X Y), not (rel T X Z) |- not (rel S Y Z)"),
    rule("chain_tollens_right", "(chain R S T), (rel S Y Z), not (rel T X Z) |- not (rel R X Y)"),
    rule("inv_intro", "(rel R X Y) |- rel (inv R) Y X"),
    rule("inv_elim", "(rel (inv R) X Y) |- rel R Y X"),
    rule("inter_rel_intro", "(rel R X Y), (rel S X Y) |- rel (inter_rel R S) X Y"),
    rule("inter_rel_elim", "(rel (inter_rel R S) X Y) |- rel R X Y"),
]

PACK = declare("relations", SIGNATURE, RULES, atlas_size=2)
