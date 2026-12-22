"""A description logic over monadic first-order logic, with typed term constructors.

Classes are terms. Besides class names there are `inter C D` ("wumpus that is also a yumpus"),
`exists R C` ("thing that chases a yumpus") and `only R C` ("thing such that everything it chases is a
yumpus"). Relations between individuals are stated per instance ("Rex chases Sam"). So "every wumpus that
is also a yumpus is a dumpus" is a conjunctive rule body (∀x (W(x) ∧ Y(x) → D(x))), and "every wumpus is a
thing that chases a yumpus" an existential one (∀x (W(x) → ∃y (chases(x, y) ∧ Y(y)))). Both are instance
premises, with no binders: backward construction binds a class metavariable to a compound term whenever
it places an introduction rule. The analysis universe admits a compound class only if it occurs in the
problem, so the closure stays finite. A stated `chain R S T` ("whenever someone chases a person who fears a
third person, the first avoids the third") is a relational rule given per instance. Labels come from z3
over an uninterpreted domain.
"""
from __future__ import annotations

import z3

from ..pack import declare
from ..signature import Signature, Sort, Symbol, rule
from .monadic import NAMES, NOUNS, every, some

VERBS = ["chases", "admires", "fears", "helps", "knows", "visits", "trusts", "follows", "teaches", "feeds",
         "greets", "avoids"]


def _exists(m, r, p):
    def holds(x):
        y = m.var("Thing")
        return z3.Exists([y], z3.And(r(x, y), p(y)))
    return holds


def _only(m, r, p):
    def holds(x):
        y = m.var("Thing")
        return z3.ForAll([y], z3.Implies(r(x, y), p(y)))
    return holds


def _chain(m, r, s, t):
    x, y, z = m.var("Thing"), m.var("Thing"), m.var("Thing")
    return z3.ForAll([x, y, z], z3.Implies(z3.And(r(x, y), s(y, z)), t(x, z)))


SIGNATURE = Signature.of(
    sorts=[Sort("Thing", NAMES), Sort("Class", NOUNS, kind="predicate", over="Thing"),
           Sort("Rel", VERBS, kind="relation", over="Thing")],
    symbols=[
        Symbol("is", ("Class", "Thing"), ("{1} is {0:a}",), ("{1} is not {0:a}",), lambda m, p, c: p(c)),
        Symbol("rel", ("Rel", "Thing", "Thing"), ("{1} {0} {2}",), ("it is not the case that {1} {0} {2}",),
               lambda m, r, a, b: r(a, b)),
        Symbol("all", ("Class", "Class"), ("every {0} is {1:a}",), ("not every {0} is {1:a}",), every, leaf=False,
               distinct_args=((0, 1),)),
        Symbol("no", ("Class", "Class"), ("no {0} is {1:a}",), ("some {0} is {1:a}",),
               lambda m, p, q: every(m, p, q, positive=False), unordered=((0, 1),), leaf=False),
        Symbol("some", ("Class",), ("something is {0:a}",), ("nothing is {0:a}",), some, leaf=False),
        # a relational law stated per instance: R then S composes into T (∀x y z R(x,y) ∧ S(y,z) → T(x,z))
        Symbol("chain", ("Rel", "Rel", "Rel"),
               ("whenever someone {0} a person who {1} a third person, the first {2} the third",),
               ("it is not true that whenever someone {0} a person who {1} a third person, the first {2} the third",),
               _chain, leaf=False),
        # term constructors: Class-valued
        Symbol("inter", ("Class", "Class"), ("{0} that is also {1:a}",),
               z3=lambda m, p, q: (lambda x: z3.And(p(x), q(x))), unordered=((0, 1),), leaf=False, ret="Class",
               distinct_args=((0, 1),)),
        Symbol("exists", ("Rel", "Class"), ("thing that {0} {1:a}",), z3=_exists, leaf=False, ret="Class"),
        Symbol("only", ("Rel", "Class"), ("thing such that everything it {0} is {1:a}",), z3=_only, leaf=False,
               ret="Class"),
    ],
    connectives=("not",),
)

RULES = [
    rule("instantiation", "(all A B), (is A X) |- is B X"),
    rule("instantiation_tollens", "(all A B), not (is B X) |- not (is A X)"),
    rule("exclusion", "(no A B), (is A X) |- not (is B X)"),
    rule("barbara", "(all A B), (all B C) |- all A C"),
    rule("existential_generalization", "(is A X) |- some A"),
    rule("darii", "(some A), (all A B) |- some B"),
    rule("counterexample", "(is A X), not (is B X) |- not (all A B)"),
    rule("inter_elimination", "(is (inter A B) X) |- is A X"),
    rule("inter_introduction", "(is A X), (is B X) |- is (inter A B) X"),
    rule("exists_introduction", "(rel R X Y), (is C Y) |- is (exists R C) X"),
    rule("only_elimination", "(is (only R C) X), (rel R X Y) |- is C Y"),
    rule("chain", "(chain R S T), (rel R X Y), (rel S Y Z) |- rel T X Z"),
]

PACK = declare("description", SIGNATURE, RULES)


# --- the same logic without unique names, with equality -------------------------------------
# Two names may denote one individual. `eq` is identity (z3 ==); congruence carries class membership and both
# relation positions across it; a stated `func R` ("everyone chases at most one person") collapses two R-edges
# from one individual into an identity. Reified relations keep the congruence rules O(1).

def _functional(m, r):
    x, y, z = m.var("Thing"), m.var("Thing"), m.var("Thing")
    return z3.ForAll([x, y, z], z3.Implies(z3.And(r(x, y), r(x, z)), y == z))


EQ_SIGNATURE = Signature.of(
    sorts=[Sort("Thing", NAMES, distinct=False), Sort("Class", NOUNS, kind="predicate", over="Thing"),
           Sort("Rel", VERBS, kind="relation", over="Thing")],
    symbols=[*SIGNATURE.symbols.values(),
             Symbol("eq", ("Thing", "Thing"), ("{0} is the same individual as {1}",),
                    ("{0} is not the same individual as {1}",), lambda m, a, b: a == b, unordered=((0, 1),)),
             Symbol("func", ("Rel",), ("everyone {0} at most one person",),
                    ("it is not true that everyone {0} at most one person",), _functional, leaf=False)],
    connectives=("not",),
    theory=("Different names may refer to the same individual.",),
)

EQ_RULES = [
    *RULES,
    rule("identity_class", "(eq X Y), (is C X) |- is C Y"),
    rule("identity_subject", "(eq X Y), (rel R X Z) |- rel R Y Z"),
    rule("identity_object", "(eq X Y), (rel R Z X) |- rel R Z Y"),
    rule("identity_transitive", "(eq X Y), (eq Y Z) |- eq X Z"),
    rule("functional_collapse", "(func R), (rel R X Y), (rel R X Z) |- eq Y Z"),
    rule("identity_distinguishes", "(is C X), not (is C Y) |- not (eq X Y)"),
]

EQ_PACK = declare("description_eq", EQ_SIGNATURE, EQ_RULES)
