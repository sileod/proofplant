"""Strict orders: "Ada is taller than Bo", chains and refutations through transitivity (a nest probe).

The relation is a strict partial order (asymmetric and transitive, equivalent to irreflexive and transitive),
authored via `from_datalog`. Transitivity is associative, so two-step chains have shortcuts the atlas must learn.
"""
from __future__ import annotations

from ..signature import rule
from .datalog import from_datalog

PEOPLE = ["Ada", "Bo", "Cy", "Dee", "Eli", "Fay", "Gus", "Hal", "Ida", "Jon", "Kay", "Lou", "Mo", "Ned", "Oz",
          "Pia", "Quin", "Rue", "Sol", "Tam"]

PACK = from_datalog(
    "order", "", sorts={"Person": PEOPLE}, types={"taller": ("Person", "Person")},
    templates={"taller": ("{0} is taller than {1}", "{1} is shorter than {0}")},
    negated={"taller": "{0} is not taller than {1}"},
    properties={"taller": ("asymmetric", "transitive")},
    rules=("transitive", "asymmetric", "tollens"),
    connectives=("and", "or"), distinct_args=("taller",),
    extra_rules=(rule("disjunctive_syllogism", "(or P Q), not P |- Q"), rule("and_elimination", "(and P Q) |- P")),
)
