"""Six directional Allen relations with single-valued heterogeneous compositions and asymmetry."""
from dataclasses import replace
from itertools import combinations, permutations, product

import z3

from ..pack import declare
from ..signature import Signature, Sort, Symbol, rule

EVENTS = tuple("the " + name for name in (
    "rehearsal recital lecture debate concert screening workshop seminar reception interview audition "
    "briefing ceremony parade keynote reading exhibition broadcast tasting orientation match race "
    "banquet presentation tour demonstration meeting fundraiser auction festival performance discussion "
    "lesson inspection review trial countdown intermission class session vigil summit retreat conference "
    "symposium inquiry hearing"
).split())


def _proper(m):
    x = m.var("Event")
    return z3.ForAll([x], m.fn("start", "Event", "Int")(x) < m.fn("end", "Event", "Int")(x))


# These tests work on integer endpoint ranks and on symbolic z3 integers alike.
RELATIONS = {
    "before": ("{0} ends before {1} begins", "{0} does not end before {1} begins",
               lambda a, b, c, d: b < c),
    "meets": ("{0} ends just as {1} begins", "{0} does not end at the moment {1} begins",
              lambda a, b, c, d: b == c),
    "overlaps": ("{0} starts before {1} and ends partway through it",
                 "{0} does not both start before {1} and end partway through it",
                 lambda a, b, c, d: (a < c) & (c < b) & (b < d)),
    "during": ("{0} starts after {1} begins and ends before it finishes",
               "{0} does not lie strictly inside {1} from start to finish",
               lambda a, b, c, d: (c < a) & (b < d)),
    "starts": ("{0} starts at the same time as {1} but ends earlier",
               "{0} does not both start alongside {1} and finish earlier",
               lambda a, b, c, d: (a == c) & (b < d)),
    "finishes": ("{0} ends at the same time as {1} but starts later",
                 "{0} does not both finish alongside {1} and start later",
                 lambda a, b, c, d: (c < a) & (b == d)),
}


def _relation(name, template, negated, test):
    def meaning(m, x, y):
        start, end = m.fn("start", "Event", "Int"), m.fn("end", "Event", "Int")
        return test(start(x), end(x), start(y), end(y))
    return Symbol(name, ("Event", "Event"), (template,), (negated,), meaning)


SIGNATURE = Signature.of(
    sorts=[Sort("Event", EVENTS)],
    symbols=[_relation(name, *spec) for name, spec in RELATIONS.items()],
    connectives=("not",), axioms=(_proper,),
    theory=("Each event lasts from its start to a later end.",),
)


def compositions():
    """Six ranks realize every weak ordering of three proper intervals' six endpoints."""
    intervals = list(combinations(range(6), 2))
    head = {(x, y): next((r for r, (_, _, test) in RELATIONS.items() if test(*x, *y)), None)
            for x, y in product(intervals, repeat=2)}
    entries = {pair: set() for pair in permutations(RELATIONS, 2)}
    for x, y, z in product(intervals, repeat=3):
        pair = head[x, y], head[y, z]
        if pair in entries:
            entries[pair].add(head[x, z])  # None includes equality and the six converse relations
    return [(left, right, result) for (left, right), outcomes in entries.items() if len(outcomes) == 1
            for result in outcomes if result is not None]


# Homogeneous transitivity admits the same associative regroupings as the order pack. Same-head compositions
# (two `starts`) and the exclusivity of the six relations (overlaps(a, b) gives not before(a, b)) are left to
# the solver by design: labels see them, proofs and depth do not.
RULES = [rule(f"{left}_{right}", f"({left} X Y), ({right} Y Z) |- {result} X Z")
         for left, right, result in compositions()]
RULES += [rule(f"{rel}_asymmetry", f"({rel} X Y) |- not ({rel} Y X)") for rel in RELATIONS]

PACK = replace(declare("intervals", SIGNATURE, RULES, atlas_size=2),
               consistent_distractors=True, retry_neutral_substitutions=True)
