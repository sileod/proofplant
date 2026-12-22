"""Track a permutation of five objects. Each transition in a trace reports an exchange or an idle step."""
from dataclasses import replace
from itertools import combinations

import z3

from ..oracle import domain_closure
from ..pack import declare
from ..signature import Signature, Sort, Symbol, rule

BOXES = ("red", "blue", "green", "white", "black")
OBJECTS = ("key", "coin", "ring", "watch", "pen")
STEPS = tuple(f"t{i}" for i in range(8))
SUCCESSORS = tuple(("succ", t, u) for t, u in zip(STEPS, STEPS[1:]))


def _num(m, t):
    return m.fn("step", "Time", "Int")(t)


def _tag(m, b):
    return m.fn("tag", "Box", "Int")(b)


def _action(m, t):
    return m.fn("action", "Time", "Int")(t)


def _item(m, b, t):
    return m.fn("item", "Box", "Time", "Obj")(b, t)


def _swap(m, a, b, t):
    return z3.And(a != b, _action(m, t) == _tag(m, a) + _tag(m, b))


def _frame(m):
    # Powers of two give each unordered pair a unique sum. Zero denotes an idle step.
    boxes = [m.terms[b] for b in BOXES]
    times = [m.terms[t] for t in STEPS]
    tags = [1 << i for i in range(len(boxes))]
    pairs = [a + b for a, b in combinations(tags, 2)]
    facts = [_tag(m, b) == tag for b, tag in zip(boxes, tags)]
    facts.extend(_num(m, t) == i for i, t in enumerate(times))
    facts.extend((_action(m, times[-1]) == 0, z3.Distinct([_item(m, b, times[0]) for b in boxes])))
    # Ground the guarded frame over the closed timeline. This also keeps countermodel checks finite.
    for t, u in zip(times, times[1:]):
        act = _action(m, t)
        facts.append(z3.Or([act == k for k in [0, *pairs]]))
        here = [_item(m, b, t) for b in boxes]
        for i, b in enumerate(boxes):
            item = here[i]
            for j, other in enumerate(here):
                if i != j:
                    item = z3.If(act == tags[i] + tags[j], other, item)
            facts.append(z3.Implies(_num(m, u) == _num(m, t) + 1, _item(m, b, u) == item))
    return z3.And(facts)


def _location_trace(rng, min_steps, max_steps):
    lo, hi = max(1, min_steps), min(max_steps, len(STEPS) - 1)
    if lo > hi:
        return None
    end = rng.randint(lo, hi)
    boxes = rng.sample(BOXES, len(BOXES))
    premises = [("in", obj, box, STEPS[0]) for obj, box in zip(OBJECTS, boxes)]
    for t in STEPS[:end]:
        if rng.random() < .9:
            a, b = rng.sample(BOXES, 2)
            premises.append(("swap", a, b, t))
        else:
            premises.append(("idle", t))
    obj = rng.choice(OBJECTS)
    return premises, ("in", obj, "?X", STEPS[end]), f"Where is {{{obj}}} at {{{STEPS[end]}}}?"


SIGNATURE = Signature.of(
    sorts=[Sort("Obj", fixed=tuple((o, f"the {o}") for o in OBJECTS), interchangeable=OBJECTS),
           Sort("Box", fixed=tuple((b, f"the {b} box") for b in BOXES), interchangeable=BOXES),
           Sort("Time", fixed=tuple((s, f"step {i}") for i, s in enumerate(STEPS)))],
    symbols=[
        Symbol("in", ("Obj", "Box", "Time"), ("at {2}, {0} is in {1}",), ("at {2}, {0} is not in {1}",),
               lambda m, o, b, t: _item(m, b, t) == o),
        Symbol("swap", ("Box", "Box", "Time"), ("at {2}, {0} and {1} exchange contents",),
               ("at {2}, {0} and {1} do not exchange contents with each other",), _swap, unordered=((0, 1),),
               excluded=((2, STEPS[-1]),), distinct_args=((0, 1),)),
        Symbol("exchange_report", ("Time",), ("at {0}, two boxes exchange contents",),
               ("{0} is not a step at which an exchange occurs",), lambda m, t: _action(m, t) != 0,
               leaf=False, excluded=((0, STEPS[-1]),)),
        Symbol("idle", ("Time",), ("at {0}, every box keeps its contents",),
               ("at {0}, the boxes do not all keep their contents",), lambda m, t: _action(m, t) == 0,
               leaf=False, excluded=((0, STEPS[-1]),)),
        Symbol("succ", ("Time", "Time"), z3=lambda m, t, u: _num(m, u) == _num(m, t) + 1, leaf=False,
               distinct_args=((0, 1),)),
        Symbol("different", ("Box", "Box"), z3=lambda m, a, b: a != b, unordered=((0, 1),), leaf=False,
               distinct_args=((0, 1),)),
    ],
    connectives=("not",), axioms=(domain_closure("Box", BOXES), domain_closure("Obj", OBJECTS),
                                  domain_closure("Time", STEPS), _frame),
    background=SUCCESSORS + tuple(("different", a, b) for a, b in combinations(BOXES, 2)),
    theory=("The red, blue, green, white and black boxes each hold a different object. "
            "The five objects are a key, a coin, a ring, a watch and a pen.",
            "The steps run from 0 to 7. At most one pair of boxes exchanges contents for the next step. "
            "Every other box keeps its contents.",
            "Each step of a full log reports an exchange or states that every box keeps its contents."),
)

RULES = [
    rule("exchange", "(in O A T), (swap A B T), (different A B), (succ T U) |- in O B U"),
    rule("frame", "(in O P T), (swap A B T), (different A B), (different P A), (different P B), "
         "(succ T U) |- in O P U"),
    rule("idle_frame", "(in O B T), (idle T), (succ T U) |- in O B U"),
    # diagnose omits exchange_report: an object changing boxes between adjacent steps already semantically forces
    # the swap under the frame axiom, so requiring exchange_report made a semantically redundant premise
    # calculus-mandatory.
    rule("diagnose", "(in O A T), (in O B U), (different A B), (succ T U) |- swap A B T"),
    rule("unique", "(in O A T), (different A B) |- not (in O B T)"),
]

PACK = replace(declare("swaps", SIGNATURE, RULES, atlas_size=2), implicit=SIGNATURE.background,
               consistent_distractors=True, location_trace=_location_trace)
