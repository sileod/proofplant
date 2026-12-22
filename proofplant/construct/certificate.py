"""Producer-side certificate encoding: formulas as JSON, the fields every proofplant.certcheck certificate holds,
and a proof (Analysis.witness) as certificate steps. The checker (proofplant.certcheck) decodes and replays them
independently and imports nothing from here."""
from __future__ import annotations

from .terms import atoms
from .signature import PROP


def to_json(f):
    return [*map(to_json, f)] if isinstance(f, tuple) else f


def certificate_fields(pack, premises, goal, universe) -> dict:
    """What every proofplant.certcheck certificate holds: the calculus, premises, goal and universe."""
    calc = pack.calculus
    return {"pack": pack.name,
            "rules": [{"name": r.name, "kind": r.family, "premises": to_json(r.premises), "conclusion": to_json(r.conclusion)}
                      for r in calc.rules.values()],
            "unordered": {h: [list(g) for g in gs] for h, gs in calc.unordered.items()},
            "universe": {"literals": sorted(map(to_json, universe.literals), key=repr), "closed": sorted(universe.closed),
                         **({"nested": {h: list(ix) for h, ix in universe.nested.items()}} if universe.nested else {})},
            "premises": to_json(tuple(premises)), "goal": to_json(goal),
            # constants of the premises too: a neutral certificate's premises include the withheld ones, whose
            # constants (e.g. a number) may appear nowhere in the visible problem's universe
            "background": to_json(tuple(sorted(_well_sorted(pack, calc.background_set.facts(
                _constants(universe) | {a for f in (*premises, goal, *calc.background_set.listed) for a in atoms(f)}),
                (*premises, goal, *universe.literals)), key=repr)))}


def _well_sorted(pack, facts, formulas):
    """Interpreted facts over an open sort are computed for every constant at every position; keep those
    whose constants have the argument sorts (in a two-sort pack, differ(ada, sales) is not a theory fact).
    Constants of unknown sort are kept."""
    sig = pack.signature
    if sig is None or len(sig.sorts) < 2:
        return facts
    sorts = {}
    for g in formulas:  # one formula at a time: a universe literal may read a constant as a proposition
        try:
            sorts.update((c, t) for c, t in sig.infer([g]).items() if t != PROP)
        except (ValueError, KeyError):
            continue
    ok = lambda f: (not isinstance(f, tuple) or f[0] not in sig.symbols
                    or all(sorts.get(a, t) == t for a, t in zip(f[1:], sig.symbols[f[0]].args)))
    return frozenset(f for f in facts if ok(f))


def _constants(universe) -> set:
    """Constants of the universe's formulas: the arguments interpreted facts may take in a derivation."""
    return {a for f in universe.literals for a in atoms(f)}


def proof_json(witness) -> list:
    """A witness proof as certificate steps: [{"kind", "head", "parents"}] in proof order."""
    return [{"kind": rule.family, "head": to_json(head), "parents": to_json(parents)} for rule, head, parents in witness.steps]
