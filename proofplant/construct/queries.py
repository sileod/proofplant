"""Analysis of a ground claim or a finite set of typed substitutions in one world."""
from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import product

from .calculus import Analysis, Closure, analyze
from .oracle import Undecided, query, session_for
from .signature import parse, validate_term
from .terms import is_ground, subst, variables


@dataclass
class GroundAnalysis:
    label: str
    analysis: Analysis


def ground_instances(pack, premises, pattern, only=None):
    """Binding tuple (in sorted variable order) -> canonical ground formula.

    A variable ranges over its sort's fixed constants, or the constants of its sort in the
    premises for an open sort. Prop slots range over premise atoms. A constant written only
    in the query stays bound where it occurs, but does not enlarge an open slot's domain.
    The bound is the product of the domain sizes, once per distinct variable. Excluded
    argument values are filtered before canonicalization. There is no sampling or depth cap.
    `only`: restrict every domain to these names (e.g. the names the passage states).
    """
    sig = pack.signature
    premises = list(premises)
    formulas = [*premises, pattern]
    for f in formulas:
        validate_term(sig, f)
    kinds = sig.infer(formulas)
    named = {c: sort for axiom in sig.axioms for c, sort in getattr(axiom, "declares", {}).items()}
    named.update(sig.infer([*premises, *pack.implicit]))  # bare constants live in pack.constants
    names = sorted(variables(pattern))
    domains = []
    for name in names:
        sort = kinds[name]
        fixed = getattr(sig.sorts.get(sort), "fixed", ())
        domain = dict(fixed) if fixed else (c for c, s in named.items() if s == sort)
        domains.append(sorted(c for c in domain if only is None or c in only))
    instances = {}
    for binding in product(*domains):
        goal = subst(pattern, dict(zip(names, binding)))
        if sig.allowed(goal):
            instances[binding] = pack.calculus.canonical(goal)
    return instances


@dataclass
class Decisions:
    yes: frozenset
    unknown: frozenset


def _decide(pack, premises, goals, negate=False, entails=None):
    yes, unknown = set(), set()
    ask = session_for(pack, premises) if entails is None else entails
    for goal in goals:
        try:
            if ask(pack.negate(goal) if negate else goal):
                yes.add(goal)
        except Undecided:
            unknown.add(goal)
    return Decisions(frozenset(yes), frozenset(unknown))


@dataclass
class Removal:
    # All differences are established in both contexts. Indices in leave_one_out are premise indices.
    gained_answers: frozenset
    lost_answers: frozenset
    gained_possibilities: frozenset
    unknown: frozenset
    unknown_negations: frozenset


@dataclass
class PatternAnalysis:
    instances: dict
    semantic_answers: frozenset
    calculus_answers: frozenset
    unknown: frozenset
    # Negations are checked only when computing deletion diagnostics.
    refutations: Decisions | None
    leave_one_out: tuple[Removal, ...]
    tautological_answers: frozenset
    stated_answers: frozenset
    unknown_triviality: frozenset

    @property
    def nontrivial_answers(self):
        return self.semantic_answers - self.tautological_answers - self.stated_answers - self.unknown_triviality


def require_consistent(pack, premises):
    """Inconsistent premises entail everything: refuse them rather than report every filler."""
    if premises and pack.entails(premises, pack.negate(premises[0])):
        raise ValueError("inconsistent premises")


def query_analysis(pack, premises, query, *, leave_one_out=True, only=None,
                   refute=False) -> GroundAnalysis | PatternAnalysis:
    """Analyze a ground formula or pattern (tuple or prefix DSL) under the pack's semantics.

    A ground contradiction analyzes the proof of the negated query. A neutral or unknown
    label analyzes the visible query. For patterns all admissible ground instances join one
    calculus universe. Answer sets contain canonical formulas, including derivable theory facts.
    Semantic answers expose stated and zero-premise answers, and exclude both from nontrivial answers.
    A timeout on the zero-premise test leaves the answer's triviality unknown.

    With the domain held fixed, removing premises in a monotone logic can lose entailments.
    It can also widen the possible set: a previously entailed negation stops following.
    Unknown on either side cannot establish a change.
    """
    query = parse(query) if isinstance(query, str) else query
    calc = pack.calculus
    premises = list(premises)
    if not all(is_ground(p) for p in premises):
        raise ValueError("premises must be ground")
    if is_ground(query):
        if pack.signature is not None:
            for f in [*premises, query]:
                validate_term(pack.signature, f)
        premises = [calc.canonical(p) for p in premises]
        goal = calc.canonical(query)
        universe = pack.universe([*premises, goal])
        try:
            require_consistent(pack, premises)
            label = pack.label(premises, goal)
        except Undecided:
            label = "unknown"
        if label == "contradiction":
            goal = pack.negate(goal)
        return GroundAnalysis(label, analyze(calc, premises, goal, universe))

    instances = ground_instances(pack, premises, query, only)
    premises = [calc.canonical(p) for p in premises]
    goals = sorted(set(instances.values()), key=repr)
    closure = Closure(calc, premises, pack.universe([*premises, *goals]))
    derived = frozenset(g for g in goals if g in closure.round or g in calc.background_set)
    entails = session_for(pack, premises)
    try:
        if premises and entails(pack.negate(premises[0])):
            raise ValueError("inconsistent premises")
    except Undecided:
        return PatternAnalysis(instances, frozenset(), derived, frozenset(goals), None, (),
                               frozenset(), frozenset(), frozenset())
    answers = _decide(pack, premises, goals, entails=entails)
    refuted, removals = None, []
    if leave_one_out or refute:  # `refute`: refutations without the per-premise deletion loop
        refuted = _decide(pack, premises, goals, negate=True, entails=entails)
    if leave_one_out:
        for i in range(len(premises)):
            subset = premises[:i] + premises[i+1:]
            sub_entails = session_for(pack, subset)
            after = _decide(pack, subset, goals, entails=sub_entails)
            negatives = _decide(pack, subset, goals, negate=True, entails=sub_entails)
            removals.append(Removal(after.yes - answers.yes - answers.unknown,
                                    answers.yes - after.yes - after.unknown,
                                    refuted.yes - negatives.yes - negatives.unknown,
                                    after.unknown, negatives.unknown))
    tautologies = _decide(pack, [], sorted(answers.yes, key=repr))
    return PatternAnalysis(instances, answers.yes, derived, answers.unknown, refuted, tuple(removals),
                           tautologies.yes, answers.yes.intersection(premises), tautologies.unknown)


COUNTERMODEL_KEYS = {"pack", "label", "premises", "hypothesis", "evidence", "smt2", "smt2_contradiction", "countermodels"}


def check_bound(cert: dict, pack) -> list:
    """certcheck.check, bound to the pack and to the problem the certificate states. certcheck verifies a
    certificate against what it carries (rules, background, SMT queries); here the trusted pack recomputes
    those: the label of the visible premises (all premises minus `withheld`), the two label queries the
    models must satisfy, the rules, and the background facts a proof may cite."""
    from ..certcheck import tupled, check, check_countermodels
    from .certificate import certificate_fields
    try:
        if pack.name != cert["pack"] or not isinstance(cert["premises"], (tuple, list)):
            return ["wrong pack or premises"]
        ps, hyp, label = tuple(map(tupled, cert["premises"])), tupled(cert["hypothesis"]), cert["label"]
        visible, canon = list(ps), pack.calculus.canonical
        for w in map(tupled, cert.get("withheld", ())):  # canonical multiset subtraction: export may reorder same(b,a)
            hit = next((i for i, p in enumerate(visible) if canon(p) == canon(w)), None)
            if hit is None:
                return ["a withheld premise the certificate does not state"]
            del visible[hit]
        for f in (*ps, hyp):
            validate_term(pack.signature, f)
            if not is_ground(f):
                return ["expected ground formulas"]
        if cert.get("evidence") == "countermodels" and (label != "neutral" or set(cert) - COUNTERMODEL_KEYS):
            return ["a countermodel-only certificate claims neutrality of its premises and nothing else"]
        errors = []
        if pack.label(visible, hyp) != label:
            errors.append("label differs from the pack's semantics on the visible premises")
        if "smt2" in cert or "countermodels" in cert:
            recomputed = {"smt2": query(pack.signature, visible, hyp).to_smt2(),
                          "smt2_contradiction": query(pack.signature, visible, pack.negate(hyp)).to_smt2()}
            # the certificate's own SMT-LIB text is never trusted here: the models are checked against queries
            # recompiled from the problem (z3's text differs run to run, so it is not compared either)
            errors += check_countermodels({**cert, **recomputed})
        if "proof" in cert:
            goal = tupled(cert["goal"])
            if canon(goal) != canon(pack.negate(hyp) if label == "contradiction" else hyp):
                errors.append("proof goal does not match the hypothesis and label")
            if len(visible) < len(ps) and pack.entails(ps, pack.negate(goal)):
                errors.append("the restored premises are inconsistent with the goal")
            # rules, universe and background are rebuilt from the public problem, one scope each: the proof's
            # premises (restored ones included) and, for a neutral, the visible premises. The universe is the
            # exporter's convention, closed under the hypothesis. A narrowed universe or an omitted background
            # fact would make optional steps look mandatory.
            def fields(premises, g):
                ref = certificate_fields(pack, premises, g, pack.universe([*premises, hyp]))
                return json.loads(json.dumps({f: ref[f] for f in ("rules", "unordered", "universe", "background")}))
            scopes = [(cert, fields(ps, goal), ("rules", "unordered", "universe", "background"))]
            if len(visible) < len(ps) or "visible" in cert:
                scopes.append((cert.get("visible") or {}, fields(visible, hyp), ("universe", "background")))
            for scope, ref, keys in scopes:
                for f in keys:
                    if json.loads(json.dumps(scope.get(f))) != ref[f]:
                        errors.append(f"certificate {f} differ from the problem's" + (" (visible)" if scope is not cert else ""))
        return check(cert) + errors
    except Undecided as err:
        return [f"undecided: {err}"]
    except (KeyError, TypeError, ValueError, IndexError) as err:
        return [str(err)]
