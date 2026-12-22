"""Inference calculi as data, and exact structural analysis of what a conclusion requires.

A calculus is a set of named rule schemas `premises ⊢ conclusion` over formulas with metavariables.
Analysis runs the provenance chase (proofplant.core.provenance) with every *rule application* (step)
counted as a premise of what it derives. A minimal support is then a minimal proof: a set of steps
and given premises from which the conclusion follows, minimal under inclusion. Two proofs using the
same premises but different steps are distinct; so are proofs applying a rule a different number of
times. From one fixpoint:

  proofs              minimal proofs (sets of steps and premises)
  premise_supports    minimal premise sets with some proof (the notion of minimal justification
                      used for semantic oracles; several proofs can share one)
  required_rules      multiset of rule applications in every proof (multiset intersection)
  mandatory_premises  premises in every proof
  depth, size         shortest proof height, fewest steps

All are exact relative to the calculus restricted to a finite universe of formulas (`Universe`), which
bounds rules that build larger formulas (hypothetical syllogism, Barbara, conjunction introduction), and are
None/flagged when the chase was capped. They say nothing about other calculi or about cognition.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import itertools
from itertools import product
from typing import Callable, Iterable, Optional

from ..core.provenance import provenance_chase
from .terms import canonical, is_ground, is_var, matches, subformulas, subterms, subst, unifiers, variables

_FORMULA_CONNECTIVES = frozenset(("not", "and", "or", "->", "<->", "xor"))


@dataclass(frozen=True)
class Rule:
    name: str
    premises: tuple
    conclusion: object
    kind: Optional[str] = None  # reasoning kind certificates count; schemas that differ only in argument
                                # order or position (symmetric constraints, domain slots) share one

    @property
    def family(self) -> str:
        return self.kind or self.name


def _instance(general: Rule, special: Rule, unordered) -> bool:
    """`special` is an instance of `general`: some substitution maps general's conclusion and premises (as a
    multiset) onto special's, modulo unordered argument groups; special's metavariables are held fixed."""
    if len(general.premises) != len(special.premises):
        return False
    fixed = {}

    def freeze(x):
        if is_var(x):
            return fixed.setdefault(x, "\0" + x)
        return tuple(freeze(y) if i else y for i, y in enumerate(x)) if isinstance(x, tuple) else x
    target, prems = freeze(special.conclusion), [freeze(p) for p in special.premises]
    for perm in itertools.permutations(prems):
        stack = [(0, s0) for s0 in matches(general.conclusion, target, {}, unordered)]
        while stack:
            i, s0 = stack.pop()
            if i == len(perm):
                return True
            stack += [(i + 1, s1) for s1 in matches(general.premises[i], perm[i], s0, unordered)]
    return False


@dataclass(frozen=True)
class Witness:
    """One proof (Analysis.witness): `steps` are rule applications (rule, head, parents), each after the steps
    deriving its parents; `premises` are the given facts it uses."""
    steps: tuple
    premises: frozenset

    @property
    def heads(self) -> frozenset:
        return frozenset(h for _, h, _ in self.steps)

    def step_ids(self) -> list:
        return [step_id(*x) for x in self.steps]


class Universe:
    """Formulas a derivation may pass through: subformulas of the inputs, their negations, and the
    pack's closed connectives (e.g. implication, or "all A are B") applied to those. A membership test,
    never enumerated."""

    def __init__(self, formulas: Iterable, negate: Callable, closed: tuple = ("->",), schematic=frozenset(),
                 stacked: bool = True, *, nested=None, connectives=None):
        """`schematic`: atoms standing for arbitrary formulas (most general instances); their negations are
        left out, since negating an instance of one may cancel a negation instead of adding one. `stacked`:
        also admit the double negation of each negated subformula, which a rule such as modus tollens on a
        negated antecedent concludes (from "if not A then B" and "not B", "not not A").
        Entity arguments of atomic predicates stay in `literals` so `_built` can form new ground atoms over
        them, but only genuine subformulas (through `connectives` and `nested` formula positions) are negated
       ."""
        formulas = tuple(formulas)
        self.closed, self.negate = frozenset(closed), negate
        self.nested = nested or {}
        ops = _FORMULA_CONNECTIVES if connectives is None else frozenset(connectives)
        all_terms = {f for x in formulas for f in subterms(x)}
        forms = {f for x in formulas for f in subformulas(x, ops, nested=self.nested)}
        self.literals = all_terms | {negate(f) for f in forms if f not in schematic}
        if stacked:
            self.literals |= {("not", f) for f in forms if isinstance(f, tuple) and f[0] == "not" and f not in schematic}
        self.unordered = None  # the argument groups its literals are canonical under, once canonicalized

    def canonicalized(self, calculus) -> "Universe":
        """This universe with every literal in `calculus`'s canonical form. Rule conclusions are canonicalized
        before the membership test, so a universe built from raw formulas would drop every derived formula
        whose operands are not in canonical order (an MP conclusion "z or g" where canonical is "g or z")."""
        if not calculus.unordered or self.unordered == calculus.unordered:
            return self
        u = Universe.__new__(Universe)
        u.__dict__.update(self.__dict__)
        u.literals = {calculus.canonical(f) for f in self.literals}
        u.unordered = calculus.unordered
        return u

    def _built(self, f) -> bool:
        return isinstance(f, tuple) and f[0] in self.closed and all(a in self.literals for a in f[1:])

    def _nested(self, f) -> bool:
        # Give formula arguments one more layer of construction over input literals.
        return isinstance(f, tuple) and f[0] in self.closed and f[0] in self.nested and all(
            a in self.literals or (i in self.nested[f[0]] and self._built(a))
            for i, a in enumerate(f[1:]))

    def __contains__(self, f) -> bool:
        if f in self.literals:
            return True
        n = self.negate(f)
        return self._built(f) or self._built(n) or bool(self.nested and (self._nested(f) or self._nested(n)))


class Background:
    """Theory facts: in every closure, stated by no instance. Listed facts (`Signature.background`) are
    stored; the true instances of interpreted symbols (`Symbol.holds`) are computed when a rule asks for
    them. Either kind is used the same way: membership, and the facts matching a premise pattern.
    An interpreted symbol over an open sort (domain None, e.g. "X and Y differ" over people) is decided only
    for bound arguments: its instances are never enumerated, so rules bind those arguments elsewhere."""

    def __init__(self, listed=(), signature=None):
        self.listed = tuple(dict.fromkeys(listed))  # in signature order: construction draws from it
        self._listed = frozenset(self.listed)
        self.interpreted = {} if signature is None else {
            name: (sym.holds, tuple(tuple(c for c, _ in signature.sorts[a].fixed) or None for a in sym.args))
            for name, sym in signature.interpreted.items()}

    def __contains__(self, f) -> bool:
        if f in self._listed:
            return True
        spec = self.interpreted.get(_head(f))
        return spec is not None and len(f) == len(spec[1]) + 1 and \
            all(dom is None or a in dom for a, dom in zip(f[1:], spec[1])) and spec[0](*f[1:])

    def __bool__(self) -> bool:
        return bool(self.listed or self.interpreted)

    def interprets(self, p) -> bool:
        return _head(p) in self.interpreted

    def deferred(self, p, s) -> bool:
        """An interpreted pattern with an unbound argument over an open sort: decidable only once bound."""
        q = subst(p, s)
        return any(is_var(a) and dom is None for a, dom in zip(q[1:], self.interpreted[p[0]][1]))

    def solutions(self, p, s):
        """(fact, s2) for each true instance of the interpreted pattern p extending s: the unbound
        arguments range over their closed sorts, and a bound one outside its sort makes no fact. An unbound
        argument over an open sort makes none either (see `deferred`)."""
        holds, domains = self.interpreted[p[0]]
        q = subst(p, s)
        if any(dom is None and is_var(a) or dom is not None and not is_var(a) and a not in dom
               for a, dom in zip(q[1:], domains)):
            return
        free = [i for i, a in enumerate(q[1:], 1) if is_var(a)]
        for values in product(*(domains[i - 1] for i in free)):
            f = list(q)
            for i, v in zip(free, values):
                f[i] = v
            f = tuple(f)
            if holds(*f[1:]):
                for s2 in matches(q, f, s):  # rejects a repeated variable bound two ways
                    yield f, s2

    def facts(self, constants=None) -> frozenset:
        """Listed facts and the true interpreted facts over `constants` (all of a sort's, by default):
        what a certificate states as theory, enough for a checker to re-derive everything."""
        out = set(self.listed)
        for name, (holds, domains) in self.interpreted.items():
            doms = [() if d is None and constants is None else sorted(constants, key=str) if d is None
                    else d if constants is None else [c for c in d if c in constants] for d in domains]
            out |= {(name, *args) for args in product(*doms) if holds(*args)}
        return frozenset(out)


class Calculus:
    def __init__(self, rules: Iterable[Rule], signature=None, builds: Iterable[str] = (),
                 closed: Optional[Iterable[str]] = None):
        """`signature` (construct.signature.Signature), if given, supplies unordered argument groups
        (matching and equality modulo symmetry), typed leaves for construction and theory facts, and
        every rule is checked against it. `builds` names connectives that rules may construct in the
        proof universe (added to the signature's formula-building symbols to form `closed`, which is
        part of the calculus identity); `closed` overrides that set explicitly."""
        if closed is not None and builds:
            raise ValueError("pass builds or closed, not both")
        builds = tuple(dict.fromkeys(builds))
        if unknown := sorted(set(builds) - _FORMULA_CONNECTIVES):
            raise ValueError(f"builds names unknown connectives: {unknown}")
        if signature is not None and (absent := sorted(set(builds) - set(signature.connectives))):
            raise ValueError(f"builds names connectives absent from the signature: {absent}")
        self.rules = {r.name: r for r in rules}
        self.signature = signature
        if signature is not None:
            signature.check_interpreted()
            for r in self.rules.values():
                signature.check_rule(r)
        if closed is None:
            self.builds = builds
            self.closed = ((*(n for n, s in signature.symbols.items() if s.ret == "Prop"), *builds)
                           if signature is not None else builds)
        else:
            self.closed = tuple(dict.fromkeys(closed))
            self.builds = tuple(h for h in self.closed if h in _FORMULA_CONNECTIVES)
        self.unordered = signature.unordered if signature is not None else {}
        self.distinct_args = signature.distinct_args if signature is not None else {}
        # Two schemas that differ only in the order of unordered operands (a left and a right disjunctive
        # syllogism) become one schema here, and every application would count twice: several proofs, no
        # mandatory step. Rejected; schemas that are plain renamings of each other are visible as written.
        for a, b in itertools.combinations(self.rules.values(), 2) if self.unordered else ():
            if (_instance(a, b, self.unordered) and _instance(b, a, self.unordered)
                    and not (_instance(a, b, {}) and _instance(b, a, {}))):
                raise ValueError(f"rules {a.name} and {b.name} are the same schema modulo unordered arguments: "
                                 "every application would count twice (several proofs, no mandatory step)")
        self.background = tuple(self.canonical(f) for f in signature.background) if signature is not None else ()
        self.background_set = Background(self.background, signature)  # membership covers interpreted facts
        if self.background_set:
            heads = signature.background_heads
            if not all(any(not (isinstance(p, tuple) and p[0] in heads) for p in r.premises)
                       for r in self.rules.values()):
                raise ValueError("a rule with only background premises would derive from the theory alone")

    def canonical(self, f):
        return canonical(f, self.unordered) if self.unordered else f

    def kinds(self, names) -> Counter:
        """Schema names (a plan, or a Counter of them) as a multiset of reasoning kinds."""
        names = names.elements() if isinstance(names, Counter) else names
        return Counter(self.rules[n].family for n in names)

    @property
    def families(self) -> list:
        return sorted({r.family for r in self.rules.values()})

    def instances(self, rule: Rule, closure, universe: Universe):
        """Ground applications of `rule` over the closure: (conclusion, parents). Structured premises
        are matched first; once a premise is ground it is a set lookup."""
        prems = sorted(enumerate(rule.premises), key=lambda ip: (self.background_set.interprets(ip[1]), is_var(ip[1])))
        closure = set(closure)

        def join(k, s, parents):
            if k == len(prems):
                c = self.canonical(subst(rule.conclusion, s))
                if is_ground(c) and c in universe:
                    yield c, tuple(parents[i] for i in range(len(prems)))
                return
            i, p = prems[k]
            if self.background_set.interprets(p):
                for f, s2 in self.background_set.solutions(p, s):
                    yield from join(k + 1, s2, {**parents, i: f})
                return
            p = subst(p, s)
            if is_ground(p):
                p = self.canonical(p)
                if p in closure:
                    yield from join(k + 1, s, {**parents, i: p})
                return
            for f in closure:
                for s2 in unifiers(p, f, s, self.unordered):
                    yield from join(k + 1, s2, {**parents, i: f})

        yield from join(0, {}, {})


ANY = object()  # index bucket of facts a bare metavariable premise may match


def _head(f):
    return f[0] if isinstance(f, tuple) else None


class Closure:
    """Everything the calculus derives from some premises inside a universe, as a hypergraph.

    A semi-naive chase: in round r, only joins with at least one premise first derived in round r-1
    are tried, with that premise matched first and the others looked up by head symbol (or by value,
    once ground). `round[f]` is the height of f's shallowest derivation; `edges[f]` lists every rule
    application deriving f as (rule, parents). Matching, the expensive part, happens once here;
    certificates are read off the hypergraph.

    Introduction rules (A, B ⊢ A ∧ B), whose conclusion must already be a formula of the universe and
    fixes every premise, run backward instead: their ground instances are read off the universe once,
    and each round only checks which have all premises derived. Forward, they would pair every new
    fact with every fact and discard nearly all of the results.

    `max_round` (0: none) stops the chase after that round, and `max_facts` (0: none) after the first round
    that ends with more facts: `round` and the earliest edges of every fact derived by then are exact, but
    deeper facts and later edges are missing, so certificates other than `Analysis.witness` and the depth of a
    derived fact need the full closure.
    """

    def __init__(self, calculus: "Calculus", premises: Iterable, universe: "Universe", max_round: int = 0,
                 max_facts: int = 0):
        universe = universe.canonicalized(calculus)
        self.calculus, self.universe = calculus, universe
        self.round, self.edges = {}, {}
        # forward search work per round (round 0 empty): candidate tests (a fact tried against a rule premise,
        # seed or join, and each backward instance checked) and rule applications found, edges included
        self.tests, self.applications, self._n = [0], [0], 0
        self._by_head, self._by_arg = {}, {}
        self._schedule, backward = [], []
        for r in calculus.rules.values():
            if self._backward(r, universe):
                backward.append((r, self._instances_from_universe(r, universe)))
            else:
                # interpreted premises last: they are solved over a sort, cheapest once their arguments are bound
                self._schedule.append((r, sorted(range(len(r.premises)),
                                                 key=lambda i: (calculus.background_set.interprets(r.premises[i]),
                                                                is_var(r.premises[i])))))
        delta = []
        for f in [*premises, *calculus.background]:
            if f not in self.round:
                self.round[f] = 0
                self._index(f)
                delta.append(f)
        # Background facts alone derive nothing (every rule has a non-background premise: Calculus
        # checks it), so they are known from the start but never the new fact a join starts from.
        delta = [f for f in delta if f not in calculus.background_set]
        r = 0
        while delta and not (max_round and r >= max_round) and not (max_facts and len(self.round) > max_facts):
            r += 1
            new, self._n, found = {}, 0, 0
            for rule, order in self._schedule:
                for j in range(len(rule.premises)):
                    for f in delta:
                        self._n += 1
                        for s in matches(rule.premises[j], f, {}, calculus.unordered):
                            for head, parents in self._join(rule, order, j, s, {j: f}):
                                found += 1
                                if head not in self.round and head not in new:
                                    new[head] = []
                                step = (rule, parents)
                                bucket = self.edges.setdefault(head, [])
                                if step not in bucket:
                                    bucket.append(step)
                                    for x in parents:  # a computed theory fact, known from the start once used
                                        self.round.setdefault(x, 0)
            fresh = set(delta)
            for rule, insts in backward:
                self._n += len(insts)
                for head, parents in insts:
                    if any(x in fresh for x in parents) and all(x in self.round or x in calculus.background_set
                                                                for x in parents):
                        if head not in self.round and head not in new:
                            new[head] = []
                        found += 1
                        bucket = self.edges.setdefault(head, [])
                        if (rule, parents) not in bucket:
                            bucket.append((rule, parents))
                            for x in parents:
                                self.round.setdefault(x, 0)
            for f in new:
                self.round[f] = r
                self._index(f)
            delta = list(new)
            self.tests.append(self._n)
            self.applications.append(found)

    @staticmethod
    def _backward(rule, universe) -> bool:
        c = rule.conclusion
        # then membership in the universe means being one of its literals (see Universe.__contains__)
        return (isinstance(c, tuple) and c[0] not in universe.closed and c[0] != "not" and "not" not in universe.closed
                and variables(c) >= set().union(*map(variables, rule.premises)))

    def _instances_from_universe(self, rule, universe):
        out, unordered = [], self.calculus.unordered
        for lit in universe.literals:
            if _head(lit) != rule.conclusion[0]:
                continue
            head = self.calculus.canonical(lit)
            for s in matches(rule.conclusion, head, {}, unordered):
                parents = tuple(self.calculus.canonical(subst(p, s)) for p in rule.premises)
                if (head, parents) not in out:
                    out.append((head, parents))
        return out

    def _index(self, f):
        """Facts by head, and by (head, constant argument): a fact matching a pattern has each of the
        pattern's constant arguments among its own (at any position, so unordered groups are covered).
        Negated compounds `("not", (inner_head, *args))` are also indexed by `(("not", inner_head), arg)`
        so negated patterns do not scan the entire `"not"` bucket."""
        h = _head(f)
        self._by_head.setdefault(h, []).append(f)
        if isinstance(f, tuple):
            for a in set(f[1:]):
                if isinstance(a, str):
                    self._by_arg.setdefault((h, a), []).append(f)
            if h == "not" and len(f) == 2 and isinstance(f[1], tuple):
                inner = f[1]
                nh = ("not", inner[0])
                self._by_head.setdefault(nh, []).append(f)
                for a in set(inner[1:]):
                    if isinstance(a, str):
                        self._by_arg.setdefault((nh, a), []).append(f)

    def _candidates(self, p):
        if is_var(p):
            return list(self.round)
        h = _head(p)
        if isinstance(p, tuple) and h == "not" and len(p) == 2 and isinstance(p[1], tuple) and not is_var(p[1][0]):
            inner = p[1]  # a variable inner head (no rule has one today) falls through to the whole "not" bucket
            nh = ("not", inner[0])
            keys = [(nh, a) for a in inner[1:] if isinstance(a, str) and not is_var(a)]
            if keys:
                return min((self._by_arg.get(k, ()) for k in keys), key=len)
            return self._by_head.get(nh, ())
        keys = [(h, a) for a in p[1:] if isinstance(a, str) and not is_var(a)] if isinstance(p, tuple) else []
        if keys:
            return min((self._by_arg.get(k, ()) for k in keys), key=len)
        return self._by_head.get(h, ())

    def _join(self, rule, order, fixed, s, bound):
        rest = [i for i in order if i != fixed]
        unordered = self.calculus.unordered

        def go(k, s, bound):
            if k == len(rest):
                c = self.calculus.canonical(subst(rule.conclusion, s))
                if is_ground(c) and c in self.universe:
                    yield c, tuple(bound[i] for i in range(len(rule.premises)))
                return
            i = rest[k]
            if self.calculus.background_set.interprets(rule.premises[i]):  # computed, never stored
                for f, s2 in self.calculus.background_set.solutions(rule.premises[i], s):
                    yield from go(k + 1, s2, {**bound, i: f})
                return
            p = subst(rule.premises[i], s)
            if is_ground(p):
                p = self.calculus.canonical(p)
                self._n += 1
                if p in self.round:
                    yield from go(k + 1, s, {**bound, i: p})
                return
            for f in self._candidates(p):
                self._n += 1
                for s2 in matches(p, f, s, unordered):
                    yield from go(k + 1, s2, {**bound, i: f})
        yield from go(0, s, bound)

    def restricted(self, universe: "Universe") -> "Closure":
        """The closure the chase would build over the same premises inside a smaller universe, read off this
        one without matching: the chase is monotone, so every rule application of the smaller chase is an
        edge here. Keeps the edges whose conclusion is in `universe` and whose parents are kept, with
        rounds recomputed as the earliest round all parents of some edge are known."""
        universe = universe.canonicalized(self.calculus)
        sub = Closure.__new__(Closure)
        sub.calculus, sub.universe, sub._by_head, sub._by_arg, sub._schedule = self.calculus, universe, {}, {}, []
        sub.tests = sub.applications = None  # the shared chase's work is not this universe's: unknown
        sub.round = {f: 0 for f, r in self.round.items() if r == 0}
        ok = {h: [e for e in es] for h, es in self.edges.items() if h in universe or h in sub.round}
        pending, r = {h for h in ok if h not in sub.round}, 0
        while pending:
            r += 1
            new = {h for h in pending if any(all(x in sub.round for x in ps) for _, ps in ok[h])}
            if not new:
                break
            for h in new:
                sub.round[h] = r
            pending -= new
        sub.edges = {}
        for h, es in ok.items():
            kept = [(rule, ps) for rule, ps in es if all(x in sub.round for x in ps)]
            if kept and h in sub.round:
                sub.edges[h] = kept
        return sub

    def ancestors(self, goal) -> set:
        """Facts some derivation of goal passes through."""
        seen, stack = set(), [goal]
        while stack:
            f = stack.pop()
            if f in seen:
                continue
            seen.add(f)
            for _, parents in self.edges.get(f, ()):
                stack.extend(parents)
        return seen


class StepId(tuple):
    """A rule application in a proof, ("step", family, head, parents). Equal to and serialized as that tuple; its
    type tells it apart from a pack formula of the same form (a ternary predicate named step)."""
    __slots__ = ()


def step_id(rule: Rule, head, parents) -> StepId:
    return StepId(("step", rule.family, head, parents))


def _same_step(rule: Rule, head, parents) -> tuple:
    return rule.family, head, frozenset(parents)


def rule_of(x) -> Optional[str]:
    """Rule name of a step id, None for a premise."""
    return x[1] if isinstance(x, StepId) else None


def rule_counts(proof) -> Counter:
    return Counter(r for r in map(rule_of, proof) if r is not None)


class Analysis:
    """Certificates for one goal, layered by cost.

    Cheap and exact, from the chase hypergraph alone:
      derivable, depth (round of first derivation = height of the shallowest proof),
      mandatory_steps / mandatory_premises (in every proof: removing it alone makes the goal
      underivable; only a witness proof's members need testing), topology.
    On demand (minimal-proof enumeration over the goal's ancestors, capped at `cap`):
      proofs, n_proofs, required_rules (multiset intersection), size, premise_supports, exact.
    `requires(want)` answers "are these rule applications mandatory?" from the mandatory steps.
    """

    def __init__(self, calculus, closure, premises, goal, cap=256):
        self.calculus, self.closure, self.goal, self.cap = calculus, closure, goal, cap
        self.premises = [p for p in premises]
        # An interpreted goal can be true even if no join asked the closure to record it.
        self.derivable = closure is not None and (goal in closure.round or goal in calculus.background_set)
        self._enum = None
        # empty for an underivable goal, so reading them is never an AttributeError
        self.relevant, self.edges, self.given = set(), [], set()
        if self.derivable:
            self.relevant = closure.ancestors(goal)
            # in a fixed order (relevant is a set): capped enumeration and edge-order metrics then do not vary
            # with PYTHONHASHSEED
            self.edges = [(rule, head, parents) for head in sorted(self.relevant, key=repr)
                          for rule, parents in closure.edges.get(head, ())]
            # background facts (theory) start proofs like premises, but are never reported as premises
            premises = set(self.premises)
            self.given = {p for p in self.relevant if p in premises or p in calculus.background_set}

    # --- cheap ------------------------------------------------------------------------------------------

    @property
    def depth(self) -> Optional[int]:
        return self.closure.round.get(self.goal, 0) if self.derivable else None

    def _propagate(self, skip=None, skip_premise=None):
        """Forward closure of the given premises over the relevant edges, without the step `skip` (as
        `_same_step`, permuted copies included) or the premise `skip_premise`. Returns the derived facts
        and, for each derived fact, the index of the edge that first produced it."""
        have = {p for p in self.given if p != skip_premise}
        producer, waiting, users = {}, {}, {}
        frontier = list(have)
        for k, (rule, head, parents) in enumerate(self.edges):
            if skip is not None and _same_step(rule, head, parents) == skip:
                continue
            need = {x for x in parents if x not in have}
            if not need:
                if head not in have:
                    have.add(head)
                    producer[head] = k
                    frontier.append(head)
            else:
                waiting[k] = len(need)
                for x in need:
                    users.setdefault(x, []).append(k)
        while frontier:
            f = frontier.pop()
            for k in users.get(f, ()):
                waiting[k] -= 1
                if waiting[k] == 0:
                    head = self.edges[k][1]
                    if head not in have:
                        have.add(head)
                        producer[head] = k
                        frontier.append(head)
        return have, producer

    def _reaches(self, skip_edge=None, skip_premise=None) -> bool:
        """Is the goal derivable from the given premises over the relevant edges, without one of them?"""
        skip = None if skip_edge is None else _same_step(*self.edges[skip_edge])
        return self.goal in self._propagate(skip, skip_premise)[0]

    def proof_without(self, step) -> Optional[list]:
        """One proof of the goal that never makes `step` (a step id; permuted copies included), as a list
        of step ids, or None if every proof makes it. The witness of a failed necessity claim."""
        have, producer = self._propagate((step[1], step[2], frozenset(step[3])))
        if self.goal not in have:
            return None
        out, stack, seen = [], [self.goal], set()
        while stack:
            f = stack.pop()
            if f in seen or f not in producer:
                continue
            seen.add(f)
            rule, head, parents = self.edges[producer[f]]
            out.append(step_id(rule, head, parents))
            stack.extend(parents)
        return out

    def witness(self) -> "Witness":
        """One proof of the goal, ordered: each derived fact through an edge with the earliest parents, the
        steps by the round of their head. Every tie is broken by repr, never by edge index or set order, so
        the proof does not depend on PYTHONHASHSEED. Cached; None when the goal is not derivable."""
        if not self.derivable:
            return None
        if not hasattr(self, "_witness_cache"):
            edges, prem = self._witness()
            rnd = self.closure.round
            order = sorted(edges, key=lambda k: (rnd[self.edges[k][1]], repr(self.edges[k])))
            self._witness_cache = Witness(tuple(self.edges[k] for k in order), frozenset(prem))
        return self._witness_cache

    def _witness(self):
        """Edge indices and premises of one proof (each fact through an edge of earliest parents). Ties go to
        the edge with the smallest repr, not the first in `edges`, whose order follows set iteration and so
        PYTHONHASHSEED: the proof must not depend on it."""
        rnd, best = self.closure.round, {}
        for k, (rule, head, parents) in enumerate(self.edges):
            key = (max((rnd[x] for x in parents), default=-1), repr((rule, parents)))
            if key[0] < rnd[head] and (head not in best or key < best[head][0]):
                best[head] = (key, k)
        edges, prem, stack, seen = set(), set(), [self.goal], set()
        while stack:
            f = stack.pop()
            if f in seen:
                continue
            seen.add(f)
            if f in self.given:
                prem.add(f)
                continue
            k = best[f][1]
            edges.add(k)
            stack.extend(self.edges[k][2])
        return edges, prem

    def _dependencies(self) -> dict:
        """For each relevant fact, the steps, premises and derived facts without which it is not
        derivable, as a bitset over `tokens` (a step with its permuted copies, a non-background premise,
        or a derived fact: a fact depends on itself), all computed at once and cached. A derivation
        through an edge depends on the edge and on what its parents depend on; alternatives (other edges,
        being given) intersect. Per bit this is the complement of
        reachability with that token removed, a least fixed point, so the bitsets are the greatest fixed
        point: start from all bits (also right for facts on cycles) and descend. Returns (tokens, deps)."""
        if not hasattr(self, "_deps_cache"):
            self._deps_cache = self._compute_dependencies()
        return self._deps_cache

    def _compute_dependencies(self) -> tuple:
        bg = self.calculus.background_set
        tokens = {}
        for rule, head, parents in self.edges:
            tokens.setdefault(_same_step(rule, head, parents), 1 << len(tokens))
        for p in self.given:
            if p not in bg:
                tokens.setdefault(("premise", p), 1 << len(tokens))
        for f in sorted(self.relevant - self.given, key=repr):  # derived facts: landmark lemmas
            tokens.setdefault(("fact", f), 1 << len(tokens))
        top = (1 << len(tokens)) - 1
        incoming = {}
        for rule, head, parents in self.edges:
            incoming.setdefault(head, []).append((tokens[_same_step(rule, head, parents)], parents))
        deps = dict.fromkeys(self.relevant, top)
        order = sorted(self.relevant, key=lambda f: (self.closure.round.get(f, 0), repr(f)))
        changed = True
        while changed:
            changed = False
            for f in order:
                value = tokens.get(("premise", f), 0) if f in self.given else top
                for own, parents in incoming.get(f, ()):
                    for p in parents:
                        own |= deps[p]
                    value &= own
                value |= tokens.get(("fact", f), 0)
                if value != deps[f]:
                    deps[f], changed = value, True
        return tokens, deps

    @property
    def mandatory_steps(self) -> frozenset:
        """Rule applications every proof makes (exact, no enumeration)."""
        if not self.derivable:
            return frozenset()
        if not hasattr(self, "_mandatory"):
            edges, prem = self._witness()  # every mandatory step and premise is in any one proof
            tokens, deps = self._dependencies()
            need = deps[self.goal]
            self._mandatory = frozenset(step_id(*self.edges[k]) for k in edges
                                        if need & tokens[_same_step(*self.edges[k])])
            self._mandatory_premises = frozenset(p for p in prem if need & tokens.get(("premise", p), 0))
        return self._mandatory

    def _landmarks(self):
        """(landmark lemmas, for each lemma the lemmas every derivation of it establishes)."""
        if not hasattr(self, "_landmark_cache"):
            tokens, deps = self._dependencies()
            lemmas = [f for f in sorted(self.relevant - self.given, key=repr)
                      if f != self.goal and deps[self.goal] & tokens[("fact", f)]]
            before = {b: frozenset(a for a in lemmas if a != b and deps[b] & tokens[("fact", a)]) for b in lemmas}
            self._landmark_cache = (frozenset(lemmas), before)
        return self._landmark_cache

    @property
    def landmark_lemmas(self) -> frozenset:
        """Derived facts every proof establishes (fact landmarks; exact, no enumeration): removing the fact
        makes the goal underivable. A superset of the heads of the mandatory steps: a lemma derivable in
        two ways is a landmark although neither step is mandatory. The goal and stated premises are not
        lemmas."""
        return self._landmarks()[0] if self.derivable else frozenset()

    @property
    def lemma_stages(self) -> list:
        """The landmark lemmas in the order every proof respects: stage k holds the lemmas whose longest
        chain of landmark lemmas each needed for the next has length k + 1 (lemma a is needed for lemma b
        when every derivation of b establishes a). A high-level outline every proof follows."""
        if not self.derivable:
            return []
        lemmas, before = self._landmarks()
        level = {}

        def lv(b):
            if b not in level:
                level[b] = 1 + max((lv(a) for a in before[b]), default=-1)
            return level[b]
        stages = [[] for _ in range(1 + max(map(lv, lemmas), default=-1))]
        for b in sorted(lemmas, key=repr):
            stages[level[b]].append(b)
        return stages

    def is_mandatory(self, sid) -> bool:
        """Is this step id (`step_id`) a mandatory step, its parents in any order? A rule matching its
        premises two ways gives the same application with permuted parents."""
        keys = getattr(self, "_mandatory_keys", None)
        if keys is None:
            keys = self._mandatory_keys = frozenset((x[1], x[2], frozenset(x[3])) for x in self.mandatory_steps)
        return (sid[1], sid[2], frozenset(sid[3])) in keys

    @property
    def mandatory_premises(self) -> frozenset:
        if not self.derivable:
            return frozenset()
        self.mandatory_steps  # noqa: B018 -- computes and caches _mandatory_premises with the steps
        return self._mandatory_premises


    @property
    def mandatory_kinds(self) -> Counter:
        """Kinds of the mandatory steps: a lower bound on `required_rules`, usually equal to it."""
        return rule_counts(self.mandatory_steps)

    @property
    def topology(self) -> dict:
        """Proof shape every proof shares, read off the mandatory steps: `spine`, the longest chain of
        mandatory steps each feeding the next (certified sequential depth); `joins`, mandatory steps
        combining two or more mandatory sub-derivations (0 for a chain)."""
        steps = self.mandatory_steps
        made = {x[2]: x for x in steps}  # head -> mandatory step
        memo = {}

        def chain(x):
            if x not in memo:
                memo[x] = 1 + max((chain(made[p]) for p in x[3] if p in made), default=0)
            return memo[x]
        return {"spine": max(map(chain, steps), default=0),
                "joins": sum(sum(p in made for p in x[3]) >= 2 for x in steps)}

    @property
    def composition_steps(self) -> frozenset:
        """Mandatory steps that do more than unpack one fact. A step is unpacking when it uses a single
        fact (stated or derived; theory facts not counted) and concludes a part of it: and-elimination,
        double negation. Everything else composes: modus ponens and disjunctive syllogism (two facts), a
        domain rule applied to a fact (an event's effect, a puzzle constraint, a universal instantiated),
        joins and transitivity. Not part of `profile`: a reading of mandatory steps, not a certificate."""
        return frozenset(x for x in self.mandatory_steps if not self._unpacking(x))

    @property
    def composition_size(self) -> Optional[int]:
        """Fewest composing steps (see composition_steps) in any minimal proof: the size counterpart, which
        also counts a chain that can be regrouped (A<B<C<D through either middle lemma), whose steps are
        not mandatory. Enumerates proofs; None when the enumeration hit its cap (`exact` False), since a
        proof left out could have fewer composing steps (as Provenance.min_size)."""
        if not self.exact or not self.proofs:
            return None
        return min(sum(1 for x in p if rule_of(x) is not None and not self._unpacking(x)) for p in self.proofs)


    def _unpacking(self, step) -> bool:
        bg = self.calculus.background_set

        def part(x, f):
            return isinstance(f, tuple) and any(y == x or part(x, y) for y in f[1:])
        facts = [p for p in set(step[3]) if p not in bg]
        return len(facts) == 1 and part(step[2], facts[0])

    @property
    def shared(self) -> int:
        """Mandatory steps whose conclusion feeds two or more mandatory steps: a lemma reused, which
        the tree-shaped topology cannot tell from the same lemma derived twice."""
        made = {x[2] for x in self.mandatory_steps}
        uses = Counter(p for x in self.mandatory_steps for p in set(x[3]) if p in made)
        return sum(n >= 2 for n in uses.values())


    @property
    def profile(self) -> Optional[dict]:
        """The goal's proof structure as one record (`proofplant.audit.PROFILE` fields), the same for every
        pack and audited source; None when the goal is not derivable.
          min_depth  height of the shallowest derivation
          min_size   fewest rule applications in any proof
          mandatory  rule applications every proof makes; spine and joins: their topology; shared:
                     those whose conclusion two of them use
          lemmas     derived facts every proof establishes (landmark lemmas), exact
          stages     length of the longest chain of landmark lemmas each needed for the next (lemma_stages),
                     exact: the sequential part of the reasoning every proof goes through
          mandatory_premises  stated premises every proof uses, exact
          concepts   distinct sets of derived facts over the minimal proofs
          proofs     minimal proofs (inclusion-minimal sets of steps and premises)
          supports   minimal premise sets among them: one support with several proofs is the same
                     premises combined in different orders (re-routing), several is over-determination
          exact      False when proof enumeration hit its cap: min_size is then an upper bound and
                     proofs a lower bound; min_depth and mandatory are exact either way"""
        if not self.derivable:
            return None
        return {"min_depth": self.depth, "min_size": self.size, "mandatory": len(self.mandatory_steps),
                **self.topology, "shared": self.shared, "lemmas": len(self.landmark_lemmas),
                "stages": len(self.lemma_stages), "mandatory_premises": len(self.mandatory_premises),
                "proofs": self.n_proofs, "concepts": len(self.proof_concepts),
                "supports": len(self.premise_supports), "exact": self.exact}

    def requires(self, want: Counter, enumerate: bool = False) -> Optional[bool]:
        """Are the rule applications in `want` (a multiset of kinds) made by mandatory steps, i.e. the
        same applications in every proof? Exact and cheap. With `enumerate`, a weaker property is
        decided when that fails: every proof makes that many applications of each kind, possibly
        different ones (None if enumeration hit the cap)."""
        if not self.derivable:
            return False
        if not want - self.mandatory_kinds:
            return True
        if not enumerate:
            return False
        if not self.exact:
            return None
        return not want - self.required_rules

    # --- on demand ----------------------------------------------------------------------------------

    def _enumerate(self):
        if self._enum is None:
            by_rule, same = {}, set()
            for rule, head, parents in self.edges:  # one application per step modulo premise order, so a
                key = _same_step(rule, head, parents)  # rule matching its premises two ways is one proof
                if key not in same:
                    same.add(key)
                    by_rule.setdefault(rule.name, []).append((head, parents))
            prov = provenance_chase(sorted(self.given, key=repr), list(self.calculus.rules.values()),
                                    lambda r, have: [(h, ps) for h, ps in by_rule.get(r.name, ())
                                                     if all(x in have for x in ps)],
                                    lambda x: None if isinstance(x, Rule) else x, self.cap, step_id=step_id)
            proofs = prov.minimal_supports(self.goal, allow_incomplete=True) if self.goal in prov.supports else []
            # a derivable goal with no support found is an incomplete enumeration, never an exact zero
            self._enum = (prov.is_exact(self.goal) and bool(proofs), proofs)
        return self._enum

    @property
    def exact(self) -> bool:
        return self._enumerate()[0] if self.derivable else True

    @property
    def proofs(self) -> list:
        """Minimal proofs: frozensets of premises and step ids."""
        return self._enumerate()[1] if self.derivable else []

    @property
    def n_proofs(self) -> int:
        return len(self.proofs)

    @property
    def required_rules(self) -> Counter:
        """Rule applications every proof makes, as a multiset (intersection over proofs)."""
        if not self.proofs:
            return Counter()
        out = rule_counts(self.proofs[0])
        for p in self.proofs[1:]:
            out &= rule_counts(p)
        return out

    @property
    def size(self) -> Optional[int]:
        return min(sum(rule_counts(p).values()) for p in self.proofs) if self.proofs else None

    @property
    def proof_concepts(self) -> list:
        """Distinct sets of derived facts over the minimal proofs, each sorted, the list sorted: proofs that
        establish the same intermediate conclusions by different rule applications or from different
        premises are one concept. Their intersection is `landmark_lemmas` when enumeration is exact."""
        skip = {self.goal, *self.given}  # re-deriving a stated or background fact is not a new conclusion
        concepts = {tuple(sorted({x[2] for x in p if rule_of(x) is not None} - skip, key=repr))
                    for p in self.proofs}
        return sorted(concepts, key=repr)

    @property
    def premise_supports(self) -> list:
        bg = self.calculus.background_set
        prem = {frozenset(x for x in p if rule_of(x) is None and x not in bg) for p in self.proofs}
        return [s for s in prem if not any(t < s for t in prem)]


def analyze(calculus: Calculus, premises: Iterable, goal, universe: Universe, cap: int = 256) -> Analysis:
    premises, goal = [calculus.canonical(p) for p in premises], calculus.canonical(goal)
    return Analysis(calculus, Closure(calculus, premises, universe), premises, goal, cap)


def analyze_many(calculus: Calculus, premises: Iterable, goals: Iterable, universes, cap: int = 256) -> list:
    """`analyze` for many goals over the same premises, with one chase: it runs once over the union of the
    goals' universes and each goal reads the closure restricted to its own (`Closure.restricted`), so every
    result equals `analyze(calculus, premises, goal, universe)`. `universes`: one Universe per goal, or a
    function goal -> Universe (e.g. `lambda g: pack.universe([*premises, g])`)."""
    premises, goals = [calculus.canonical(p) for p in premises], list(goals)
    us = [universes(g) for g in goals] if callable(universes) else list(universes)
    if not goals:
        return []
    union = Universe((), us[0].negate, tuple(us[0].closed), nested=us[0].nested)
    for u in us:
        if (u.closed, u.nested) != (us[0].closed, us[0].nested):
            raise ValueError("analyze_many needs universes of one pack")
        union.literals |= u.literals
    full = Closure(calculus, premises, union)
    return [Analysis(calculus, full.restricted(u), premises, calculus.canonical(g), cap) for g, u in zip(goals, us)]
