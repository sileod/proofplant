"""Backward construction of a derivation that uses a requested multiset of rules.

Start from a conclusion slot (a metavariable, or a given formula), pick a planned rule whose conclusion
unifies with an open slot, open its premises as new slots, and repeat (backtracking on dead ends) until
the plan is used up; open slots left over become the given premises. Remaining metavariables are bound
to fresh atoms, so the derivation shares no vocabulary with anything else unless asked to. The tree is
kept, so later constructions can attach below a chosen node (e.g. an alternative proof of a subgoal,
leaving the steps above it shared). Nothing here is trusted: the synthesizer re-analyses every instance.
"""
from __future__ import annotations

import z3

from collections import Counter
from functools import lru_cache
from itertools import permutations
from dataclasses import dataclass, replace
from typing import Optional

from .calculus import Calculus
from .terms import is_var, rename, size, subst, unifiers, variables
from .generation import GenerationPolicy
from .signature import degenerate


class Fresh:
    """Fresh atoms and rename tags, unique within one instance."""

    def __init__(self, prefix="p", reserved=()):
        self.prefix, self.n = prefix, 0
        self.reserved = set(reserved)  # names supplied by the caller (e.g. a goal pattern's constants)

    def _next(self):
        self.n += 1
        return self.n

    def atom(self):
        while (a := f"{self.prefix}{self._next()}") in self.reserved:
            pass
        return a

    def var(self):
        return f"?v{self._next()}"

    def tag(self):
        return str(self._next())


@dataclass
class Derivation:
    nodes: list           # ground formulas; nodes[0] is the conclusion
    steps: list           # (rule name, conclusion node, premise nodes), in construction order
    leaves: list          # node indices left open: the given premises
    links: tuple = ()     # (slot, node): a premise slot closed by a node derived elsewhere (a shared lemma);
                          # the slot stays in `nodes`, unused, and steps name the shared node instead

    @property
    def conclusion(self):
        return self.nodes[0]

    @property
    def premises(self) -> list:
        return list(dict.fromkeys(self.nodes[i] for i in self.leaves))

    @property
    def rules(self) -> list:
        return [r for r, _, _ in self.steps]

    @property
    def intermediates(self) -> list:
        return list(self.nodes)

    def above(self, node: int) -> Counter:
        """Rule applications on all paths from `node` to the conclusion, counting each application once."""
        return Counter(_ancestors(self.steps, node).values())


def _ancestors(steps, node):
    parents = {}
    for rule, head, premises in steps:
        for premise in premises:
            parents.setdefault(premise, []).append((head, rule))
    ancestors, pending = {}, [node]
    while pending:
        for head, rule in parents.get(pending.pop(), ()):
            if head not in ancestors:
                ancestors[head] = rule
                pending.append(head)
    return ancestors


def ancestors_within(steps, node, max_hops):
    """(node, hops) for `node` and every node above it within `max_hops - 1` rule applications, nearest first;
    a shared lemma (Derivation.links) has several parents and each ancestor is visited once."""
    parents = {}
    for _, head, premises in steps:
        for premise in premises:
            parents.setdefault(premise, []).append(head)
    seen, frontier = {node}, [(node, 0)]
    for cur, d in frontier:  # breadth first: the list grows while it is walked
        yield cur, d
        if d + 1 < max_hops:
            for p in parents.get(cur, ()):
                if p not in seen:
                    seen.add(p)
                    frontier.append((p, d + 1))


def _proof_depth(steps):
    premises = {head: children for _, head, children in steps}

    @lru_cache(maxsize=None)
    def depth(node):
        return 1 + max(map(depth, premises[node]), default=0) if node in premises else 0

    return depth(0)


def derive(calculus: Calculus, plan, rng, fresh: Fresh, root=None, max_depth: int = 6,
           budget: int = 200, admissible=None, deep: bool = False, ordered: bool = False,
           script=None, forbid=None, reuse=None, atlas=None, stats=None, link: float = 0.0,
           share: float = 0.0, gen: Optional[GenerationPolicy] = None) -> Optional[Derivation]:
    """A derivation applying every rule of `plan` once (a multiset), or None if they cannot be placed.
    A `None` entry in the plan is a wildcard (any rule): a plan of n wildcards grows a random n-step
    derivation, whose rules are then a placeable plan by construction.

    Randomized backtracking spends `budget` on unifying rule placements, link candidates and their
    alternative unifiers. A slot is only a leaf once the plan is used up. `admissible` (formula -> bool,
    checked on every partially instantiated node) prunes constructions early, e.g. unreadable nesting.
    `deep` expands the deepest open slots first, giving chains rather than bushy trees. `ordered`
    places the plan's rules in the given order (top-down), branching only over slots, so a replay
    can try the same placement sequence when free placement would miss it.
    `reuse` ({sort: [constants]}, p) grounds each metavariable, with chance p, as an existing constant
    of its sort instead of a fresh one (distractors that share entities with a proof).
    `script` (a derivation's `steps`) fixes placements and links while allowing alternative bindings.
    `max_depth` bounds the number of rule applications on every path during search and linked replay.
    An unlinked script uses its recorded tree depth.
    `forbid(steps, node, nodes, s)` rejects a placement at `node` given the steps and formulas so far (e.g. Atlas.violated:
    fragments the calculus can always bypass). With a
    signature on the calculus, conclusions match modulo unordered arguments, and an unconstrained
    formula slot becomes a leaf symbol over fresh constants (e.g. "c is a P"); without one, a fresh
    propositional atom. Ground nodes are canonical.

    `link` (0..1) offers each statable open slot, once the plan is placed, to be closed by a lemma derived
    elsewhere in the same derivation instead of a premise (see `_shared`): a DAG with fewer premises. `share`
    (0..1) lets such a slot unify with another premise slot instead: one stated premise used twice.
    `stats` (a Counter), if given, tallies what the search ran into, to tell why a draw returned None (DERIVE_EVENTS):
    budget exhaustion, depth cap, pruned or forbidden placements, completed plans with no way to close the
    derived-only slots, and grounding failures by cause.
    `gen`: the generation policy; given explicitly (a pack's), its `term_nesting` also prunes placements."""
    admissible = _term_limited(calculus, gen, admissible)
    gen = resolve_policy(calculus, gen)
    root = fresh.var() if root is None else root
    remaining = budget
    tally = stats if stats is not None else Counter()

    exhausted = False

    def spend():
        nonlocal remaining, exhausted
        if remaining <= 0:
            if not exhausted:  # once per draw, not once per unwinding frame
                tally["budget_exhausted"] += 1
                exhausted = True
            return False
        remaining -= 1
        return True

    def place(open_, plan, s, nodes, steps):
        nonlocal exhausted
        if not plan:
            tally["plan_placed"] += 1
            result, closings = None, 0
            for s2, steps2, leaves, links in _shared(
                calculus, nodes, s, steps, [i for i, _ in open_], rng, spend, script, link, share, gen
            ):
                closings += 1
                if links and _proof_depth(steps2) > max_depth:
                    tally["linked_too_deep"] += 1
                    continue
                result = _finish(calculus, nodes, s2, steps2, leaves, fresh, rng, reuse, atlas, forbid, links, tally,
                                 admissible, guard=bool(link or share), gen=gen)
                if isinstance(result, Derivation):
                    return result
                if result is _GROUNDING_FAILED:
                    result = None  # a dead branch: keep searching other placements (as derive_shape does)
            if not closings:
                tally["no_closing"] += 1  # derived-only slots left open and no lemma to link them to
                if stats is not None and remaining > 0 and script is None:  # an exhaustive failure only
                    for key in _unclosable(calculus, nodes, s, steps, [i for i, _ in open_], gen):
                        tally[key] += 1
            return result
        wild = plan.index(None) if None in plan else None  # wildcards are interchangeable: try one
        if script is not None:
            name, at, _ = script[len(steps)]
            moves = [(i, 0, name) for i, (node, _) in enumerate(open_) if node == at]
        else:
            moves = [(i, k, name) for i, (_, d) in enumerate(open_) if d < max_depth
                     for k in (range(1) if ordered else range(len(plan)))
                     if plan[k] is not None or k == wild
                     for name in ([plan[k]] if plan[k] is not None else calculus.rules)]
            if not moves:
                tally["depth_cap"] += 1
            rng.shuffle(moves)
            if deep:
                moves.sort(key=lambda m: -open_[m[0]][1])
        deferred = []
        for i, k, name in moves:
            if remaining <= 0:
                if not exhausted:
                    tally["budget_exhausted"] += 1
                    exhausted = True
                return None
            rule, tag = calculus.rules[name], fresh.tag()
            node, depth = open_[i]
            for s2 in unifiers(nodes[node], rename(rule.conclusion, tag), s, calculus.unordered):
                if not spend():
                    return None
                new = [rename(p, tag) for p in rule.premises]
                if admissible and not all(admissible(subst(x, s2)) for x in nodes + new):
                    tally["inadmissible"] += 1
                    continue
                ids = list(range(len(nodes), len(nodes) + len(new)))
                placed = steps + [(name, node, tuple(ids))]
                if forbid is not None and forbid(placed, node, nodes + new, s2):
                    tally["forbidden"] += 1
                    continue
                args = (open_[:i] + open_[i + 1:] + [(j, depth + 1) for j in ids],
                        plan[:k] + plan[k + 1:], s2, nodes + new, placed)
                if atlas and atlas.violated(placed, node, nodes + new, s2, provisional=True):
                    deferred.append(args)
                    continue
                if found := place(*args):
                    return found
        for args in deferred:
            if found := place(*args):
                return found
        return None

    if script is not None:
        plan = [name for name, _, _ in script]
    result = place([(0, 0)], list(plan), {}, [root], [])
    return result if isinstance(result, Derivation) else None


# Keep the first completed unlinked placement's grounding failure as the outcome of the draw.
_GROUNDING_FAILED = object()

DERIVE_EVENTS = (  # keys derive(stats=...) counts
    "budget_exhausted",     # the search budget ran out
    "depth_cap",            # open slots all at max_depth while plan rules remain
    "inadmissible",         # a placement pruned by `admissible` (e.g. negation depth)
    "forbidden",            # a placement or derivation rejected by `forbid`
    "plan_placed",          # every plan rule placed (a candidate derivation reached the closing stage)
    "no_closing",           # ... but its derived-only slots could not be linked to any lemma (with stats on,
                            # also "no_closing_slot:<rule>/<head>" per slot nothing unifies with, or
                            # "no_closing_slot:joint")
    "linked_too_deep",      # ... a linking exceeded max_depth
    "ground_background",    # grounding: background nodes match no theory fact
    "ground_unsatisfiable", # grounding: no consistent binding of closed-sort constants (solved_grounding)
    "ground_excluded",      # grounding: an excluded constant appeared
    "ground_not_distinct",  # grounding: two nodes became one formula, or a premise is also derived
    "atlas_rejected",       # the shortcut atlas rejected the grounded derivation
)


def _repeats(f, distinct_args=None) -> bool:
    """`signature.degenerate`, under the calculus' `distinct_args`: what an optional link must not build."""
    return degenerate(f, distinct_args)


def resolve_policy(calculus: Calculus, gen: Optional[GenerationPolicy] = None) -> GenerationPolicy:
    """`gen`, or the generation policy read off the calculus' signature (for callers that pass no pack)."""
    if gen is not None:
        return gen
    p = GenerationPolicy.from_signature(calculus.signature)
    return p if p.distinct_args == calculus.distinct_args else replace(p, distinct_args=calculus.distinct_args)


def _term_limited(calculus: Calculus, gen: Optional[GenerationPolicy], admissible):
    """`admissible` also bounded by an explicit policy's term nesting. Bare-calculus calls (gen None) keep
    their own predicate: they never bounded term nesting."""
    sig = calculus.signature
    if gen is None or sig is None or not sig.has_terms:
        return admissible
    depth = gen.term_nesting
    if admissible is None:
        return lambda f: sig.term_depth(f) <= depth
    return lambda f: admissible(f) and sig.term_depth(f) <= depth


def _distinct(derived, premises):
    formulas = set(derived)
    return len(formulas) == len(derived) and formulas.isdisjoint(premises)


def _unclosable(calculus, nodes, s, steps, open_ids, gen) -> list:
    """Why `_shared` found no closing, per derived-only open slot: "no_closing_slot:<rule>/<head>" for a slot
    that unifies with no derived non-ancestor node on its own (the rule placed the slot), or
    "no_closing_slot:joint" once when every slot closes alone but not all together."""
    gen = resolve_policy(calculus, gen)
    sig = calculus.signature
    if sig is None:
        return []
    derived = list(dict.fromkeys(at for _, at, _ in steps))
    keys = []
    for i in open_ids:
        slot = subst(nodes[i], s)
        if gen.statable(sig, slot):
            continue
        up = _ancestors(steps, i)
        if any(next(unifiers(slot, subst(nodes[j], s), s, calculus.unordered), None) is not None
               for j in derived if j not in up):
            continue
        rule = next((r for r, _, ids in steps if i in ids), "?")
        keys.append(f"no_closing_slot:{rule}/{slot[0] if isinstance(slot, tuple) else slot}")
    return keys or ["no_closing_slot:joint"]


def _shared(calculus, nodes, s, steps, open_ids, rng, spend, script=None, link=0.0, share=0.0, gen=None):
    """Ways to close the open slots once the plan is used up: (substitution, steps, leaves, links). Without a
    derived-only relation (Symbol.stated False) among them and with `link` 0, exactly one: every open slot is a
    premise. Otherwise each such slot may instead be unified with a node derived elsewhere that is not its ancestor
    (a lemma two rule applications share); the parent step then names that node. A derived-only slot must be
    linked. A statable slot is offered for linking with chance `link`, and stays a premise when no lemma unifies:
    the linked closings come first, so a proof reuses lemmas instead of stating new premises (fewer premises and
    symbols at the same number of steps). With `share`, a statable slot may instead be unified with another
    premise slot, so one stated premise serves two rule applications (a universal or a composition premise used
    for two bindings); lemmas are tried before premises. A replayed script dictates the links."""
    gen = resolve_policy(calculus, gen)
    forced = {}
    if script is not None:  # placed and scripted steps allocate the same ids except where a slot was linked
        for (_, _, ids), (_, _, sids) in zip(steps, script):
            forced.update({a: b for a, b in zip(ids, sids) if a != b})
    sig = calculus.signature
    need = [i for i in open_ids if i in forced or (sig is not None and not gen.statable(sig, subst(nodes[i], s)))]
    if script is not None and set(forced) != set(need):
        return
    # each statable slot is offered for linking with chance `link` and for sharing with chance `share`,
    # independently, so the two knobs keep their own rates (one draw against max(link, share) gave sharing the
    # link rate whenever both were set)
    linking, sharing = set(), set()
    if script is None and (link or share):
        for i in open_ids:
            if i not in need:
                if link and rng.random() < link:
                    linking.add(i)
                if share and rng.random() < share:
                    sharing.add(i)
    optional = linking | sharing
    if not need and not optional:
        yield s, steps, open_ids, ()
        return
    derived = dict.fromkeys(at for _, at, _ in steps)
    need = need + [i for i in open_ids if i in optional]
    base = [i for i in open_ids if i not in need]

    def close(k, s, steps, links, kept=()):
        if k == len(need):
            linked = {i for i, _ in links}
            yield s, steps, base + [i for i in need if i in optional and i not in linked], tuple(links)
            return
        i = need[k]
        up = _ancestors(steps, i)
        pool = (forced[i],) if i in forced else derived
        # premise slots i may share: any kept or base slot. Siblings of one rule application may share too: the
        # collapse that once ruled them out (parent(X, Y), parent(Y, Z) into parent(p, p)) is a degenerate
        # formula under the pack's distinct_args, which the unifier check below rejects (docs/distribution.md)
        premises_ = (*base, *kept)
        cands = [j for j in pool if j in derived and j not in up]
        if i in forced:
            cands += [j for j in pool if j in premises_]
        else:
            rng.shuffle(cands)
        slot = subst(nodes[i], s)
        if i in optional:  # a lemma is restated inside its parent's other premises: small lemmas save symbols
            cands.sort(key=lambda j: size(subst(nodes[j], s)))
            if i not in linking:
                cands = []
            if i in sharing:
                cands += rng.sample(premises_, len(premises_))
        for j in cands:
            candidate = subst(nodes[j], s)
            if not _agree(_outer(slot), _outer(candidate)):
                continue
            if not spend():
                return
            for n, s2 in enumerate(unifiers(slot, candidate, s, calculus.unordered)):
                if n and not spend():
                    return
                derived_f = [calculus.canonical(subst(nodes[at], s2)) for at in derived]
                leaf_f = (calculus.canonical(subst(nodes[at], s2)) for at in base)
                if not _distinct(derived_f, leaf_f):
                    continue
                if i in optional and any(_repeats(subst(x, s2), gen.distinct_args) for x in nodes):
                    continue
                if j not in derived:  # a shared premise: the other premises must stay distinct formulas
                    prem = [calculus.canonical(subst(nodes[at], s2)) for at in (*base, *kept)]
                    if len(set(prem)) != len(prem):
                        continue
                steps2 = [(r, at, tuple(j if c == i else c for c in ids)) for r, at, ids in steps]
                yield from close(k + 1, s2, steps2, [*links, (i, j)], kept)
        if i in optional:  # no lemma or premise taken: the slot stays a premise of its own
            yield from close(k + 1, s, steps, links, (*kept, i))
    yield from close(0, s, steps, [])


def _finish(calculus, nodes, s, steps, leaves, fresh, rng, reuse, atlas, forbid, links=(), tally=None,
            admissible=None, guard=False, gen=None):
    gen = resolve_policy(calculus, gen)
    tally = tally if tally is not None else Counter()
    grounded = ground(calculus, nodes, s, fresh, rng, reuse=reuse, stats=tally, gen=gen)
    d = _derivation(calculus, grounded, steps, leaves, links, guard, gen)
    if d is None:
        if grounded is not None:
            # two nodes ground to one formula, a premise is derived, or a leaf is not statable
            tally["ground_not_distinct"] += 1
        return _GROUNDING_FAILED
    if admissible and not all(admissible(x) for x in d.nodes):
        tally["inadmissible"] += 1  # grounding filled a leaf (e.g. a negated one) past the admissibility bound
        return _GROUNDING_FAILED
    if atlas and atlas.rejects(d):
        tally["atlas_rejected"] += 1
        return None
    if forbid and any(forbid(steps, at, grounded, {}) for _, at, _ in steps):
        tally["forbidden"] += 1
        return None
    return d


def ground(calculus: Calculus, nodes, s, fresh: Fresh, rng, leaves: bool = True, reuse=None,
           stats=None, gen: Optional[GenerationPolicy] = None) -> Optional[list]:
    """Schematic nodes under substitution s, made ground: a free formula slot becomes a leaf symbol
    over fresh constants (or, without `leaves` or leaf symbols, a fresh atom), every other metavariable a
    fresh constant; canonical. With background facts, nodes over background predicates are first
    matched to true facts (None if impossible), and metavariables of closed sorts (`Sort.fixed`) are
    bound to their constants, distinct ones where possible. `stats` (a Counter) records why grounding failed."""
    sig, gen = calculus.signature, resolve_policy(calculus, gen)
    stats = stats if stats is not None else Counter()
    if sig is not None and sig.background_heads and not gen.solved_grounding:
        s = _solve_background(calculus, nodes, s, rng)
        if s is None:
            stats["ground_background"] += 1  # background nodes match no true theory fact
            return None
        s = _bind_closed(sig, nodes, s, rng, gen)
    if sig is not None and leaves:
        for v in sorted(set().union(*(sig.formula_vars(subst(x, s)) for x in nodes))):
            leaf = gen.leaf(sig, fresh, rng)
            if leaf is not None:
                s = {**s, v: leaf}
    solved = sig is not None and gen.solved_grounding
    if sig is not None and not solved:
        s = _bind_closed(sig, nodes, s, rng, gen)
    free = sorted(set().union(*(variables(subst(x, s)) for x in nodes)))
    if solved:
        sorts = sig.infer([subst(x, s) for x in nodes])
        free = [v for v in free if not (sorts[v] in sig.sorts and sig.sorts[sorts[v]].fixed)]
    names = {v: fresh.atom() for v in free}
    if reuse is not None and sig is not None:  # some metavariables become existing constants of their sort
        pool, p = reuse
        sorts = sig.infer([subst(x, s) for x in nodes])
        for v in free:
            if pool.get(sorts.get(v)) and rng.random() < p:
                names[v] = rng.choice(pool[sorts[v]])
    s = {**s, **names}
    if solved:
        s = _bind_satisfiable(calculus, nodes, s, rng, gen)
        if s is None:
            stats["ground_unsatisfiable"] += 1  # no binding of closed-sort constants keeps the nodes consistent
            return None
    out = [calculus.canonical(subst(x, s)) for x in nodes]
    if sig is not None and not all(gen.allowed(sig, x) for x in out):  # an excluded constant got in another way
        stats["ground_excluded"] += 1
        return None
    if sig is not None and sig.background_heads and not solved:
        facts, heads = calculus.background_set, sig.background_heads
        if any(isinstance(x, tuple) and x[0] in heads and x not in facts for x in out):
            stats["ground_background"] += 1
            return None
    return out


def _bind_satisfiable(calculus, nodes, s, rng, gen=None):
    """Closed-sort metavariables bound one at a time, in random order, each to a random constant (unused
    ones first) that keeps all nodes jointly satisfiable; background nodes must then be facts. Random
    binding of every value independently makes a proof over functional symbols almost always
    inconsistent. None when some variable has no consistent value."""
    from .oracle import Model, limit
    sig = calculus.signature
    xs = [subst(x, s) for x in nodes]
    sorts = sig.infer(xs)
    free = [v for v in sorted(set().union(*(variables(x) for x in xs)))
            if sig.sorts.get(sorts.get(v)) is not None and sig.sorts[sorts[v]].fixed]
    m, solver = Model(sig, xs), z3.Solver()
    limit(solver, 1000)
    const = lambda srt, c: z3.Const(f"{srt}_{c}", m.sort(srt))
    placeholders = {m.terms[v] for v in free}
    for srt in dict.fromkeys([*m.consts, *(sorts[v] for v in free)]):
        spec = sig.sorts[srt]
        constants = list(dict.fromkeys([*(c for c in m.consts[srt] if c not in placeholders),
                                        *(const(srt, c) for c, _ in spec.fixed)]))
        if spec.distinct and len(constants) > 1:
            solver.add(z3.Distinct(constants))
    solver.add(*(a(m) for a in sig.axioms), *(m.formula(x) for x in xs))
    solver.add(*(z3.Or([const(sorts[v], v) == const(sorts[v], c) for c, _ in sig.sorts[sorts[v]].fixed]) for v in free))
    used ={c for c, srt in sorts.items() if c not in free}
    banned = resolve_policy(calculus, gen).banned(sig, xs)
    rng.shuffle(free)
    for v in free:
        consts = [c for c, _ in sig.sorts[sorts[v]].fixed if c not in banned.get(v, ())]
        rng.shuffle(consts)
        for c in sorted(consts, key=lambda c: c in used):
            solver.push()
            solver.add(const(sorts[v], v) == const(sorts[v], c))
            if solver.check() == z3.sat:
                s, used = {**s, v: c}, used | {c}
                break
            solver.pop()
        else:
            return None
    facts, heads = calculus.background_set, sig.background_heads
    bound = [calculus.canonical(subst(x, s)) for x in nodes]
    if any(x[0] in heads and x not in facts for x in bound if isinstance(x, tuple)):
        return None
    if not free and solver.check() != z3.sat:
        return None
    return s


def _solve_background(calculus, nodes, s, rng):
    heads, facts = calculus.signature.background_heads, calculus.background_set
    todo = list(dict.fromkeys(x for x in nodes if isinstance(x, tuple) and x[0] in heads))
    tries = [2000]

    def go(i, s):
        if i == len(todo):
            return s
        x = subst(todo[i], s)
        if facts.interprets(x) and facts.deferred(x, s):
            return go(i + 1, s)  # open sort: checked once the constants are bound
        if facts.interprets(x):
            options = [f for f, _ in facts.solutions(x, s)]
        else:
            options = [f for f in facts.listed if f[0] == x[0]]
        rng.shuffle(options)
        for f in options:
            for s2 in unifiers(x, f, s, calculus.unordered):
                tries[0] -= 1
                if tries[0] < 0:
                    return None
                found = go(i + 1, s2)
                if found is not None:
                    return found
        return None
    return go(0, s)


def _bind_closed(sig, nodes, s, rng, gen=None):
    free = set().union(*(variables(subst(x, s)) for x in nodes))
    sorts = sig.infer([subst(x, s) for x in nodes])  # metavariables are strings, so they get sorts too
    used = {c for c, srt in sorts.items() if c not in free and sig.sorts.get(srt, None) is not None}
    gen = gen if gen is not None else GenerationPolicy.from_signature(sig)
    banned = gen.banned(sig, [subst(x, s) for x in nodes])
    for v in sorted(free):
        spec = sig.sorts.get(sorts.get(v))
        if spec is None or not spec.fixed:
            continue
        consts = [c for c, _ in spec.fixed if c not in banned.get(v, ())] or [c for c, _ in spec.fixed]
        unused = [c for c in consts if c not in used]
        c = rng.choice(unused or consts)
        used.add(c)
        s = {**s, v: c}
    return s


# --- shapes ------------------------------------------------------------------------------------------
# A skeleton is an unlabeled proof tree: a tuple of child skeletons, one per *derived* premise of a step
# (other premises are given). () is a step with only given premises; ((), ()) one joining two
# sub-derivations; (((),),) a chain of three.

def skeleton_size(sk) -> int:
    return 1 + sum(map(skeleton_size, sk))


def shape_topology(sk) -> dict:
    """The certified topology (Analysis.topology) a skeleton should have if all its steps are mandatory."""
    def height(k):
        return 1 + max(map(height, k), default=0)

    def joins(k):
        return (len(k) >= 2) + sum(map(joins, k))
    return {"spine": height(sk), "joins": joins(sk)}


def random_skeleton(rng, n: int, max_children: int = 2, branch: float = 0.3):
    """A random skeleton with n steps; `branch` is the chance that a new step opens a sibling branch
    rather than extending the current chain (0 gives a chain, 1 a bushy tree)."""
    kids = {0: []}
    tips = [0]
    for i in range(1, n):
        open_ = [j for j in kids if len(kids[j]) < max_children]
        parent = rng.choice([j for j in open_ if kids[j]] or open_) if rng.random() < branch else \
            next((t for t in reversed(tips) if len(kids[t]) < max_children), open_[0])
        kids[parent].append(i)
        kids[i] = []
        tips.append(i)

    def build(j):
        return tuple(build(c) for c in kids[j])
    return build(0)


def _outer(f) -> tuple:
    """A formula pattern's outer symbols, through negations, down to a symbol or "?" for a variable:
    `not (at A H)` -> ("not", "at"), `?P` -> ("?",). Two patterns can unify only if these agree up to
    the first "?"."""
    if is_var(f):
        return ("?",)
    if isinstance(f, str):
        return (f,)
    return (f[0],) + (_outer(f[1]) if f[0] == "not" else ())


def _agree(a: tuple, b: tuple) -> bool:
    for x, y in zip(a, b):
        if "?" in (x, y):
            return True
        if x != y:
            return False
    return len(a) == len(b)


@lru_cache(maxsize=None)
def _fillers(calculus: Calculus) -> tuple:
    """Per rule: the outer symbols of its conclusion and of the premises a sub-derivation may fill."""
    bg = calculus.signature.background_heads if calculus.signature is not None else frozenset()
    return tuple((_outer(r.conclusion), tuple(_outer(p) for p in r.premises if not (isinstance(p, tuple) and p[0] in bg)))
                 for r in calculus.rules.values())


def shape_feasible(calculus: Calculus, skeleton) -> bool:
    """False when no assignment of rules can fill the skeleton even on outer symbols: some step needs a
    rule whose derivable premises take its sub-derivations, and none concludes what they would have to.
    Conservative (variables match anything, sorts are ignored), so True does not promise a derivation;
    False is certain, and construction can skip the search (e.g. nested joins in the grid pack)."""
    fillers = _fillers(calculus)

    @lru_cache(maxsize=None)
    def fits(want, sk):
        return any(_agree(head, want) and any(all(fits(slot, child) for slot, child in zip(chosen, sk))
                                              for chosen in permutations(slots, len(sk)))
                   for head, slots in fillers if len(slots) >= len(sk))
    return fits(("?",), skeleton)


def derive_shape(calculus: Calculus, skeleton, rng, fresh: Fresh, plan=None, root=None, budget: int = 400,
                 admissible=None, forbid=None, prefer=None, policy=None, atlas=None,
                 gen: Optional[GenerationPolicy] = None) -> Optional[Derivation]:
    """A derivation with exactly the skeleton's shape: every step has as many derived premises as its
    skeleton node has children (the remaining premises are given). Rules are free, or drawn from
    `plan` (a multiset whose size equals the skeleton's), or free but trying rules of the kinds in
    `prefer` first (a soft steer: the realized mix is whatever fits). Randomized backtracking over rule
    choices and over which premise slots carry the sub-derivations; same pruning hooks as `derive`.
    `policy` (construct.policy) orders the candidate rules instead (it is told `prefer` by the caller).
    `gen`: as in `derive`."""
    admissible = _term_limited(calculus, gen, admissible)
    gen = resolve_policy(calculus, gen)
    if not shape_feasible(calculus, skeleton):
        return None
    root = fresh.var() if root is None else root
    tries = [budget]
    names = sorted(calculus.rules)
    bg = calculus.signature.background_heads if calculus.signature is not None else frozenset()

    def derivable(rule):  # premise positions a sub-derivation may fill (not background facts)
        return [i for i, p in enumerate(rule.premises) if not (isinstance(p, tuple) and p[0] in bg)]

    # Try promising placements first. If all fail, revisit schematic Atlas matches
    # with their names grounded; the preliminary ordering alone cannot reject a tree.
    prefer_unmatched = True
    deferred_match = False
    def place(todo, plan, s, nodes, steps):
        nonlocal deferred_match
        if not todo:
            derived = {at for _, at, _ in steps}
            done = _finish(calculus, nodes, s, steps, [i for i in range(len(nodes)) if i not in derived],
                           fresh, rng, None, atlas, forbid, admissible=admissible, gen=gen)
            return None if done is _GROUNDING_FAILED else done  # a dead branch: keep searching
        (node, sk), rest = todo[0], todo[1:]
        pool = sorted(set(plan)) if plan is not None else names
        pool = [n for n in pool if len(derivable(calculus.rules[n])) >= len(sk)]
        if policy is not None:
            pool = policy.order(calculus, pool, steps, node, sk, rng)
        else:
            rng.shuffle(pool)
            if prefer:
                pool.sort(key=lambda n: calculus.rules[n].family not in prefer)
        def expand(rule, name, ids, bindings, child_nodes, placed):
            slots = list(permutations(derivable(rule), len(sk)))
            rng.shuffle(slots)
            rest_plan = None if plan is None else _minus(plan, name)
            for chosen in slots[:6]:
                if found := place(rest + [(ids[i], c) for i, c in zip(chosen, sk)],
                                  rest_plan, bindings, child_nodes, placed):
                    return found
            return None

        for name in pool:
            rule, tag = calculus.rules[name], fresh.tag()
            for s2 in unifiers(nodes[node], rename(rule.conclusion, tag), s, calculus.unordered):
                if tries[0] <= 0:
                    return None
                tries[0] -= 1
                new = [rename(p, tag) for p in rule.premises]
                if admissible and not all(admissible(subst(x, s2)) for x in nodes + new):
                    continue
                ids = tuple(range(len(nodes), len(nodes) + len(new)))
                placed = steps + [(name, node, ids)]
                if forbid is not None and forbid(placed, node, nodes + new, s2):
                    continue
                branch = (rule, name, ids, s2, nodes + new, placed)
                if prefer_unmatched and atlas and atlas.violated(placed, node, nodes + new, s2, provisional=True):
                    deferred_match = True
                    continue
                if found := expand(*branch):
                    return found
        return None

    result = place([(0, skeleton)], None if plan is None else list(plan), {}, [root], [])
    if result is None and deferred_match and tries[0] > 0:  # the retry shares the placement budget
        prefer_unmatched = False
        result = place([(0, skeleton)], None if plan is None else list(plan), {}, [root], [])
    return result if isinstance(result, Derivation) else None


def _derivation(calculus, nodes, steps, leaves, links=(), guard=False, gen=None) -> Optional[Derivation]:
    """Background facts among the leaves are theory, not given premises."""
    gen = resolve_policy(calculus, gen)
    if nodes is None:
        return None
    bg = calculus.background_set
    premises = [i for i in leaves if nodes[i] not in bg]
    sig = calculus.signature
    if sig is not None and not all(gen.statable(sig, nodes[i]) for i in premises):
        return None  # a derived-only relation (Symbol.stated False) left as a premise: expand it or fail
    if links and not _distinct([nodes[at] for _, at, _ in steps], (nodes[i] for i in premises)):
        return None  # closed domains and entity reuse may identify terms during grounding
    if guard and any(_repeats(x, gen.distinct_args) for x in nodes):
        return None  # grounding identified two operands in a derivation with optional links
    return Derivation(nodes, steps, premises, tuple(links))


def _minus(plan, name):
    out = list(plan)
    out.remove(name)
    return out
