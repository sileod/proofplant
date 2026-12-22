"""Distractors placed around a planted proof: the shared-constant reuse pool, unrelated derivations,
and near misses (a derivation of the hypothesis or of its negation with exactly one premise
withheld, so the instance is one premise away from another label)."""
from collections import Counter

from .build import Derivation
from .calculus import analyze


# Why a requested near miss is missing, by the furthest stage its attempts reached:
NEAR_MISS_REASONS = (
    "no_derivation",           # no derivation of the hypothesis or its negation could be grounded
    "no_unstated_premise",     # every derivation found uses at most one premise the passage does not state yet
    "no_premise_to_withhold",  # the candidates to omit are withheld or protected by an earlier near miss
    "inconsistent",            # every attempt tried (one sampled omission each, anchored variants included)
                               # contradicted the planted proof
)


class DistractorPlacer:
    """A synthesizer's distractor placement: what surrounds the intended proof so the instance has
    content the proofs never use, and claims one premise away from another label."""

    def __init__(self, pack, derive, random_plan, attempts, derived_only):
        self.pack, self.derive, self.random_plan = pack, derive, random_plan
        self.attempts, self.derived_only = attempts, derived_only

    def place(self, target, main, rng, fresh, roles, withheld, hypothesis, goal):
        """Place `target.distractors` (shared constants, irrelevant derivations, near misses) around the
        main derivation. `roles` gains the premises of what is placed; `withheld` is respected. Returns
        the derivations added, the near misses as (missing premise, aim, support), and for the requests
        that could not be placed the failure counts by reason and one example per reason."""
        pack = self.pack
        derivations, near = [], []
        reuse = None
        sig = pack.calculus.signature
        if target.distractors.shared and sig is not None:  # distractors over the proof's own entities
            pool = {}
            for c, srt in sig.infer(main.premises).items():
                pool.setdefault(srt, []).append(c)
            reuse = (pool, target.distractors.shared)
        for _ in range(target.distractors.irrelevant):
            d = self.derive(self.random_plan(rng, rng.randint(1, 2)), rng, fresh, reuse=reuse)
            if d is not None:
                roles.update({p: "irrelevant" for p in d.premises if p not in roles and p not in withheld})
                derivations.append(d)
        near_limit = max(2, len(main.steps)) if self.derived_only else 2
        failed, examples = Counter(), {}  # per unplaced request, the furthest stage any attempt reached
        for _ in range(target.distractors.near_miss):
            stage, example = 0, None
            # any rule concluding the aim (wildcard plans: a random plan rarely has one); the derivation must
            # bring a premise the passage does not state yet, and the withheld one must not be stated either
            protected = {missing for missing, _, _ in near}
            for attempt in range(4 * self.attempts):
                aim = rng.choice([hypothesis, pack.negate(hypothesis)])
                d = None
                if self.derived_only and attempt % 2 == 0:
                    # Longer derivations may be needed to close every derived-only slot.
                    d = self.derive(main.rules, rng, fresh, root=aim, reuse=reuse, script=main.steps,
                                    max_depth=len(main.steps))
                if d is None:
                    d = self.derive([None] * rng.randint(1, near_limit), rng, fresh, root=aim, reuse=reuse)
                if d is None:
                    continue
                placed = False
                # a fresh near miss may give an aim-keyed fact a second value (two writers next to the stated
                # two): retry it anchored to the stated arguments before calling it inconsistent
                for cand in self._with_anchored(d, roles, aim, pack, withheld, goal):
                    unseen = [p for p in cand.premises if p not in roles]
                    at = 1 if len(cand.premises) < 2 or len(unseen) < 2 else 2
                    info = {"aim": aim, "premises": list(cand.premises), "unstated": unseen}
                    if at >= stage:
                        stage, example = at, info
                    if at == 1:  # a near miss must add at least one new premise as well as omit one
                        if cand is d:
                            break  # anchoring only states more of d's premises: it cannot help
                        continue  # variants are independent substitutions: try the next one
                    protected_here = protected.intersection(unseen)
                    options = [m for m in unseen if m not in withheld and protected_here <= {m}]
                    if not options:
                        if cand is d:
                            break
                        continue
                    missing = rng.choice(options)
                    added = [p for p in unseen if p != missing and p not in withheld]
                    if not added:  # stating only withheld premises would undo the label
                        continue
                    # a near miss shares the hypothesis's entities: it must not contradict the planted proof
                    if pack.entails([*roles, *withheld, *added], pack.negate(goal)):
                        stage, example = 3, {**info, "omitted": missing, "added": added,
                                             "contradicts": pack.negate(goal)}
                        continue
                    if cand is not d and not self._anchored_derives(cand, aim):
                        continue  # the renamed tree must still derive the aim in the calculus
                    roles.update({p: "near_miss" for p in added})
                    derivations.append(cand)
                    near.append((missing, aim, frozenset(cand.premises) - {missing}))
                    placed = True
                    break
                if placed:
                    break
            else:
                failed[NEAR_MISS_REASONS[stage]] += 1
                if example is not None:
                    examples.setdefault(NEAR_MISS_REASONS[stage], example)
        return derivations, near, failed, examples

    def _anchored_derives(self, cand, aim) -> bool:
        """The calculus (not only the semantics) derives the aim from the anchored tree's own premises, in
        their own universe: renaming can break an interpreted side condition (less(4, 4)) that `entails`
        would paper over with another semantic route."""
        pack = self.pack
        return analyze(pack.calculus, cand.premises, aim, pack.universe([*cand.premises, aim])).derivable

    @staticmethod
    def _with_anchored(d, stated, aim, pack, withheld, goal, limit: int = 8):
        """d, then (if its added premises contradict the planted proof) up to `limit` variants in which the
        fresh constants of one unstated premise are identified with the arguments of a stated premise of
        the same head that shares a constant with the aim or the stated premises at the same position:
        a fact keyed by an existing entity reuses its stated values instead of adding a second one.
        Closed-sort constants (numbers, houses) are never renamed, and a variant with an excluded argument
        is skipped; the caller still checks that the calculus derives the aim (`_anchored_derives`)."""
        yield d
        unseen = [p for p in d.premises if p not in stated]
        if not pack.entails([*stated, *withheld, *unseen], pack.negate(goal)):
            return
        def consts(x):
            return {x} if isinstance(x, str) else set().union(*map(consts, x[1:])) if isinstance(x, tuple) else set()
        fixed = set().union(consts(aim), *map(consts, stated))
        sig = pack.calculus.signature
        gen = getattr(pack, "generation", None)  # a duck-typed pack without one: the logic's exclusions only
        allowed = (lambda x: gen.allowed(sig, x)) if gen is not None else (lambda x: sig.allowed(x))
        closed = {c for sort in (sig.sorts.values() if sig else ()) for c, _ in sort.fixed}  # never renamed
        def ren(x, m):
            return m.get(x, x) if isinstance(x, str) else (x[0], *(ren(y, m) for y in x[1:])) if isinstance(x, tuple) else x
        seen, n = set(), 0
        for a in unseen:
            for r in stated:
                if not (isinstance(a, tuple) and isinstance(r, tuple) and a[0] == r[0] and len(a) == len(r)):
                    continue
                if not any(x == y and x in fixed for x, y in zip(a[1:], r[1:])):
                    continue  # not keyed by an existing entity
                m = {}
                for x, y in zip(a[1:], r[1:]):
                    if x == y:
                        continue
                    if (not isinstance(x, str) or not isinstance(y, str) or x in fixed or x in closed
                            or m.get(x, y) != y):
                        m = None
                        break
                    m[x] = y
                key = frozenset(m.items()) if m else None
                if not m or key in seen:
                    continue
                seen.add(key)
                canon = pack.calculus.canonical
                nodes = [canon(ren(x, m)) for x in d.nodes]
                if sig is not None and not all(map(allowed, nodes)):
                    continue  # renaming put an excluded constant at an excluded position
                yield Derivation(nodes, d.steps, d.leaves, d.links)
                n += 1
                if n >= limit:
                    return
