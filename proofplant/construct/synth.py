"""Target-conditioned synthesis: construct toward a target, then certify what was realized.

  1. build the intended proof backwards from the target's rules; for several proofs, build alternatives
     of one node of it whose path to the conclusion already makes the shared rule applications, so
     those stay in every proof (a bottleneck) while the part below the node is duplicated
  2. pose the question: entailment (and a label-free world) asks the conclusion; contradiction asks its negation; neutral removes
     one premise of every proof
  3. add distractors: unrelated derivations, and near misses (a derivation of the hypothesis or of its
     negation with exactly one premise withheld, so the instance is one premise away from another label)
  4. certify: the label by semantics (complete), the structure by the calculus (exact relative to it).
     Entailment and contradiction get a *realized* certificate of the instance itself. Neutral has no
     proof to certify; it gets a *counterfactual* certificate of the instance with its withheld premises
     restored (the proof it is one fact away from), kept apart so the two are never pooled
  5. repair shortcuts: proofs that avoid a required rule application are cut by deleting a minimum
     hitting set of their premises outside the intended proof, then everything is certified again

Failure reasons are counted, so cost per realized target is measurable.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from ..core.patterns import Pattern, enforce, kinds_of
from .atlas import atlas_for
from .certificate import certificate_fields, proof_json, to_json
from .build import Fresh, derive, derive_shape, shape_topology
from .calculus import Analysis, StepId, Universe, analyze, rule_of
from .distractors import NEAR_MISS_REASONS, DistractorPlacer  # noqa: F401 -- NEAR_MISS_REASONS: synth was its home
from .oracle import Undecided, countermodel, query
from .pack import Pack
from .target import Target
from .world import World


def _order(steps, known) -> list:
    """A premise-first order for a derivation's steps (parents known before the step that uses them);
    the construction order is conclusion-first. Falls back to the given order if a parent is neither
    given nor derived by another step (a well-formed witness never needs it)."""
    out, todo = [], list(steps)
    while todo:
        e = next((s for s in todo if set(s[2]) <= known), None)
        if e is None:
            return steps
        out.append(e)
        known = known | {e[1]}
        todo.remove(e)
    return out


def _visible_plan(calc, main, universe, premises) -> list:
    """The part of the intended derivation the certificate can speak of: steps whose conclusion is
    inside the analysis universe and whose parents are premises or conclusions of other visible
    steps, in a premises-first valid order. A construction may build scaffolding the universe cannot
    see (e.g. an introduced conjunction used then immediately eliminated): structural claims are
    relative to the universe, so those steps are neither mandatory nor bypassable in the eyes of the
    certificate and are excluded, no differently from how the closure never sees them."""
    c = calc.canonical  # the universe, premises and analysis steps are canonical (unordered groups sorted)
    steps = [(calc.rules[n].family, c(main.nodes[at]), tuple(c(main.nodes[i]) for i in ids))
             for n, at, ids in reversed(main.steps)]
    bg = calc.background_set
    known, out, seen = set(premises), [], set()
    while True:
        add = []
        for e in steps:
            key = (e[0], e[1], frozenset(e[2]))
            if key not in seen and e[1] in universe and all(p in known or p in bg for p in e[2]):
                seen.add(key)
                add.append(e)
        if not add:
            return out
        out.extend(add)
        known = known | {e[1] for e in add}


def negation_depth(f, neg="not") -> int:
    """Longest chain of directly nested negations (readability, not logic)."""
    if not isinstance(f, tuple):
        return 0
    inner = max(negation_depth(a, neg) for a in f[1:])
    return 1 + negation_depth(f[1], neg) if f[0] == neg else inner


def certificate(a: Optional[Analysis]) -> Optional[dict]:
    if a is None:
        return None
    # exact: the proof enumeration finished under Analysis.cap. When False, proofs counts the retained proofs
    # (a lower bound) and size is an upper bound; premise_supports is None, since a retained premise set may
    # contain an unretained minimal one and a capped count can then exceed the exact count
    return {"required_rules": dict(sorted(a.required_rules.items())), "proofs": a.n_proofs,
            "premise_supports": len(a.premise_supports) if a.exact else None, "depth": a.depth, "size": a.size,
            "exact": a.exact}


def export_certificate(pack: Pack, inst: "Instance") -> Optional[dict]:
    """A self-contained certificate for `proofplant.certcheck`: rules, premises, goal, universe, one proof
    and the mandatory steps and premises, plus the label queries as SMT-LIB. For a neutral instance the
    structural claims are counterfactual: they hold once the withheld premises are restored, and two
    finite countermodels certify the label itself; an entailment or contradiction carries the one
    countermodel that shows its premises consistent."""
    a = inst.analysis
    if a is None and inst.label != "neutral":  # e.g. forward instances, certified on demand
        a = analyze(pack.calculus, inst.premises, inst.conclusion, inst.universe)
    if a is None or not a.derivable:
        return None
    w = a.witness()
    proof = proof_json(w)
    ids = w.step_ids()
    sig = pack.signature
    cert = {
        **certificate_fields(pack, a.premises, a.goal, a.closure.universe), "label": inst.label,
        "hypothesis": to_json(inst.hypothesis),
        "proof": proof,
        "mandatory_steps": [n for n, x in enumerate(ids) if a.is_mandatory(x)],
        "mandatory_premises": to_json(tuple(sorted(a.mandatory_premises, key=repr))),
    }
    if inst.label == "neutral":
        cert["withheld"] = to_json(tuple(inst.withheld))
        visible = certificate_fields(pack, inst.premises, inst.hypothesis, inst.universe)
        cert["visible"] = {field: visible[field] for field in ("universe", "background")}
    if inst.bypassed:
        # requested exposure: the intended derivation, and for each planned application certified
        # bypassable a witness proof of the same conclusion that never makes it. certcheck verifies the
        # witnesses, and that the planned steps split exactly into mandatory and bypassed.
        cert["planned"] = [{"kind": k, "head": to_json(h), "parents": to_json(ps)} for k, h, ps in inst.planned]
        cert["bypassed"] = [{"step": i, "proof": [{"kind": k, "head": to_json(h), "parents": to_json(ps)}
                                               for k, h, ps in steps]} for i, steps in inst.bypassed]
    if sig is not None:
        evidence = label_evidence(pack, inst.premises, inst.hypothesis, inst.label)
        if evidence is None:
            return None
        cert.update(evidence)
    return cert


def label_evidence(pack, premises, hypothesis, label):
    """SMT queries and finite models for the sides of the label that must be satisfiable."""
    sig = pack.signature
    if sig is None:
        raise ValueError(f"pack {pack.name!r} has no signature: label evidence needs its z3 semantics and countermodels")
    negated = pack.negate(hypothesis)
    goals = {"entailment": hypothesis, "contradiction": negated}
    need = {"neutral": ("entailment", "contradiction"), "entailment": ("contradiction",),
            "contradiction": ("entailment",)}[label]
    models = []
    for side in need:
        cm = countermodel(sig, premises, goals[side])
        if cm is None:
            return None
        models.append({"refutes": side, "model": cm["model"]})
    return {"smt2": query(sig, premises, hypothesis).to_smt2(),
            "smt2_contradiction": query(sig, premises, negated).to_smt2(), "countermodels": models}


@dataclass
class Instance:
    premises: list          # formulas, in presentation order
    hypothesis: object
    label: str
    conclusion: object      # what the certified proofs derive: H (E), ¬H (C), H once `withheld` is restored (N)
    universe: Universe
    target: Optional[Target] = None
    analysis: Optional[Analysis] = None        # E/C: of this instance; N: counterfactual (with `withheld`)
    roles: dict = field(default_factory=dict)  # premise -> "proof" | "alternative" | "irrelevant" | "near_miss"
    withheld: list = field(default_factory=list)
    near_misses: list = field(default_factory=list)  # (missing premise, formula it would complete)
    near_miss_shortfall: int = 0  # requested near misses that could not be placed
    near_miss_reasons: dict = field(default_factory=dict)  # why each shortfall happened (NEAR_MISS_REASONS -> count)
    near_miss_examples: dict = field(default_factory=dict)  # reason -> one attempt that stopped there (aim,
                                                            # derivation premises, omitted and added premises)
    planned: list = field(default_factory=list)      # the intended derivation as (kind, head, parents), premises
                                                     # first, when exposure was requested; the derivation a
                                                     # target's claims are phrased over
    bypassed: list = field(default_factory=list)     # [(index into planned, witness steps of a proof that never
                                                     # makes that application)] — set when it certifies

    @property
    def counterfactual(self) -> bool:
        return self.label == "neutral"

    @property
    def exposed(self) -> int:
        """Planned applications certified bypassable (some proof of the conclusion avoids them)."""
        return len(self.bypassed)

    def realized(self) -> dict:
        roles = Counter(self.roles.values())
        cert = certificate(self.analysis)
        return {"label": self.label, "realized": None if self.counterfactual else cert,
                "counterfactual": cert if self.counterfactual else None, "withheld": len(self.withheld),
                "n_premises": len(self.premises), "near_miss": roles["near_miss"] > 0,
                "irrelevant": roles["irrelevant"] > 0, "exposed": self.exposed}


class Synthesizer:
    def __init__(self, pack: Pack, attempts: int = 8, repairs: int = 3, max_negations: int = 2, strict: bool = True,
                 atlas: bool = True, atlas_size: Optional[int] = None, learn: bool = True, policy=None, reward=None,
                 repeat_rules: bool = False, replay: float = 0.5, link: float = 0.0,
                 share: float = 0.0):
        """strict: reject instances whose certified structure misses the target; otherwise keep them
        (counted as "drift"), so the intended-vs-realized gap is measured rather than hidden.
        atlas: never build fragments the calculus can always bypass (construct.atlas), so planned
        steps are not lost to those shortcuts; the intended proof and sampled plans obey it.
        learn: when a planned step is still lost to a shortcut, lift the failure into a verified
        nogood (Atlas.lift), so no later construction repeats it.
        policy: orders rule choices in shape construction (construct.policy); a learning policy is
        updated after every attempt that built a derivation, with reward(instance or None), default 1
        if certified else 0. An attempt whose shape search fails builds nothing and updates nothing.
        repeat_rules: random plans (fallback plans, distractors) may use a rule more than once; by default
        they draw distinct rules, except that a plan longer than the rule set repeats rules rather than
        coming out shorter than asked.
        replay: chance that realizing a sampled plan replays the one derivation tree cached for it
        (always when some relation is derived only); lower it for more shape variety per plan.
        link: chance that an open premise slot of a derivation is closed by a lemma derived elsewhere in it
        (build.derive): shared lemmas, fewer premises and symbols per step. 0 keeps tree derivations.
        share: chance that such a slot is closed by another premise slot instead (one premise used twice)."""
        self.pack, self.attempts, self.repairs, self.max_negations = pack, attempts, repairs, max_negations
        self.repeat_rules, self.replay, self.link, self.share = repeat_rules, replay, link, share
        sig = pack.calculus.signature
        # generation policy, resolved once: a snapshot for the synthesizer's lifetime; later edits
        # to the pack's legacy fields reach a new Synthesizer, not this one
        self.gen = pack.generation
        self._derived_only = sig is not None and any(n not in self.gen.stated for n in sig.symbols)
        self._distractors = DistractorPlacer(pack, self._derive, self._random_plan, attempts,
                                             self._derived_only)
        self.strict = strict
        self.stats = Counter()
        self._scripts = {}  # plan -> construction script of a derivation that certifies it
        self.atlas = atlas_for(pack, atlas_size or self.gen.atlas_size) if atlas else None
        self.learn = learn and atlas
        self.policy, self.reward = policy, reward or (lambda inst: float(inst is not None))

    def world(self, rng, steps=2, target: Optional[Target] = None):
        """Backward world source: a label-free target (`label=None`) realized with every structural control
        (shape, alternative proofs, distractors, near misses, exposure, shortcut repair) and certified as a
        consistent entailment of its goal. Default target: a sampled plan of `steps` mandatory rule
        applications. None when the target cannot be realized."""
        if target is None:
            plan, bound = self.sample_plan_bounded(rng, steps)
            if len(plan) != steps:  # sample_plan may fall back to a shorter plan
                return None
            # Pass the bound only when it was raised to the plan length, so default worlds match the default depth bound.
            target = Target(None, plan, max_depth=bound if bound == steps else None)
        elif target.label is not None:
            raise ValueError("a world target has label=None; NLI labels come from heads.goal_variant")
        inst = self.realize(target, rng)
        # Ordinary step targets match the realized mandatory count to the plan length.
        # Size and exposure targets have their own checks in realize().
        if inst is None or (target.necessity == "steps" and target.shape is None and target.proofs == 1
                            and not target.exposed and len(inst.analysis.mandatory_steps) != len(target.rules)):
            return None
        return World(inst.premises, inst.conclusion, source="synthesizer")

    def realize(self, target: Target, rng) -> Optional[Instance]:
        if self.policy is not None:
            self.policy.begin(target)
        for _ in range(self.attempts):
            self.stats["attempts"] += 1
            self._main = None
            try:
                inst, why = self._attempt(target, rng)
            except Undecided:  # the label cannot be certified: a failed attempt
                inst, why = None, "undecided"
            self.stats[why] += 1
            if self.policy is not None and self._main is not None:
                self.policy.update(self.pack.calculus, self._main.steps, self.reward(inst))
            if inst is not None:
                return inst
        return None

    def _admissible(self, f) -> bool:
        sig = self.pack.calculus.signature
        return negation_depth(f) <= self.max_negations and (
            sig is None or not sig.has_terms or sig.term_depth(f) <= self.gen.term_nesting)

    def _derive(self, plan, rng, fresh, **kw):
        return derive(self.pack.calculus, plan, rng, fresh, admissible=self._admissible, link=self.link, share=self.share,
                      gen=self.gen, **kw)

    def sample_plan(self, rng, n, tries: int = 8, max_depth: Optional[int] = None) -> tuple:
        """Rules of a random n-step derivation in this pack that, on its own, certifies all of them as
        required: a plan that is placeable and realizable by construction. (Plans the calculus can
        shortcut, e.g. two instantiations next to Barbara, are skipped.) Its construction script is
        kept, so realizing the plan can replay that tree instead of searching for one. `max_depth`
        overrides the default plan-sampling bound max(6, n // 3 + 4); when `max_depth` is None and no
        certified plan fits under the default bound, retries with `max_depth=n` so chain-shaped calculi
        (one premise slot per rule) still certify."""
        plan, fallback = self.certified_plan(rng, n, tries, max_depth)
        return plan or fallback or tuple(self._random_plan(rng, n))

    def sample_plan_bounded(self, rng, n, tries: int = 8, max_depth: Optional[int] = None) -> tuple[tuple, int]:
        """(plan, depth_bound): like `sample_plan`, also returning the effective depth bound used so callers
        can propagate an escalated bound to subsequent draws and to `Target.max_depth`."""
        plan, fallback, bound = self._certified_plan_with_bound(rng, n, tries, max_depth)
        return plan or fallback or tuple(self._random_plan(rng, n)), bound

    def _certified_plan_bounded(self, rng, n, tries: int, bound: int) -> tuple:
        pack, fallback = self.pack, None
        for _ in range(tries):
            d = self._derive([None] * n, rng, Fresh(), deep=rng.random() < 0.5, atlas=self.atlas,
                             max_depth=bound)
            if d is None:
                continue
            plan, fallback = tuple(d.rules), fallback or tuple(d.rules)
            universe = pack.universe([*d.premises, *d.intermediates])
            a = analyze(pack.calculus, d.premises, d.conclusion, universe)
            if a.requires(pack.calculus.kinds(plan)):
                if len(self._scripts) > 10000:
                    self._scripts.clear()
                self._scripts[plan] = d.steps
                return plan, fallback
        return None, fallback

    def _certified_plan_with_bound(self, rng, n, tries: int = 8, max_depth: Optional[int] = None) -> tuple:
        default = max(6, n // 3 + 4)
        bound = default if max_depth is None else max_depth
        plan, fallback = self._certified_plan_bounded(rng, n, tries, bound)
        if plan is None and max_depth is None and n > default:
            # no derivation of that many steps fits under the default height: a calculus where each rule takes
            # at most one derived premise (monadic, kinship) grows chains, whose height is the step count
            bound = n
            plan, deep_fallback = self._certified_plan_bounded(rng, n, tries, bound)
            fallback = fallback or deep_fallback
        return plan, fallback, bound

    def certified_plan(self, rng, n, tries: int = 8, max_depth: Optional[int] = None) -> tuple:
        """(plan, fallback): the rules of an n-step derivation within `max_depth` (default as in
        `sample_plan`, retrying with `max_depth=n` when `max_depth` is None and `n` exceeds the default)
        that certifies them all as required, its script kept for replay, or None after `tries` draws;
        fallback is the first uncertified plan drawn, or None."""
        plan, fallback, _ = self._certified_plan_with_bound(rng, n, tries, max_depth)
        return plan, fallback

    def _random_plan(self, rng, k):
        rules = sorted(self.pack.calculus.rules)
        if self.repeat_rules or k > len(rules):
            return rng.choices(rules, k=k)
        return rng.sample(rules, k=k)

    def _attempt(self, target, rng):
        pack, fresh = self.pack, Fresh()
        deep = target.min_depth > 1 and rng.random() < 0.8
        atlas = self.atlas if not target.exposed and target.necessity == "steps" else None
        # pruning that removes shortcuts would remove exactly the bypasses an exposure request asks for; and
        # the atlas's nogoods are step-identity ones, which a size-necessity target does not reject
        if target.shape is not None:
            main = self._main = derive_shape(pack.calculus, target.shape, rng, fresh, plan=target.rules or None,
                                             admissible=self._admissible, atlas=atlas,
                                             prefer=target.prefer, policy=self.policy, gen=self.gen)
        else:
            # replay the plan's construction half the time (keeps shapes varied), always when some relation is derived
            # only: free placement then rarely closes every leaf down to statable facts
            script = self._scripts.get(target.rules) if rng.random() < self.replay or self._derived_only else None
            if script and target.max_depth is not None and _height(script) > target.max_depth:
                # an unlinked replay keeps its recorded height: skip it above an explicit bound (the default
                # bound of 6 stays soft for replays, which is how long plans get placed)
                script = None
            main = ((script and self._derive(target.rules, rng, fresh, script=script, max_depth=target.depth_bound))
                    or self._derive(target.rules, rng, fresh, max_depth=target.depth_bound, deep=deep,
                                    atlas=atlas))
        if main is None:
            return None, "unplaceable"
        # with a shape and free rules, the intended proof's own rules are what must stay necessary
        want = pack.calculus.kinds(target.required if target.rules else main.rules)
        roles = {p: "proof" for p in main.premises}
        derivations, withheld = [main], []
        if target.proofs > 1:
            # Branch below a node whose ancestors contain all the required shared rule applications.
            req, kinds = self.pack.calculus.kinds(target.required), self.pack.calculus.kinds
            linked_slots = {slot for slot, _ in main.links}
            branches = []
            for i in range(len(main.nodes)):
                if i in linked_slots:
                    continue
                above = main.above(i)
                if not req - kinds(above):
                    branches.append((i, sum(above.values())))
            if not branches:
                return None, "no_bottleneck"
            node, n_above = rng.choice(branches)
            k = max(1, len(target.rules) - n_above)
            for _ in range(target.proofs - 1):
                tries = (self._derive(self._random_plan(rng, k), rng, fresh, root=main.nodes[node],
                                      max_depth=target.depth_bound) for _ in range(4))
                alt = next(filter(None, tries), None)
                if alt is None:
                    return None, "unplaceable_alternative"
                derivations.append(alt)
                roles.update({p: "alternative" for p in alt.premises if p not in roles})

        goal = main.conclusion
        if target.label in (None, "entailment"):  # a world asks its goal
            hypothesis = goal
        elif target.label == "contradiction":
            hypothesis = pack.negate(goal)
        else:
            hypothesis = goal
            for d in derivations:  # withhold one premise of every proof
                p = rng.choice(d.premises)
                if roles.pop(p, None):
                    withheld.append(p)

        _, near, failed, examples = self._distractors.place(target, main, rng, fresh, roles, withheld,
                                                           hypothesis, goal)

        if any(negation_depth(x) > self.max_negations for x in [*roles, hypothesis]):
            return None, "unreadable"
        premises = list(roles)
        rng.shuffle(premises)
        for _ in range(self.repairs + 1):
            universe = pack.universe([*premises, hypothesis])
            plan_ids = None
            if target.exposed:
                proof_premises = [*premises, *withheld]
                proof_universe = pack.universe([*proof_premises, hypothesis]) if withheld else universe
                inst_planned = _visible_plan(pack.calculus, main, proof_universe, proof_premises)
                if any(e[1] == main.conclusion for e in inst_planned):
                    plan_ids = [StepId(("step", *e)) for e in inst_planned]
            inst, why = self._certify(target, premises, hypothesis, goal, universe, roles, withheld, want,
                                      plan=plan_ids, proof=(main.premises, len(main.rules)))
            if inst is not None:
                visible = set(inst.premises)
                kept = [(m, aim) for m, aim, support in near if m not in visible and support <= visible]
                inst.near_misses, inst.near_miss_shortfall = kept, target.distractors.near_miss - len(kept)
                reasons = Counter(failed)
                if len(near) > len(kept):
                    reasons["cut_by_repair"] += len(near) - len(kept)
                inst.near_miss_reasons, inst.near_miss_examples = dict(reasons), examples
                if target.exposed and plan_ids:
                    inst.planned = inst_planned
                    inst.bypassed = self._bypassed(inst, plan_ids, inst_planned)
            if why != "shortcut":
                return inst, why
            drop = self._shortcut_cut(inst, want, main.premises)
            if not drop:
                break
            premises = [p for p in premises if p not in drop]
            self.stats["repaired"] += 1
        if self.learn and not target.exposed and target.necessity == "steps" and inst is not None \
                and inst.analysis.derivable:
            missing = want - inst.analysis.mandatory_kinds
            if self.atlas.lift(main.steps, set(missing), analysis=inst.analysis, nodes=main.nodes) is not None:
                self.stats["learned"] += 1
        return (None, "shortcut") if self.strict else (inst, "drift")

    @staticmethod
    def _bypassed(inst, plan_ids, planned):
        """The planned applications that are not mandatory, each with a witness proof that avoids it:
        the target's requested exposure, as identities and not as kind counts."""
        out = []
        for i, sid in enumerate(plan_ids):
            if not inst.analysis.is_mandatory(sid):
                witness = inst.analysis.proof_without(sid)
                if witness is not None:
                    steps = [(r, h, tuple(ps)) for _, r, h, ps in witness]
                    out.append((i, _order(steps, set(inst.analysis.given))))
        return out

    def _certify(self, target, premises, hypothesis, goal, universe, roles, withheld, want, plan=None, proof=None):
        """Calculus rejections that came before the shortcut repair (underivable; in strict mode shallow and a
        wrong exposed count) run first, and the oracle's label (z3) only on attempts that pass them. Shape and
        proof-count checks stay after the shortcut decision, since repair can change the analysis they read.
        The analysis is the one the label would select: a neutral target analyzes the premises with the
        withheld ones restored."""
        pack = self.pack
        want_label = target.label or "entailment"  # a world's goal is entailed by its premises
        full = premises + withheld if want_label == "neutral" else premises
        full_universe = pack.universe([*full, hypothesis]) if want_label == "neutral" else universe
        a = analyze(pack.calculus, full, goal, full_universe, cap=64)
        if not a.derivable:
            return None, "underivable"
        n_exposed = sum(1 for sid in plan or () if not a.is_mandatory(sid)) if target.exposed else None
        if self.strict:
            if a.depth < target.min_depth:
                return None, "shallow"
            if target.exposed and n_exposed != target.exposed:
                return None, f"exposed_{n_exposed}"
        label = pack.label(premises, hypothesis)
        if label == "entailment" and pack.entails(premises, pack.negate(hypothesis)):
            return None, "inconsistent"
        if label != want_label:
            return None, f"label_{label}"
        inst = Instance(premises, hypothesis, label, goal, universe, target,
                        roles={p: roles[p] for p in premises})
        if label == "neutral":
            inst.withheld = withheld
            if pack.entails(full, pack.negate(goal)):
                return None, "inconsistent_restoration"
        inst.analysis = a
        if a.depth < target.min_depth:
            return (None, "shallow") if self.strict else (inst, "drift")
        if target.exposed:  # identity-level: exactly k planned applications are bypassable, the rest mandatory
            if n_exposed != target.exposed:
                return (None, f"exposed_{n_exposed}") if self.strict else (inst, "drift")
        elif target.necessity == "size" and proof is not None:  # no shorter proof, every proof premise needed
            proof_premises, size = proof
            if not (a.exact and a.size == size and set(proof_premises) <= a.mandatory_premises
                    and a.requires(want, enumerate=True)):
                return inst, "shortcut"
        elif not a.requires(want):  # every planned application is a mandatory step (no enumeration)
            return inst, "shortcut"
        if target.shape is not None and a.topology != shape_topology(target.shape):
            return (None, "misshapen") if self.strict else (inst, "drift")
        if target.proofs > 1 and a.n_proofs < target.proofs:  # n_proofs enumerates: only when asked
            return (None, "merged_proofs") if self.strict else (inst, "drift")
        return inst, "ok"

    def _shortcut_cut(self, inst, want, proof):
        """Fewest premises to delete so every remaining proof makes the target's required rule
        applications, never touching the intended proof's premises; None when impossible."""
        a = inst.analysis
        if not a.exact:  # too many proofs to choose deletions from
            return None
        kinds = [kinds_of(p, rule_of) for p in a.proofs]
        keep = frozenset((*proof, *inst.withheld)) | {x for p in a.proofs for x in p if rule_of(x) is not None}
        # only stated premises can be deleted: proofs also start from background facts, and dropping one
        # would leave the premises unchanged
        bg = self.pack.calculus.background_set
        droppable = frozenset(x for p in a.proofs for x in p if rule_of(x) is None and x not in bg)
        return enforce(Pattern(None, None, a.proofs, kinds, a.exact), keep, rule_of,
                       want=want, droppable=droppable)


def _height(steps) -> int:
    """The number of rule applications on the longest path of a derivation's `steps` (Derivation.steps)."""
    heads = {head: premises for _, head, premises in steps}
    memo = {}

    def h(node):
        if node not in heads:
            return 0
        if node not in memo:
            memo[node] = 1 + max((h(p) for p in heads[node]), default=0)
        return memo[node]

    return max((h(head) for head in heads), default=0)
