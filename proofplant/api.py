"""The front door: sample certified problems, and check them.

    import proofplant as pp
    p = pp.generate("monadic", mandatory_steps=3, label="entailment", seed=0)
    print(p.text)
    assert p.verify() == []

A request becomes a construction target (label, a plan of `mandatory_steps` rule applications, proofs,
distractors), the synthesizer builds a problem for it, and only problems whose certified structure meets
the request are returned: the problem has exactly `mandatory_steps` mandatory steps (each proof of the
conclusion makes them), covering the plan's rule kinds (checked as kinds, not as the planned applications),
and the label is decided by the logic's solver. Attempts that fail are retried a bounded number of times.
"""
from __future__ import annotations

from collections import Counter

import random
from dataclasses import dataclass, field
from typing import Literal, Optional

from .construct.oracle import Undecided
from .construct.packs import NAMES as LOGICS
from .construct.packs import REGISTERED
from .construct.packs import get as get_pack
from .construct.packs import register as register_pack  # noqa: F401 (public: pp.register_pack)
from .construct.realize import LexiconExhausted
from .construct.synth import Instance, Synthesizer, export_certificate
from .construct.target import Distractors, Target

LABELS = ("entailment", "contradiction", "neutral")


class GenerationError(RuntimeError):
    """No problem met the request within the attempt budget."""


@dataclass(frozen=True)
class Problem:
    logic: str
    premises: tuple[str, ...]  # English sentences, in presentation order
    hypothesis: str
    label: Literal["entailment", "contradiction", "neutral"]
    mandatory_steps: int     # rule applications every proof must make (for neutral: once `withheld` is restored)
    proofs: int              # minimal proofs of the conclusion
    depth: int               # height of the shallowest proof
    certificate: dict = field(repr=False)  # self-contained, checked by proofplant.certcheck
    instance: Instance = field(repr=False)  # formulas, analysis and roles, for programmatic use
    # What the structural fields (mandatory_steps, proofs, depth) describe: "visible" for entailment and
    # contradiction; "counterfactual" for neutral, where they describe the problem with the withheld premises
    # restored, not the problem shown. Pool the two only on purpose.
    scope: Literal["visible", "counterfactual"] = "visible"
    # False when proof enumeration hit its cap: `proofs` is then a lower bound. mandatory_steps and depth are
    # exact either way (read off the chase, no enumeration).
    proofs_exact: bool = True

    def __post_init__(self):
        object.__setattr__(self, "premises", tuple(self.premises))
        cert = self.certificate
        if isinstance(cert, dict):
            if "pack" in cert and cert["pack"] != self.logic:
                raise ValueError(f"Problem.logic ({self.logic!r}) disagrees with certificate pack ({cert['pack']!r})")
            if "label" in cert and cert["label"] != self.label:
                raise ValueError(f"Problem.label ({self.label!r}) disagrees with certificate label ({cert['label']!r})")
            if "mandatory_steps" in cert and len(cert["mandatory_steps"]) != self.mandatory_steps:
                raise ValueError("Problem.mandatory_steps disagrees with certificate mandatory_steps")
            expected_scope = "counterfactual" if cert.get("withheld") else "visible"
            if self.scope != expected_scope:
                raise ValueError(f"Problem.scope ({self.scope!r}) disagrees with certificate scope ({expected_scope!r})")

    @property
    def text(self) -> str:
        return "\n".join(self.premises) + f"\nHypothesis: {self.hypothesis}\nLabel: {self.label}"

    @property
    def mandatory_rules(self) -> dict:
        """Mandatory steps counted by inference rule (as in pp.analyze)."""
        return dict(sorted(Counter(s[1] for s in self.instance.analysis.mandatory_steps).items()))

    def verify(self) -> list:
        """Re-check what the problem publishes; [] means every claim holds. The label, the mandatory steps
        and the proof in the certificate go to the independent checker, bound to the logic, which recomputes
        the label query, rules and background from the stated premises instead of trusting the certificate's
        own (`queries.check_bound`). The summary fields (mandatory_steps, proofs, proofs_exact, depth) are
        compared with the instance's analysis, so an edited field is reported; they are not re-derived by the
        independent checker."""
        from .construct.queries import check_bound
        errors = list(check_bound(self.certificate, get_pack(self.logic)))
        a = self.instance.analysis
        for name, published, measured in (("mandatory_steps", self.mandatory_steps, len(a.mandatory_steps)),
                                          ("proofs", self.proofs, a.n_proofs),
                                          ("proofs_exact", self.proofs_exact, a.exact),
                                          ("depth", self.depth, a.depth)):
            if published != measured:
                errors.append(f"{name}: published {published!r}, analysis gives {measured!r}")
        return errors

    def to_dict(self) -> dict:
        return {"logic": self.logic, "premises": list(self.premises), "hypothesis": self.hypothesis, "label": self.label,
                "mandatory_steps": self.mandatory_steps, "mandatory_rules": self.mandatory_rules,
                "proofs": self.proofs, "proofs_exact": self.proofs_exact, "depth": self.depth, "scope": self.scope,
                "certificate": self.certificate}


def _synth(logic: str) -> Synthesizer:
    # Public sampling uses only the precomputed atlas.
    return Synthesizer(get_pack(logic), strict=True, learn=False)


def _one(synth, logic, rng, mandatory_steps, label, distractors, require=None) -> Optional[Problem]:
    pack = synth.pack
    lab = label or rng.choice(LABELS)
    kinds = lambda plan: set(pack.calculus.kinds(plan))  # noqa: E731  (plans name schemas; steps, families)
    bound = None
    for _ in range(200 if require else 1):  # plans are cheap: steer them toward a required rule family
        plan, bound = synth.sample_plan_bounded(rng, mandatory_steps, max_depth=bound)
        if not require or require & kinds(plan):
            break
    if len(plan) != mandatory_steps or (require and not require & kinds(plan)):
        return None
    target = Target(label=lab, rules=plan, max_depth=bound,
                    distractors=Distractors(irrelevant=distractors, near_miss=distractors and rng.randint(0, 1)))
    try:
        inst = synth.realize(target, rng)
        if inst is None or inst.label != lab:
            return None
        a = inst.analysis
        if len(a.mandatory_steps) != mandatory_steps:
            return None
        if require and not require & {s[1] for s in a.mandatory_steps}:  # certified, not just planned
            return None
    except Undecided:
        return None
    return _problem(pack, logic, inst, rng)


def _problem(pack, logic, inst, rng) -> Optional[Problem]:
    """The rendered, certified Problem for an instance, or None."""
    try:
        premises, hypothesis = pack.render(inst.premises, inst.hypothesis, rng)
        cert = export_certificate(pack, inst)
    except (Undecided, LexiconExhausted):  # undecidable label, or more constants than the lexicon has words
        return None
    if cert is None:
        return None
    if isinstance(premises, str):
        premises = [s for s in premises.split("\n") if s.strip()]
    a = inst.analysis
    return Problem(logic, list(premises), hypothesis, inst.label, len(a.mandatory_steps), a.n_proofs, a.depth,
                   cert, inst, scope="counterfactual" if inst.counterfactual else "visible", proofs_exact=a.exact)


def generate(logic: str = "propositional", mandatory_steps: int = 3, label: Optional[str] = None,
             n: Optional[int] = None, seed: int = 0, distractors: int = 1, max_attempts: int = 50,
             require_rules: Optional[set] = None):
    """Certified problem(s) of a logic with exactly `mandatory_steps` mandatory rule applications.

    logic: one of proofplant.LOGICS. label: entailment, contradiction, neutral, or None for a random one
    per problem. n: None returns one Problem, an integer returns a list of n. distractors: irrelevant
    derivations added per problem (0 for none). require_rules: a set of rule names (see
    proofplant.rules(logic), which lists rule families: schemas that differ only in argument order share one);
    every problem then has a mandatory step of one of them, so every proof
    applies it, e.g. the modal rules for problems that need modal reasoning. Deterministic for a given seed and code version; raises
    GenerationError when `max_attempts` attempts per problem all fail (an unplaceable request)."""
    try:
        pack = get_pack(logic)
    except KeyError:
        raise KeyError(f"unknown logic {logic!r}; known: {', '.join((*LOGICS, *REGISTERED))}") from None
    if label is not None and label not in LABELS:
        raise ValueError(f"label must be one of {LABELS} or None")
    if mandatory_steps < 1:
        raise ValueError("mandatory_steps must be at least 1")
    if n is not None and (type(n) is not int or n < 0):
        raise ValueError("n must be None or a nonnegative integer")
    require = None
    if require_rules:
        calc = pack.calculus
        unknown = {r for r in require_rules if r not in calc.rules and r not in calc.families}
        if unknown:
            raise ValueError(f"unknown rules for {logic}: {sorted(unknown)}")
        require = {calc.rules[r].family if r in calc.rules else r for r in require_rules}  # schema -> family
    synth, rng, out = _synth(logic), random.Random(seed), []
    for _ in range(1 if n is None else n):
        for _ in range(max_attempts):
            p = _one(synth, logic, rng, mandatory_steps, label, distractors, require)
            if p is not None:
                out.append(p)
                break
        else:
            raise GenerationError(f"no {logic} problem with {mandatory_steps} mandatory steps"
                                  f"{' and label ' + label if label else ''}"
                                  f"{' using ' + '/'.join(sorted(require)) if require else ''} in {max_attempts} attempts")
    return out[0] if n is None else out


def rules(logic: str) -> list:
    """Names of a logic's inference rules (its calculus), for require_rules and families. These are rule
    families, the names certificates count steps by: schemas that differ only in argument order or position
    (e.g. grid's left and left_back) share one."""
    return get_pack(logic).calculus.families


def _family_sets(calc, families: dict) -> dict:
    """Family names, or schema names mapped to their family; unknown names raise ValueError."""
    out = {}
    for f, rs in families.items():
        unknown = {r for r in rs if r not in calc.rules and r not in calc.families}
        if unknown:
            raise ValueError(f"unknown rules in family {f!r}: {sorted(unknown)}")
        out[f] = {calc.rules[r].family if r in calc.rules else r for r in rs}
    return out


def _needed(pack, premises, goal, fams: set) -> bool:
    """Exact: does every proof apply a rule of `fams`? (The goal is underivable once they are removed.)"""
    from .construct.calculus import Calculus
    from .construct.calculus import analyze as _analyze
    calc = Calculus([r for r in pack.calculus.rules.values() if r.family not in fams], signature=pack.signature,
                    closed=pack.calculus.closed)
    return not _analyze(calc, list(premises), goal, pack.universe([*premises, goal]), cap=1).derivable


def analyze(logic: str, premises: list, hypothesis, families: Optional[dict] = None) -> dict:
    """Proof-level audit of one problem written in a logic's formulas (relative to that logic's calculus).

    premises and hypothesis are formulas in the logic's syntax, e.g. for propositional logic
    ["a", ("->", "a", "b")] and "b". Returns, for the hypothesis (entailment) or its negation
    (contradiction), whichever the calculus derives:

      proofs                 number of minimal proofs (a lower bound when exact is False)
      mandatory_steps        rule applications every proof makes; mandatory_rules: the same, by rule
      depth                  levels of the shallowest proof
      rules_in_every_proof   rules every proof applies, with the least number of times (a rule can be
                             needed by every proof at different places, so this can exceed mandatory_rules).
                             Which rules is exact (tested by removing the rule and re-deriving); the count is
                             exact when exact is True, else a lower bound
      rule_share             for each rule, the share of enumerated minimal proofs that apply it
      families_in_every_proof  with families={"name": {rule, ...}}: whether every proof applies some rule
                             of the family, e.g. {"disjunction": {"disjunctive_syllogism",
                             "constructive_dilemma"}}; this is how an advertised operator is checked.
                             Exact, also when enumeration is capped (the family is removed and the goal
                             re-derived)
      mandatory_premises     premises every proof uses
      inconsistent           the calculus derives the negation too (inconsistent premises): the reported
                             label is then one of two

    A step or rule found optional here stays optional under any richer calculus. pp.summarize
    aggregates these over a dataset."""
    from .construct.calculus import rule_counts
    from .construct.calculus import analyze as _analyze
    pack = get_pack(logic)
    fam_sets = _family_sets(pack.calculus, families) if families else None
    for label, goal in (("entailment", hypothesis), ("contradiction", pack.negate(hypothesis))):
        a = _analyze(pack.calculus, list(premises), goal, pack.universe([*premises, goal]))
        if a.derivable:
            uses = [set(rule_counts(p)) for p in a.proofs]
            mandatory = Counter(s[1] for s in a.mandatory_steps)
            if a.exact:
                every = dict(a.required_rules)
            else:  # enumeration capped: a rule in every enumerated proof may still be avoidable
                candidates = set.intersection(*uses) if uses else set(pack.calculus.families)
                every = {r: max(mandatory[r], 1) for r in candidates
                         if _needed(pack, premises, goal, {r})}
            out = {"derivable": label, "proofs": a.n_proofs, "mandatory_steps": len(a.mandatory_steps),
                   "depth": a.depth, "mandatory_rules": dict(sorted(mandatory.items())),
                   "rules_in_every_proof": dict(sorted(every.items())),
                   "rule_share": ({r: round(sum(r in u for u in uses) / len(uses), 3)
                                   for r in sorted(set().union(*uses))} if uses else {}),
                   "mandatory_premises": len(a.mandatory_premises), "premises": len(premises), "exact": a.exact}
            # premises that derive both the hypothesis and its negation: every label is derivable
            out["inconsistent"] = label == "entailment" and _analyze(
                pack.calculus, list(premises), pack.negate(hypothesis),
                pack.universe([*premises, pack.negate(hypothesis)]), cap=1).derivable
            if fam_sets:
                # an enumerated proof avoiding the family settles it; otherwise remove the family and re-derive
                out["families_in_every_proof"] = {
                    f: all(u & rs for u in uses) and (a.exact or _needed(pack, premises, goal, rs))
                    for f, rs in fam_sets.items()}
            return out
    return {"derivable": None, "premises": len(premises)}


def summarize(analyses: list, labels: Optional[list] = None) -> dict:
    """Dataset-level audit from per-problem pp.analyze results (and, optionally, the dataset's labels).

    Returns the share of problems the calculus derives, means of proofs, mandatory steps and depth over
    derivable problems, the share with no mandatory step, and for each rule (and family, if analyze was
    given families) the share of derivable problems where every proof applies it: an advertised operator
    at 0% is never needed. With labels ("entailment"/"contradiction"/anything else for neutral; one per analysis), also
    label_disagreement, the share where the calculus derives a label other than the dataset's, and
    labelled_but_underivable, the share labelled E or C that the calculus does not derive. Shares with
    an empty denominator are None."""
    der = [a for a in analyses if a.get("derivable")]
    out = {"problems": len(analyses), "derivable": round(len(der) / len(analyses), 3) if analyses else None}
    if der:
        mean = lambda k: round(sum(a[k] for a in der) / len(der), 2)  # noqa: E731
        out.update(proofs=mean("proofs"), mandatory_steps=mean("mandatory_steps"), depth=mean("depth"),
                   no_mandatory_step=round(sum(a["mandatory_steps"] == 0 for a in der) / len(der), 3),
                   exact=round(sum(a["exact"] for a in der) / len(der), 3))
        rules = sorted({r for a in der for r in a["rule_share"]})
        out["rule_in_every_proof"] = {r: round(sum(r in a["rules_in_every_proof"] for a in der) / len(der), 3)
                                      for r in rules}
        fams = sorted({f for a in der for f in a.get("families_in_every_proof", {})})
        if fams:
            out["family_in_every_proof"] = {f: round(sum(a["families_in_every_proof"].get(f, False) for a in der)
                                                     / len(der), 3) for f in fams}
        out["inconsistent"] = round(sum(a.get("inconsistent", False) for a in der) / len(der), 3)
    if labels is not None:
        if len(labels) != len(analyses):
            raise ValueError(f"{len(labels)} labels for {len(analyses)} analyses")
        norm = lambda x: x if x in ("entailment", "contradiction") else None  # noqa: E731
        pairs = list(zip(analyses, map(norm, labels)))
        # contradicted: the calculus derives a label other than the dataset's (a neutral one included);
        # underivable: the dataset says E or C but the calculus derives nothing (incompleteness or a wrong label)
        out["label_disagreement"] = round(sum(a.get("derivable") is not None and a["derivable"] != l
                                              for a, l in pairs) / len(pairs), 3) if pairs else None
        out["labelled_but_underivable"] = round(sum(a.get("derivable") is None and l is not None
                                                    for a, l in pairs) / len(pairs), 3) if pairs else None
    return out


def audit_premises(premises: list, entails, limit: Optional[int] = 64) -> dict:
    """Premise-level audit of one problem, calculus-free: works on any dataset given an entailment oracle.

    entails(subset) -> bool says whether a subset of the premises still yields the label (e.g. a z3 call
    on the dataset's formulas). Enumerates the minimal premise sets that do (up to `limit`) and returns how
    many there are (> 1: an alternative justification exists), the smallest one's size, the premises in
    every minimal set (indispensable, exact even when the enumeration is capped: each candidate is tested by
    deleting it) and the share of premises in none (never needed; an upper bound when complete is False).
    For an empty premise list this share is None."""
    from .core.lattice import Oracle, enumerate_lattice, necessary
    items = list(range(len(premises)))
    oracle = Oracle(lambda s: entails([premises[i] for i in sorted(s)]))
    sups, _, complete = enumerate_lattice(items, oracle, limit=limit)
    if not sups:
        return {"supports": 0, "premises": len(premises), "complete": complete}
    used = set().union(*sups)
    if complete:
        every = set.intersection(*map(set, sups))
    else:  # capped: a premise in every listed set may be avoidable; test each by deleting it
        every = set(necessary(items, oracle, frozenset(sups[0])))
    # capped, the share of premises in no listed set is an upper bound on the never-needed share
    return {"supports": len(sups), "complete": complete, "min_support": min(map(len, sups)),
            "indispensable": sorted(every), "never_needed": round(1 - len(used) / len(premises), 3) if premises else None,
            "premises": len(premises)}
