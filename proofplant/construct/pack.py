"""A pack is everything logic-specific about construction, declared as data.

    PACK = declare("csp", signature, rules)

gives a calculus (structure), a z3 oracle compiled from the signature (labels) and a template realizer
(text); a pack may override `entails` or `render` when its semantics or language needs more (an external
prover, a grammar). New logics, embedded ones included (modal logic through its standard translation,
many-valued logics as finite domains), are new packs; nothing else changes. `proofplant.construct.check`
validates a pack: rule soundness against the oracle, requireability, rendering.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Optional

from .calculus import Analysis, Calculus, Closure, Universe
from .oracle import z3_entails
from .realize import Realizer, classical_surface, verbatim
from .signature import PROP, Signature, negate as _negate, parse
from .generation import GenerationPolicy
from .surface import Surface
from .terms import matches


@dataclass(frozen=True)
class Pack:
    name: str
    calculus: Calculus
    negate: Callable          # formula -> its negation (no stacked double negations)
    entails: Callable         # (premises, formula) -> bool; must be complete: labels rest on it. With a
                              # signature, it is the signature's z3 semantics or an accelerator of it (see declare)
    render: Callable          # (premises, hypothesis, rng) -> (premises text, hypothesis text)
    signature: Optional[Signature] = None
    atlas_size: int = 3       # shortcut atlas enumerated up to this many steps (larger ones are learned)
    surface: Callable = verbatim  # (formula, "premise" | "hypothesis") -> the equivalent form rendered
    implicit: tuple = ()      # facts every analysis universe admits although no statement names them: the
                              # stated theory's own constants (boxes: "no box", where a removed object goes)
    constants: tuple = ()     # bare constants every analysis universe admits (grid houses, planning steps
                              # and rooms): names, never formulas, so sort inference never reads them

    consistent_distractors: bool = False
    retry_neutral_substitutions: bool = False
    location_trace: Optional[Callable] = None  # (rng, min_steps, max_steps) -> (premises, query, question template)
    native: Optional[Callable] = field(default=None, compare=False)  # (pack, req) -> Proposer: the pack's own
                                    # construction (source "native"); its worlds are certified like any other
    generation_policy: Optional[GenerationPolicy] = field(default=None, compare=False)  # set by with_generation;
                                    # None: the legacy fields above and on the signature (`generation`)

    def __post_init__(self):
        bare = [f for f in self.implicit if isinstance(f, str)]
        if bare:
            raise ValueError(f"pack {self.name!r}: bare constants {bare[:3]} go in `constants`, not `implicit` "
                             "(implicit holds facts; a bare name would be read as a proposition)")

    @property
    def closed(self) -> tuple:
        """What the analysis universe closes under (owned by `self.calculus`)."""
        return self.calculus.closed

    def universe(self, formulas, schematic=frozenset()):
        """The analysis universe over `formulas` plus the pack's implicit facts."""
        u = Universe(map(self.calculus.canonical, (*formulas, *self.implicit)), self.negate, self.closed, schematic,
                     nested=self.nested_builds, connectives=self.signature.connectives if self.signature else None)
        u.literals.update(self.constants)
        u.unordered = self.calculus.unordered or None  # already canonical (Universe.canonicalized)
        if self.signature:
            for axiom in self.signature.axioms:
                # A rule may introduce a named entity even when the premises omit it.
                u.literals.update(c for c, sort in getattr(axiom, "declares", {}).items() if sort != PROP)
        return u

    @property
    def nested_builds(self):
        if self.signature is None:
            return {}
        return {name: tuple(i for i, sort in enumerate(sym.args) if sort == PROP)
                for name, sym in self.signature.symbols.items() if PROP in sym.args}

    def answers(self, premises, query) -> list:
        """Every derivable instance of `query` (a formula with metavariables, or DSL text such as
        "ancestor ann X"): [(binding, analysis)], where binding maps each metavariable name to its value
        and analysis certifies the instance (depth, mandatory steps, proofs). Patterns match the
        bounded calculus closure, excluding theory facts. For typed grounding and semantic answers
        use query_analysis."""
        calc, q = self.calculus, parse(query) if isinstance(query, str) else query
        premises = [calc.canonical(p) for p in premises]
        def ground(t):
            return not (isinstance(t, str) and t.startswith("?")) and (not isinstance(t, tuple) or all(map(ground, t)))
        # a ground query joins the universe, as in ordinary analysis (a compound goal may be absent from the premises)
        closure = Closure(calc, premises, self.universe([*premises, calc.canonical(q)] if ground(q) else premises))
        out = []
        for f in sorted(closure.round, key=repr):
            if f in calc.background_set:
                continue
            for s in matches(q, f, {}, calc.unordered):
                out.append(({v[1:]: x for v, x in sorted(s.items())}, Analysis(calc, closure, premises, f)))
        return out

    @property
    def realizer(self):
        """The Realizer behind `render` (its lexicon and statement wording), or None for a custom render."""
        r = getattr(self.render, "__self__", None)
        return r if isinstance(r, Realizer) else None

    @property
    def generation(self) -> GenerationPolicy:
        """The generation policy: the one given to `with_generation`, else read off today's fields (re-read on each
        access, so `replace(pack, atlas_size=...)` and signature edits keep working). Construction entry points
        resolve it once per call."""
        p = self.generation_policy
        return p if p is not None else GenerationPolicy.from_pack(self)

    def with_generation(self, policy: GenerationPolicy) -> "Pack":
        """The same logic generated under another policy: same calculus, solver, surface and certificates
       . Raises ValueError when the policy names symbols the logic does not declare."""
        missing = policy.missing(self.signature)
        if missing:
            raise ValueError(f"policy for {self.name!r} names unknown symbols: {', '.join(missing[:5])}")
        if self.signature is not None and policy.prop_atoms and not self.signature.prop_atoms:
            raise ValueError(f"policy for {self.name!r} enables prop_atoms, which the logic does not admit")
        return replace(self, generation_policy=policy)

    @property
    def wording(self) -> Optional[Surface]:
        """The pack's Surface (templates, lexicons, theory sentences, role rewrite), or None for a custom render."""
        r = self.realizer
        return r.wording if r is not None else None

    def with_surface(self, surface: Surface) -> "Pack":
        """The same logic in other words: same calculus, solver and certificates, rendered with `surface`
       . Raises ValueError on a custom render, or when `surface` lacks wording the pack's own
        surface has (`Surface.missing`). Certificates are unchanged, but displayed text depends on the surface:
        replay rows rendered with it (`rowcheck.display_row`) against this pack, e.g. registered under its own
        name (`packs.register(replace(variant, name=...))`)."""
        r = self.realizer
        if r is None or self.signature is None:
            raise ValueError(f"pack {self.name!r} has a custom render: no surface to replace")
        missing = surface.missing(self.signature)
        if missing:
            raise ValueError(f"surface for {self.name!r} lacks: {', '.join(missing[:5])}")
        return replace(self, render=Realizer(self.signature, wording=surface).render,
                       surface=surface.rewrite)

    def label(self, premises, hypothesis):
        if self.entails(premises, hypothesis):
            return "entailment"
        if self.entails(premises, self.negate(hypothesis)):
            return "contradiction"
        return "neutral"


def declare(name: str, signature: Signature, rules, builds: tuple = (), entails: Optional[Callable] = None,
            render: Optional[Callable] = None, atlas_size: int = 3,
            surface: Optional[Callable] = classical_surface) -> Pack:
    """A pack from a signature and rules. `builds`: connectives that rules construct (e.g. "->" for
    hypothetical syllogism), so the analysis universe admits them; symbol applications always are.
    `surface`: equivalent forms per role for rendering (classical by default, like the negation;
    None renders every formula as is).
    `entails`: by default z3 over the signature. A custom one must be an accelerator of that semantics, not a
    different logic: it agrees with z3 wherever z3 decides, may raise `oracle.Undecided`, and may decide where z3
    times out only with evidence (a calculus proof or a countermodel, as `accel.accelerated` does). Proofs,
    countermodels and certificates all come from the signature, so a stronger or weaker oracle would only filter
    problems silently, and world rows would follow it while `Problem` follows z3.
    `check.oracle_agreement` tests the contract, and the pack audit (`python -m proofplant.construct.check`) runs it."""
    surface = surface or verbatim
    return Pack(name, Calculus(rules, signature, builds=builds), _negate, entails or z3_entails(signature),
                render or Realizer(signature, surface).render,
                signature=signature, atlas_size=atlas_size, surface=surface)
