"""Generation policy of a logic: what construction prefers to build, as opposed to
what the logic means (Signature, Calculus, solver) or how it is worded (Surface). One logic can be generated
under several policies without copying its signature:

    pack.with_generation(replace(pack.generation, nesting=3, negated_leaves=0.2))

`GenerationPolicy.from_pack` reads today's fields (`Symbol.leaf`, `stated`, `distinct_args`; `Signature.nesting`,
`term_nesting`, `negated_leaves`, `solved_grounding`; `Pack.atlas_size`, `consistent_distractors`), so every
existing pack generates byte-identically through it.

Not here: `Symbol.excluded` restricts what the logic admits (supplied formulas, query bindings, replay), so it
stays on the signature; a policy can only add exclusions, for generated formulas (`also_excluded`).
`Pack.location_trace` and `retry_neutral_substitutions` belong to the experiments that use them.
Distinct from `policy.Policy` (FMPolicy and kin), which orders rule choices inside shape construction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .signature import CONNECTIVES, PROP, Signature, degenerate as _degenerate
from .surface import FrozenDict, _frozen




@dataclass(frozen=True)
class GenerationPolicy:
    leaves: frozenset = frozenset()   # symbols that may fill an unconstrained formula slot (Symbol.leaf)
    stated: frozenset = frozenset()   # symbols construction may leave as a premise (Symbol.stated); others are
                                      # derived by the rules. Propositional atoms and unknown heads count as stated
    distinct_args: FrozenDict = field(default_factory=lambda: _frozen({}))  # head -> 1-based position
                                      # groups that never repeat a value in a generated formula
    also_excluded: FrozenDict = field(default_factory=lambda: _frozen({}))  # head -> ((index, constant),
                                      # ...) excluded from generated formulas on top of the logic's Symbol.excluded
    nesting: int = 2                  # how deep leaf symbols over formulas nest in a free slot
    term_nesting: int = 2             # how deep term constructors may nest in a generated formula
    negated_leaves: float = 0.0       # chance a free slot gets the negation of a leaf (needs "not")
    solved_grounding: bool = False    # bind closed-sort metavariables so a proof's nodes are jointly satisfiable
    prop_atoms: bool = False          # draw bare propositional atoms alongside leaf symbols when the logic admits them
    atlas_size: int = 3               # shortcut atlas enumerated up to this many steps
    consistent_distractors: bool = False

    def __post_init__(self):
        object.__setattr__(self, "leaves", frozenset(self.leaves))
        object.__setattr__(self, "stated", frozenset(self.stated))
        object.__setattr__(self, "distinct_args", _frozen({h: tuple(map(tuple, g)) for h, g in self.distinct_args.items()}))
        object.__setattr__(self, "also_excluded", _frozen({h: tuple(map(tuple, e)) for h, e in self.also_excluded.items()}))

    @classmethod
    def from_signature(cls, sig: Optional[Signature], **pack_fields) -> "GenerationPolicy":
        if sig is None:
            return cls(**pack_fields)
        return cls(leaves={n for n, s in sig.symbols.items() if s.leaf},
                   stated={n for n, s in sig.symbols.items() if s.stated},
                   distinct_args=sig.distinct_args, nesting=sig.nesting, term_nesting=sig.term_nesting,
                   negated_leaves=sig.negated_leaves, solved_grounding=sig.solved_grounding,
                   prop_atoms=bool(sig.prop_atoms), **pack_fields)

    @classmethod
    def from_pack(cls, pack) -> "GenerationPolicy":
        return cls.from_signature(pack.signature, atlas_size=pack.atlas_size,
                                  consistent_distractors=pack.consistent_distractors)

    # what construction asks of a policy; `sig` supplies the logic (symbols' argument sorts, connectives)

    def is_stated(self, sig: Optional[Signature], head) -> bool:
        return sig is None or head not in sig.symbols or head in self.stated

    def statable(self, sig: Optional[Signature], f) -> bool:
        """Whether f may be a premise: every atomic statement reached through connectives is stated."""
        if sig is None:
            return True
        if isinstance(f, tuple) and f[0] in sig.connectives:
            return all(self.statable(sig, x) for x in f[1:])
        return not isinstance(f, tuple) or self.is_stated(sig, f[0])

    def degenerate(self, f) -> bool:
        return _degenerate(f, self.distinct_args)

    def allowed(self, sig: Optional[Signature], f) -> bool:
        """Admitted by the logic (`Signature.allowed`) and by the policy's extra exclusions."""
        if sig is not None and not sig.allowed(f):
            return False
        return not self.also_excluded or self._not_also_excluded(f)

    def excludes(self, f) -> bool:
        """Whether the policy's extra exclusions (`also_excluded`) rule f out; the logic's own are
        `Signature.allowed`. For checks on formulas built after admission (renamed, substituted, negated)."""
        return bool(self.also_excluded) and not self._not_also_excluded(f)

    def _not_also_excluded(self, f) -> bool:
        if not isinstance(f, tuple) or not f:
            return True
        if any(i + 1 < len(f) and f[i + 1] == c for i, c in self.also_excluded.get(f[0], ())):
            return False
        return all(self._not_also_excluded(x) for x in f[1:])

    def banned(self, sig: Optional[Signature], formulas) -> dict:
        """Metavariable -> constants it may not be bound to (the logic's exclusions and the policy's)."""
        formulas = list(formulas)  # walked twice
        out = sig.banned(formulas) if sig is not None else {}
        if self.also_excluded:
            def walk(f):
                if not isinstance(f, tuple) or not f:
                    return
                for i, c in self.also_excluded.get(f[0], ()):
                    if i + 1 < len(f) and isinstance(f[i + 1], str) and f[i + 1].startswith("?"):
                        out.setdefault(f[i + 1], set()).add(c)
                for x in f[1:]:
                    walk(x)
            for f in formulas:
                walk(f)
        return out

    def leaf(self, sig: Signature, fresh, rng, depth: Optional[int] = None):
        """What a free formula slot becomes (`Signature.leaf`, under this policy)."""
        depth = self.nesting if depth is None else depth
        if self.negated_leaves and "not" in sig.connectives and rng.random() < self.negated_leaves:
            return ("not", self._positive_leaf(sig, fresh, rng, depth) or fresh.var())
        return self._positive_leaf(sig, fresh, rng, depth)

    def _positive_leaf(self, sig, fresh, rng, depth):
        leaves = [s for s in sig.symbols.values()  # signature order: the draw is the legacy one
                  if s.name in self.leaves and s.name in self.stated and s.ret == PROP
                  and (depth > 0 or PROP not in s.args)]
        if not leaves or (self.prop_atoms and sig.prop_atoms and rng.random() < 1 / (len(leaves) + 1)):
            return None
        s = rng.choice(leaves)
        return (s.name, *((self.leaf(sig, fresh, rng, depth - 1) or fresh.var()) if a == PROP else fresh.var()
                          for a in s.args))

    def missing(self, sig: Optional[Signature]) -> list:
        """Names this policy uses that the logic does not declare."""
        if sig is None:
            return []
        known = set(sig.symbols) | set(CONNECTIVES)
        return sorted({*self.leaves, *self.stated, *self.distinct_args, *self.also_excluded} - known)


def generation_of(pack) -> GenerationPolicy:
    """`pack.generation`, or for a duck-typed pack object without one, the policy read off its legacy fields."""
    gen = getattr(pack, "generation", None)
    if gen is not None:
        return gen
    return GenerationPolicy.from_signature(getattr(pack, "signature", None),
                                           atlas_size=getattr(pack, "atlas_size", 3),
                                           consistent_distractors=getattr(pack, "consistent_distractors", False))
