"""What to construct: a target is a request for a certified structure, not a generator setting.

Every field is checked on the constructed instance by independent analysis (semantics for the label,
the calculus for structure); construction only proposes.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from .build import shape_topology


@dataclass(frozen=True)
class Distractors:
    irrelevant: int = 0   # derivations over unrelated atoms
    near_miss: int = 0    # derivations of the hypothesis or its negation missing exactly one premise
    shared: float = 0.0   # chance that a distractor constant reuses a same-sort constant of the proof (0: fresh)


@dataclass(frozen=True)
class Target:
    label: Optional[str]             # entailment | contradiction | neutral, or None: a world (premises and a
                                     # goal they entail, consistently) that any task head can project; NLI
                                     # labels then come from heads.goal_variant like every other answer
    rules: tuple                     # rule applications of the intended proof (a multiset plan)
    proofs: int = 1                  # at least this many minimal proofs of the conclusion
    shared: Optional[tuple] = None   # rule applications every proof must make (a multiset); default:
                                     # all of `rules` for one proof, none for several
    min_depth: int = 1               # height of the *shallowest* proof
    max_depth: Optional[int] = None  # construction bound on the intended proof (depth_bound: 6 for free placement,
                                     # the skeleton's height for a shape; an explicit bound below it is rejected)
    distractors: Distractors = field(default_factory=Distractors)
    shape: Optional[tuple] = None    # a proof skeleton (build.derive_shape): the intended proof has exactly
                                     # this shape, certified on the mandatory steps (spine, joins); `rules`
                                     # may then be empty (free) or a multiset of the skeleton's size
    prefer: Optional[frozenset] = None  # with a free shape: rule kinds to try first (a soft steer)
    exposed: int = 0                  # of the intended proof's applications, exactly this many must be
                                     # *bypassable*: some proof of the same conclusion avoids them (an
                                     # atlas nogood is one source, any other a legitimate one too). 0, the
                                     # default, keeps every planned application mandatory. The certificate
                                     # names the bypassed applications with a witness proof for each,
                                     # re-checked by `certcheck` like the mandatory claims.
    necessity: str = "steps"         # "steps": every planned application is mandatory (the paper's measure).
                                     # "size": the proof may be regrouped (A<B<C<D through either middle
                                     # lemma) as long as no shorter proof exists, every premise of the
                                     # intended proof is needed and every minimal proof makes the planned
                                     # rule kinds. Admits associative composition that "steps" rejects

    def __post_init__(self):
        if self.label not in (None, "entailment", "contradiction", "neutral"):
            raise ValueError("label is entailment, contradiction, neutral or None (a world)")
        if self.required - Counter(self.rules):
            raise ValueError("shared rules must be part of the intended proof")
        if self.shape is not None and self.proofs > 1:
            raise ValueError("shape targets describe a single proof")
        if self.shape is not None and self.max_depth is not None and self.max_depth < shape_topology(self.shape)["spine"]:
            raise ValueError(f"max_depth {self.max_depth} is below the height of the shape "
                             f"({shape_topology(self.shape)['spine']}): the shape path builds exactly that proof")
        if self.necessity not in ("steps", "size"):
            raise ValueError("necessity is 'steps' or 'size'")
        if self.necessity == "size" and self.exposed:
            raise ValueError("exposure is defined on mandatory steps; use necessity='steps'")
        if self.exposed < 0:
            raise ValueError("exposed counts bypassable planned applications; it cannot be negative")

    @property
    def depth_bound(self) -> int:
        """The bound construction uses: max_depth when given, else the shape's height, else 6."""
        if self.max_depth is not None:
            return self.max_depth
        return shape_topology(self.shape)["spine"] if self.shape is not None else 6

    @property
    def required(self) -> Counter:
        if self.shared is not None:
            return Counter(self.shared)
        return Counter(self.rules) if self.proofs == 1 else Counter()
