"""The wording of a logic: everything rendering reads and nothing the solver or the
calculus reads. One logic can have several surfaces (another lexicon, other templates, another language)
without copying its signature.

    pack.with_surface(replace(pack.wording, lexicons={**pack.wording.lexicons, "Person": names}))

`Surface.from_signature` reads today's fields (`Symbol.templates`, `Symbol.negated`, `Sort.lexicon`, the phrases
of `Sort.fixed`, `Signature.theory`, `Signature.prop_lexicon`) and the pack's role rewrite, so every existing pack
renders byte-identically through it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from .signature import PROP, Signature


def verbatim(f, role):
    return f


class FrozenDict(dict):
    """A read-only dict that still copies and pickles (packs are deep-copied in tests and sent to workers)."""

    def _read_only(self, *a, **k):
        raise TypeError("read-only mapping")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _read_only

    def __reduce__(self):
        return (FrozenDict, (dict(self),))


def _frozen(d) -> FrozenDict:
    return FrozenDict(d)


@dataclass(frozen=True)
class Surface:
    templates: FrozenDict = field(default_factory=lambda: _frozen({}))  # symbol -> realizations
    negated: FrozenDict = field(default_factory=lambda: _frozen({}))    # symbol -> realizations of its negation
    lexicons: FrozenDict = field(default_factory=lambda: _frozen({}))   # sort -> words, or rng, n -> phrases
    phrases: FrozenDict = field(default_factory=lambda: _frozen({}))    # closed sort -> {constant: phrase}
    theory: tuple = ()                    # sentences stating the axioms and background, before every premise list
    prop_lexicon: Optional[Callable] = None  # rng, n -> phrases for propositional atoms
    rewrite: Callable = verbatim          # (formula, "premise" | "hypothesis") -> the equivalent form rendered
    names: FrozenDict = field(default_factory=lambda: _frozen({}))  # constant -> spelling the theory sentences use
                                          # (imported theories name constants); edit it with `theory`

    def __post_init__(self):  # a snapshot: later changes to the caller's lists and dicts do not reach it
        object.__setattr__(self, "templates", _frozen({k: tuple(v) for k, v in self.templates.items()}))
        object.__setattr__(self, "negated", _frozen({k: tuple(v) for k, v in self.negated.items()}))
        object.__setattr__(self, "lexicons", _frozen({k: v if callable(v) else tuple(v)
                                                      for k, v in self.lexicons.items()}))
        object.__setattr__(self, "phrases", _frozen({s: _frozen(p) for s, p in self.phrases.items()}))
        object.__setattr__(self, "theory", tuple(self.theory))
        object.__setattr__(self, "names", _frozen(self.names))

    @classmethod
    def from_signature(cls, sig: Signature, rewrite: Callable = verbatim, names=None) -> "Surface":
        return cls(templates={n: s.templates for n, s in sig.symbols.items() if s.templates},
                   negated={n: s.negated for n, s in sig.symbols.items() if s.negated},
                   lexicons={n: s.lexicon for n, s in sig.sorts.items() if s.lexicon},
                   phrases={n: dict(s.fixed) for n, s in sig.sorts.items() if s.fixed},
                   theory=sig.theory, prop_lexicon=sig.prop_lexicon, rewrite=rewrite, names=names or {})

    def missing(self, sig: Signature) -> list:
        """What this surface lacks to render every formula of `sig` that the signature's own wording renders:
        templates of a templated symbol, a lexicon or phrases of a sort, words for propositional atoms."""
        out = [f"templates of {n}" for n, s in sig.symbols.items() if s.templates and not self.templates.get(n)]
        out += [f"phrases for {n}, which is not a closed sort" for n in self.phrases
                if n not in sig.sorts or not sig.sorts[n].fixed]
        out += [f"phrase of {s.name} constant {c}" for s in sig.sorts.values() for c, _ in s.fixed
                if c not in self.phrases.get(s.name, {})]
        out += [f"lexicon of {n}" for n, s in sig.sorts.items()
                if s.lexicon and not s.fixed and not self.lexicons.get(n)]
        if sig.prop_atoms and self.prop_lexicon is None:
            out.append(f"words for {PROP} atoms")
        return out
