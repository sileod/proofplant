"""Signatures: what a pack's formulas are made of, declared once and used everywhere.

A signature lists sorts (kinds of things: people, colours, predicates) and symbols (atomic sentence
forms over them, e.g. "x's house is v"). From it the engine derives, with no pack code:
  - unification and equality modulo symmetric/unordered arguments (`unordered`)
  - which metavariables stand for whole formulas, and what a free formula slot becomes (`leaf`)
  - the sort of every constant in an instance (`infer`), for lexicons, z3 and checks
  - the z3 semantics (oracle.py) and the English realization (realize.py)
  - a check of every rule against the symbols it uses (`check_rule`)

Interpreted symbols (`Symbol.holds`) are theory relations computed on demand: arithmetic or order over a
closed sort, written in rules like any symbol ("(plus A D C)") but never stated or stored as facts.

Connectives (not, and, or, ->) are built in: formulas are atoms (propositional constants), symbol
applications, or connectives over formulas. Rules are written in a small prefix DSL (`rule`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Optional, Union

from .calculus import Rule
from .terms import is_var, variables

PROP = "Prop"
CLASSIC = ("not", "and", "or", "->")  # every signature's default connectives
CONNECTIVES = {"not": 1, "and": 2, "or": 2, "->": 2, "<->": 2, "xor": 2}  # "<->", "xor": opt-in per signature



def validate_term(sig, term, sort=PROP, atoms=frozenset()):
    """Raise ValueError unless `term` is a well-sorted formula of the signature: the pack's own connectives,
    declared symbols and arities, names of a closed sort among its constants, and no excluded argument
    (Signature.allowed). An out-of-world name in a closed sort would make the solver context inconsistent and
    the query vacuously entailed. `atoms`: bare propositional atoms
    accepted in a signature that does not admit bare atoms (those a calculus's own rules state)."""
    _check_term(sig, term, sort, atoms)
    if sort == PROP and not sig.allowed(term):
        raise ValueError(f"{term!r} uses an excluded argument")


def _check_term(sig, term, sort, atoms=frozenset()):
    if isinstance(term, str) and term:
        if sort == PROP and not is_var(term) and not sig.prop_atoms and term not in atoms:
            raise ValueError(f"{term!r} is not a formula of this logic")
        fixed = getattr(sig.sorts.get(sort), "fixed", ())
        if fixed and not is_var(term) and term not in dict(fixed):
            raise ValueError(f"{term!r} is not a {sort} of this logic")
        return
    if sort != PROP:
        sym = sig.symbols.get(term[0]) if isinstance(term, tuple) and term else None
        if sym is None or sym.ret != sort:
            raise ValueError(f"expected a {sort} name or term, got {term!r}")
        if len(term) - 1 != len(sym.args):
            raise ValueError(f"{term[0]} takes {len(sym.args)} argument(s), got {len(term) - 1}")
        for arg, arg_sort in zip(term[1:], sym.args):
            _check_term(sig, arg, arg_sort, atoms)
        return
    if not isinstance(term, tuple) or not term or not isinstance(term[0], str):
        raise ValueError(f"expected a formula, got {term!r}")
    head, *args = term
    if head in CONNECTIVES:
        if head not in sig.connectives:
            raise ValueError(f"connective {head!r} is not part of this logic")
        sorts = (PROP,) * CONNECTIVES[head]
    elif head in sig.symbols:
        if sig.symbols[head].ret != PROP:
            raise ValueError(f"{head} builds a {sig.symbols[head].ret} term, not a formula")
        sorts = sig.symbols[head].args
    else:
        raise ValueError(f"unknown symbol {head!r}")
    if len(args) != len(sorts):
        raise ValueError(f"{head} takes {len(sorts)} argument(s), got {len(args)}")
    for arg, arg_sort in zip(args, sorts):
        _check_term(sig, arg, arg_sort, atoms)

@dataclass(frozen=True)
class Sort:
    name: str
    lexicon: Union[tuple, Callable] = ()  # words for constants, or rng, n -> n distinct phrases
    kind: str = "entity"                  # entity | predicate (unary, over `over`) | relation (over `over`, str or tuple)
    over: Optional[Union[str, tuple]] = None
    distinct: bool = True                 # unique names: distinct constants denote distinct objects
    fixed: tuple = ()                     # (constant, phrase) pairs: a closed sort whose constants have fixed
                                          # meanings (houses, values of a puzzle); construction binds to them
    interchangeable: tuple = ()          # constants of this closed sort the pack's theory treats alike: any
                                          # permutation of them maps the theory to itself, so `pool.world_key`
                                          # renames them among themselves


@dataclass(frozen=True)
class Symbol:
    name: str
    args: tuple                     # argument sorts; PROP for formula arguments
    templates: tuple = ()           # realizations: "{0}'s house is {1}"; "{0:a}" adds an article, "{0:s}" a plural
    negated: tuple = ()             # realizations of its negation (default: "it is not the case that")
    z3: Optional[Callable] = None   # (model, *translated args) -> z3 Bool; with Signature.world, PROP args
                                    # are world -> z3 Bool functions and the current world comes last
    unordered: tuple = ()           # groups of argument indices whose order is irrelevant
    leaf: bool = True               # may fill an unconstrained formula slot in construction
    holds: Optional[Callable] = None  # interpreted: (*constants) -> bool. Over closed sorts its true
                                      # instances are theory facts computed when a rule needs them (never
                                      # premises, never derived); over an open entity sort it is decided
                                      # for bound arguments only. `z3` must agree, which check.py verifies
    stated: bool = True             # may appear in a premise (False: derived only, e.g. a relation the rules
                                    # define; construction then never states it, so a passage gives base facts)
    distinct_args: tuple = ()       # groups of argument indices that never repeat a value in a generated formula
                                    # (`Signature.degenerate`): a generation policy, opt-in, not well-formedness;
                                    # parent(a, a) or "inter(A, A)" are rejected by construction, while
                                    # certification, replay and importers still accept them
    excluded: tuple = ()            # (argument index, constant) pairs that argument never takes in a
                                    # generated formula: "put into no box" is expressible, but nobody writes it
    ret: str = PROP                 # what an application denotes: PROP for a statement; an entity, predicate or
                                    # relation sort for a term constructor ("inter C D" is a Class), whose z3
                                    # returns a term of that sort (a callable for predicate and relation sorts)
                                    # and whose templates render a phrase filling the enclosing slot


@dataclass
class Signature:
    sorts: dict = field(default_factory=dict)    # name -> Sort
    symbols: dict = field(default_factory=dict)  # name -> Symbol
    connectives: tuple = CLASSIC
    prop_atoms: Optional[bool] = None            # bare propositional atoms are formulas of this logic;
                                                 # None infers (not symbols or prop_lexicon is not None)
    prop_lexicon: Optional[Callable] = None      # rng, n -> phrases for propositional atoms
    axioms: tuple = ()                           # theory axioms, model -> z3 formula (see oracle.reflexive)
    world: Optional[str] = None                  # entity sort that formulas are true *at* (nested modalities)
    nesting: int = 2                             # how deep leaf symbols over formulas nest in a free slot
    term_nesting: int = 2                        # how deep term constructors (Symbol.ret) may nest in a generated
                                                 # formula; no effect on a signature without term constructors
    negated_leaves: float = 0.0                  # opt-in: chance a free formula slot is filled with the negation
                                                 # of a leaf (needs "not" among the connectives); 0 keeps the
                                                 # default positive leaves and the random stream unchanged
    background: tuple = ()                       # ground theory facts (e.g. house order): every closure has
                                                 # them; never an instance premise, never rendered
    theory: tuple = ()                           # English sentences stating `axioms` and `background`, rendered
                                                 # before every premise list: a label must not rest on unstated theory
    solved_grounding: bool = False               # bind closed-sort metavariables so a proof's nodes are jointly
                                                 # satisfiable (z3), not at random. For functional symbols (one
                                                 # score per person), where leaves constrain each other through
                                                 # paths the proof does not use

    @property
    def background_heads(self) -> frozenset:
        """Heads of theory facts: listed `background` facts and interpreted symbols."""
        return frozenset(f[0] for f in self.background) | frozenset(self.interpreted)

    @property
    def interpreted(self) -> dict:
        return {n: s for n, s in self.symbols.items() if s.holds is not None}

    def check_rule(self, rule) -> None:
        """Raises ValueError on a rule that cannot mean what it says: an unknown symbol, a wrong number of
        arguments, a formula where a constant belongs, a metavariable used at two sorts, a conclusion
        variable no premise binds (such a rule never fires), or an interpreted symbol concluded or left
        with a variable that only it binds (its facts are computed, and only over the instance's constants)."""
        where, sorts = f"rule {rule.name}", {}

        def walk(f, want):
            if is_var(f):
                if sorts.setdefault(f, want) != want:
                    raise ValueError(f"{where}: {f[1:]} is used as {sorts[f]} and as {want}")
                return
            if not isinstance(f, tuple):
                return
            ret = self.symbols[f[0]].ret if f[0] in self.symbols else PROP
            if want != ret:
                what = "a formula" if ret == PROP else f"a {ret} term"
                raise ValueError(f"{where}: {what} ({f[0]} ...) where a {want} belongs")
            if f[0] in self.connectives:
                args = (PROP,) * CONNECTIVES[f[0]]
            elif f[0] in self.symbols:
                args = self.symbols[f[0]].args
            else:
                raise ValueError(f"{where}: unknown symbol {f[0]!r}")
            if len(f) - 1 != len(args):
                raise ValueError(f"{where}: {f[0]} takes {len(args)} arguments, not {len(f) - 1}")
            for x, s in zip(f[1:], args):
                walk(x, s)

        for f in (*rule.premises, rule.conclusion):
            walk(f, PROP)
        named = {c for s in self.sorts.values() for c, _ in s.fixed} | {
            x for f in self.background for x in (f[1:] if isinstance(f, tuple) else ())}
        if shadow := {v[1:] for f in (*rule.premises, rule.conclusion) for v in variables(f)} & named:
            raise ValueError(f"{where}: {', '.join(sorted(shadow))} is read as a metavariable but names a constant "
                             f"of the signature; quote it ('{min(shadow)}') in rule text")
        head = lambda f: f[0] if isinstance(f, tuple) else None
        used = set().union(set(), *map(variables, rule.premises))
        bound = set().union(set(), *(variables(p) for p in rule.premises if head(p) not in self.interpreted))
        if free := variables(rule.conclusion) - used:
            raise ValueError(f"{where}: {', '.join(sorted(v[1:] for v in free))} in the conclusion but no premise")
        if head(rule.conclusion) in self.interpreted:
            raise ValueError(f"{where}: concludes the interpreted symbol {head(rule.conclusion)}")
        if self.interpreted and any(is_var(p) for p in rule.premises):
            raise ValueError(f"{where}: a bare formula premise cannot range over computed theory facts")
        for p in rule.premises:
            if head(p) in self.interpreted and (only := variables(p) - bound - variables(rule.conclusion)):
                raise ValueError(f"{where}: {', '.join(sorted(v[1:] for v in only))} bound only by interpreted {p[0]}")
            if head(p) in self.interpreted and any(not getattr(self.sorts.get(a), "fixed", ()) for a in
                                                   self.symbols[p[0]].args) and (only := variables(p) - bound):
                raise ValueError(f"{where}: {', '.join(sorted(v[1:] for v in only))} over an open sort, bound "
                                 f"only by interpreted {p[0]}")

    def check_interpreted(self) -> None:
        """Interpreted symbols range over closed or open entity sorts (never formulas) and have z3 semantics."""
        for name, sym in self.interpreted.items():
            open_ = [a for a in sym.args if a == PROP or a not in self.sorts]
            if open_ or sym.z3 is None or sym.unordered:
                raise ValueError(f"interpreted symbol {name} needs closed argument sorts, z3 semantics and "
                                 f"ordered arguments")

    def banned(self, formulas) -> dict:
        """Metavariable -> constants it may not be bound to, from the `excluded` argument positions it fills."""
        out = {}

        def walk(f):
            if not isinstance(f, tuple) or not f:
                return
            sym = self.symbols.get(f[0])
            for i, c in (sym.excluded if sym else ()):
                if i + 1 < len(f) and is_var(f[i + 1]):
                    out.setdefault(f[i + 1], set()).add(c)
            for x in f[1:]:
                walk(x)
        for f in formulas:
            walk(f)
        return out

    def allowed(self, f) -> bool:
        """No symbol in f has an excluded constant at an excluded argument position."""
        if not isinstance(f, tuple) or not f:
            return True
        sym = self.symbols.get(f[0])
        if sym and any(i + 1 < len(f) and f[i + 1] == c for i, c in sym.excluded):
            return False
        return all(self.allowed(x) for x in f[1:])

    def __post_init__(self):
        # connective names are read as connectives everywhere (infer, oracle, realizer, queries), declared or
        # not; a symbol of the same name would be silently reinterpreted
        clash = sorted(set(self.symbols) & set(CONNECTIVES))
        if clash:
            raise ValueError(f"symbol names {clash} are reserved for connectives")
        unknown = sorted(set(self.connectives) - set(CONNECTIVES))
        if unknown:
            raise ValueError(f"unknown connectives {unknown}")
        for srt in self.sorts.values():
            if strangers := sorted(set(srt.interchangeable) - {c for c, _ in srt.fixed}):
                raise ValueError(f"sort {srt.name}: interchangeable constants {strangers} are not fixed "
                                 f"constants of the sort")
        if self.prop_atoms is None:
            self.prop_atoms = not self.symbols or self.prop_lexicon is not None
        elif not self.prop_atoms and not self.symbols:
            raise ValueError("a signature with no symbols must admit propositional atoms")

    @classmethod
    def of(cls, sorts=(), symbols=(), **kw):
        return cls({s.name: s for s in sorts}, {s.name: s for s in symbols}, **kw)

    @property
    def unordered(self) -> dict:
        """head -> groups of tuple positions (1-based), for terms.unifiers / terms.canonical. The operands of "and"
        and "or" are one group: a rule written for the left operand ("(and A B) |- A", "(or A B), not A |- B")
        then applies to the right one too, so the calculus agrees with the solver on both."""
        groups = {n: tuple(tuple(i + 1 for i in g) for g in s.unordered) for n, s in self.symbols.items() if s.unordered}
        return {**groups, **{c: ((1, 2),) for c in ("and", "or") if c in self.connectives}}

    @property
    def distinct_args(self) -> dict:
        """head -> groups of tuple positions (1-based) that `degenerate` checks (from Symbol.distinct_args)."""
        return {n: tuple(tuple(i + 1 for i in g) for g in s.distinct_args)
                for n, s in self.symbols.items() if s.distinct_args}

    def degenerate(self, f) -> bool:
        """True when f repeats an operand of a binary connective or a value inside a declared distinct_args group
        (`degenerate`). A generation policy: never used to reject a formula in certification or replay."""
        return degenerate(f, self.distinct_args)

    def formula_vars(self, f) -> set:
        """Metavariables standing for whole formulas in f."""
        if is_var(f):
            return {f}
        if not isinstance(f, tuple):
            return set()
        if f[0] in CONNECTIVES:
            return set().union(*(self.formula_vars(x) for x in f[1:]))
        sym = self.symbols.get(f[0])
        return set().union(*(self.formula_vars(x) for x, s in zip(f[1:], sym.args) if s == PROP)) if sym else set()

    def statable(self, f) -> bool:
        """Whether f may be a premise: every atomic statement reached through connectives uses a symbol with
        `stated` (propositional atoms and unknown heads count as stated)."""
        if isinstance(f, tuple) and f[0] in self.connectives:
            return all(self.statable(x) for x in f[1:])
        sym = self.symbols.get(f[0]) if isinstance(f, tuple) else None
        return sym is None or sym.stated

    def leaf(self, fresh, rng, depth: Optional[int] = None):
        """What a free formula slot becomes: a random leaf symbol over fresh constants, or (with no
        leaf symbols) a fresh propositional atom (None). Leaf symbols over formulas (modalities) nest up
        to `depth` (default `nesting`), and alternate with plain atoms when the signature admits
        propositional atoms. With `negated_leaves` > 0, that share of slots gets ("not", leaf) instead
        (a plain atom becomes ("not", fresh metavariable), grounded to a fresh atom)."""
        depth = self.nesting if depth is None else depth
        if self.negated_leaves and "not" in self.connectives and rng.random() < self.negated_leaves:
            return ("not", self._positive_leaf(fresh, rng, depth) or fresh.var())
        return self._positive_leaf(fresh, rng, depth)

    def _positive_leaf(self, fresh, rng, depth):
        leaves = [s for s in self.symbols.values()
                  if s.leaf and s.stated and s.ret == PROP and (depth > 0 or PROP not in s.args)]
        if not leaves or (self.prop_atoms and rng.random() < 1 / (len(leaves) + 1)):
            return None
        s = rng.choice(leaves)
        return (s.name, *((self.leaf(fresh, rng, depth - 1) or fresh.var()) if a == PROP else fresh.var()
                          for a in s.args))

    def infer(self, formulas) -> dict:
        """Constant -> sort, by position; propositional atoms get PROP. Raises on a sort clash."""
        out = {}

        def put(c, sort):
            if out.setdefault(c, sort) != sort:
                raise ValueError(f"{c!r} used as {out[c]} and {sort}")

        def walk(f):
            if isinstance(f, str):
                put(f, PROP)
            elif f[0] in CONNECTIVES:
                for x in f[1:]:
                    walk(x)
            else:
                sym = self.symbols[f[0]]
                if sym.ret != PROP:
                    raise ValueError(f"{f[0]} builds a {sym.ret} term, used as a formula: {f!r}")
                if len(f) - 1 != len(sym.args):
                    raise ValueError(f"{f[0]} takes {len(sym.args)} arguments: {f!r}")
                for x, s in zip(f[1:], sym.args):
                    walk(x) if s == PROP else term(x, s)

        def term(x, sort):
            if not isinstance(x, tuple):
                return put(x, sort)
            sym = self.symbols[x[0]]
            if sym.ret != sort:
                raise ValueError(f"{x[0]} builds a {sym.ret}, used as {sort}: {x!r}")
            if len(x) - 1 != len(sym.args):
                raise ValueError(f"{x[0]} takes {len(sym.args)} arguments: {x!r}")
            for y, s in zip(x[1:], sym.args):
                walk(y) if s == PROP else term(y, s)
        for f in formulas:
            walk(f)
        return out

    def term_depth(self, f) -> int:
        """Deepest nesting of term constructors (Symbol.ret != PROP) in f."""
        if not isinstance(f, tuple):
            return 0
        sym = self.symbols.get(f[0])
        inner = max((self.term_depth(x) for x in f[1:]), default=0)
        return inner + 1 if sym is not None and sym.ret != PROP else inner

    @property
    def has_terms(self) -> bool:
        return any(s.ret != PROP for s in self.symbols.values())


def inequality(sort: str, name: str = "differ", template: str = "{0} and {1} are different") -> Symbol:
    """C != D between named constants of `sort`, usable in rule premises ("sibling X Y |- ..., (differ X Y)").
    Under unique names (Sort.distinct, the default) it is decided by comparing names: an interpreted symbol,
    computed once a rule binds both arguments, never stated as a premise. Open sorts work, since nothing is
    enumerated; z3 reads it as `a != b`, which `construct.check` verifies against the computed relation."""
    return Symbol(name, (sort, sort), (template,), z3=lambda m, a, b: a != b, leaf=False,
                  holds=lambda a, b: a != b, distinct_args=((0, 1),))


def _flat(op, f) -> list:
    return [y for x in f[1:] for y in (_flat(op, x) if isinstance(x, tuple) and x[0] == op else [x])]


def degenerate(f, distinct_args=None) -> bool:
    """Two equal operands somewhere in f: of a binary connective (`A or A`, `A -> A`, or a repeat inside a nested
    conjunction or disjunction, `A or (B or A)`, rendered as one list), or inside one `distinct_args` group
    (head -> 1-based positions, `Signature.distinct_args`): `parent(a, a)`, `inter(A, A)`. Fresh metavariables
    never build one; a lemma or premise link, a goal variant or a sampled observable can. Repeats outside a
    declared group (`chain(R, R, T)`, `no(A, A)`, `access(w, w)`) are meaningful and stay."""
    if not isinstance(f, tuple):
        return False
    if CONNECTIVES.get(f[0]) == 2 and len(f) == 3:
        ops = _flat(f[0], f) if f[0] in ("and", "or") else list(f[1:])
        if len(set(ops)) < len(ops):
            return True
    for group in (distinct_args or {}).get(f[0], ()):
        vals = [f[i] for i in group if i < len(f)]
        if len(set(vals)) < len(vals):
            return True
    return any(degenerate(x, distinct_args) for x in f[1:])


def negate(f):
    """Negation without stacking: the negation of not-x is x."""
    return f[1] if isinstance(f, tuple) and f[0] == "not" else ("not", f)


# --- rule DSL -----------------------------------------------------------------------------------------
# Prefix notation: "(eq X V), (ne X Y) |- not (eq Y V)". Capitalised words are metavariables; a quoted word
# ('A') is the constant A, so a capitalised name can still be stated; a parenthesised group or a
# comma-separated item is a head followed by its arguments. `unparse` writes a formula back (quoting as needed):
# parse(unparse(f)) == f. A rule over formulas already built can skip text: Rule(name, premises, conclusion).

TOKEN = re.compile(r"\s*(\(|\)|,|\|-|[^\s(),]+)")
WORD = re.compile(r"[^\s(),']+")


def _tokens(text):
    pos, out = 0, []
    text = text.strip()
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m:
            raise ValueError(f"cannot read {text[pos:]!r}")
        out.append(m.group(1))
        pos = m.end()
    return out


def _word(tok):
    if len(tok) > 1 and tok[0] == tok[-1] == "'":
        return tok[1:-1]
    return f"?{tok}" if tok[0].isupper() else tok


def unparse(f) -> str:
    """The DSL text of a formula: metavariables bare, constants that would read as metavariables quoted."""
    if isinstance(f, tuple):
        return "(" + " ".join(map(unparse, f)) + ")"
    name = f[1:] if is_var(f) else f
    if not WORD.fullmatch(name) or name == "|-" or is_var(f) and not name[0].isupper():
        raise ValueError(f"{f!r} has no DSL spelling")
    return name if is_var(f) or not name[0].isupper() else f"'{name}'"


def _seq(toks, i, stop):
    items = []
    while i < len(toks) and toks[i] not in stop:
        if toks[i] == "(":
            x, i = _seq(toks, i + 1, (")",))
            if i == len(toks):
                raise ValueError("missing closing parenthesis")
            i += 1
        elif toks[i] in (")", ",", "|-"):
            raise ValueError(f"unexpected delimiter {toks[i]!r}")
        else:
            x, i = _word(toks[i]), i + 1
        items.append(x)
    if not items:
        raise ValueError(f"empty expression in {' '.join(toks)!r}")
    return (items[0] if len(items) == 1 else tuple(items)), i


def parse(text):
    """One formula in the DSL."""
    toks = _tokens(text)
    f, i = _seq(toks, 0, ())
    return f


def rule(name: str, text: str, kind: Optional[str] = None) -> Rule:
    """A rule from 'premise, premise |- conclusion'."""
    toks = _tokens(text)
    if "|-" not in toks:
        raise ValueError(f"rule {name}: missing |- in {text!r}")
    premises, i = [], 0
    while toks[i] != "|-":
        f, i = _seq(toks, i, (",", "|-"))
        premises.append(f)
        if toks[i] == ",":
            i += 1
    conclusion, _ = _seq(toks, i + 1, ())
    return Rule(name, tuple(premises), conclusion, kind=kind)
