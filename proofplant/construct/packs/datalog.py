"""Packs from Datalog programs: each Horn clause with a body is both a rule of the calculus and an
axiom of the semantics.

  from proofplant.construct.packs.datalog import from_datalog
  pack = from_datalog("kinship", KINSHIP, templates={"parent": "{0} is a parent of {1}", ...})

Clauses are `head(X, Y) :- body(X, Z), body2(Z, Y).` with capitalised variables. Predicates are
relations over one entity sort. Premises are ground atoms; a hypothesis is an atom or its negation, so
a negated derivable atom is a contradiction and anything else is neutral (open world: not derivable
means unknown). State ground facts as instance premises. Clauses may refer to named entity constants.
"""
from __future__ import annotations

import re

import z3

from ..calculus import Rule
from ..pack import declare
from ..realize import Realizer, classical_surface
from ..signature import CONNECTIVES, PROP, Signature, Sort, Symbol, inequality, rule

NAMES = ["Ada", "Ben", "Cleo", "Dov", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jade", "Kai", "Lior", "Mia", "Noor",
         "Otto", "Pia", "Quil", "Ravi", "Suki", "Tom", "Uma", "Vic", "Wim", "Xia", "Yan", "Zoe"]
IDENT = r"[A-Za-z_]\w*"
ATOM = re.compile(rf"([a-z]\w*)\s*\(\s*({IDENT}(?:\s*,\s*{IDENT})*)\s*\)")
NEQ = re.compile(rf"({IDENT})\s*(?:!=|\\=)\s*({IDENT})")  # X != Y, or Prolog's X \= Y
DIFFER = "differ"  # X != Y in a clause body: a computed theory relation, decided once X and Y are bound


def _literals(text, clause):
    """Split at top-level commas; every literal must be a whole atom or inequality (rejects malformed tokens
    like `p(X+1)`, `p(X) q(X)` and empty literals)."""
    parts, depth, cur = [], 0, ""
    for ch in text:
        depth += (ch == "(") - (ch == ")")
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    out = []
    for part in map(str.strip, parts):
        if m := ATOM.fullmatch(part):
            if m.group(1) == DIFFER:
                raise ValueError(f"predicate name {DIFFER!r} is reserved (write X != Y) in {clause}")
            if m.group(1) in CONNECTIVES:  # the rule compiler would read `not(Y)` as negation, the axioms as a relation
                raise ValueError(f"predicate name {m.group(1)!r} is a connective in {clause}")
            out.append((m.group(1), tuple(x.strip() for x in m.group(2).split(","))))
        elif m := NEQ.fullmatch(part):
            out.append((DIFFER, (m.group(1), m.group(2))))
        else:
            raise ValueError(f"unsupported body syntax {part!r} in {clause}: only atoms p(X, Y) and X != Y")
    for _, args in out:
        if any(a.startswith("_") for a in args):  # Prolog reads _ as a fresh variable; constants here would be wrong
            raise ValueError(f"anonymous variables (_) are not supported, name the variable in {clause}")
    return out


def parse(text) -> list:
    """[(head, [body atoms])] with each atom (predicate, args); `%` starts a comment; `X != Y` in a body
    becomes the atom differ(X, Y); a clause ":- body." is an integrity constraint, returned with head None.
    Negation, arithmetic and anything else is refused."""
    clauses = [c.partition(":-") for c in re.sub(r"%.*", "", text).split(".") if c.strip()]
    out = []
    for head, sep, body in clauses:
        clause = f"{head.strip()} :- {body.strip()}" if sep else head.strip()
        if sep and not head.strip():  # ":- body." is an integrity constraint: the body never holds
            out.append((None, _literals(body, clause)))
            continue
        (h, *rest) = _literals(head, clause)
        if rest or h[0] == DIFFER:
            raise ValueError(f"the head must be one atom in {clause}")
        out.append((h, _literals(body, clause) if sep else []))
    return out


def _clause_text(head, body, template, constants):
    """A clause as an English rule over its variables: "For any X, Y and Z: if ..., then ..."."""
    def fill(p, args):
        words = [constants.get(a, a) for a in args]
        return re.sub(r"\{(\d+)(?::\w+)?\}", lambda m: words[int(m.group(1))], template(p))
    listed = lambda xs, sep: xs[0] if len(xs) == 1 else sep.join(xs[:-1]) + (sep.rstrip() if len(xs) > 2 else "") + " and " + xs[-1]
    names = sorted({a for _, args in [head, *body] for a in args if a not in constants})
    concl = fill(*head)
    sentence = f"if {listed([fill(*b) for b in body], ', ')}, then {concl}" if body else concl
    return f"For any {listed(names, ', ')}: {sentence}." if names else sentence[0].upper() + sentence[1:] + "."


PROPERTIES = ("symmetric", "transitive", "functional", "asymmetric", "irreflexive")  # of one binary predicate
RULED = ("symmetric", "transitive", "asymmetric", "inverse", "disjoint", "tollens", "contrapositive")  # kinds that can give rules


def _tmpls(val, label: str) -> tuple:
    ts = (val,) if isinstance(val, str) else tuple(val) if isinstance(val, (tuple, list)) else ()
    if not ts or not all(isinstance(t, str) for t in ts):
        raise ValueError(f"{label} must be a template string or non-empty sequence of strings, got {val!r}")
    return ts


def _atoms_of(h, body):
    """The head atom of a clause (constraints have none) followed by its body atoms."""
    return ([h] if h is not None else []) + body


def _rel(m, p, types):
    """The predicate as a z3 relation over its argument sorts, valued in PROP."""
    return m.fn(p, *types[p], PROP)


def _program(text, types):
    """The parsed program with each predicate's arity and each constant capitalized; bodyless clauses,
    mixed arities and a `differ` predicate (or a `differ` entry in `types`) are refused."""
    parsed = parse(text)
    clauses = [(h, b) for h, b in parsed if h is not None]
    constraints = [b for h, b in parsed if h is None]
    arity, constants = {}, {}
    for h, body in parsed:
        if h is not None and not body:  # a universal fact would be an axiom with no calculus counterpart
            raise ValueError(f"bodyless clause {h[0]}: state facts as instance premises")
        for p, args in _atoms_of(h, body):
            constants.update((a, a[:1].upper() + a[1:]) for a in args if not a[:1].isupper())
            if arity.setdefault(p, len(args)) != len(args):
                raise ValueError(f"{p} used with arities {arity[p]} and {len(args)}")
    if any(p == DIFFER for b in constraints for p, _ in b):
        raise ValueError("X != Y in an integrity constraint is not supported")
    arity.pop(DIFFER, None)
    if types and DIFFER in types:
        raise ValueError(f"{DIFFER!r} is reserved for X != Y")
    for p, ts in (types or {}).items():
        if arity.setdefault(p, len(ts)) != len(ts):
            raise ValueError(f"{p} has arity {arity[p]} but types {tuple(ts)}")
    return parsed, clauses, constraints, arity, constants


def _declarations(arity, clauses, properties, asymmetric, irreflexive, inverse, disjoint, rules, stated):
    """The properties table (`asymmetric` and `irreflexive` folded in) and the stated predicate set,
    checked against the program's binary predicates and the known kinds."""
    props = {p: tuple(ks) for p, ks in (properties or {}).items()}
    for p in asymmetric:
        props[p] = (*props.get(p, ()), "asymmetric")
    for p in irreflexive:
        props[p] = (*props.get(p, ()), "irreflexive")
    for pair in (*inverse, *disjoint):
        if len(pair) != 2 or pair[0] == pair[1]:
            raise ValueError(f"inverse and disjoint take pairs of two predicates, got {pair!r}")
    for p in (*props, *(p for pair in (*inverse, *disjoint) for p in pair)):
        if arity.get(p) != 2:
            raise ValueError(f"{p!r} must be a binary predicate of the program or of types")
    for p, ks in props.items():
        if bad := set(ks) - set(PROPERTIES):
            raise ValueError(f"unknown properties {sorted(bad)} for {p!r}; known: {', '.join(PROPERTIES)}")
    if bad := set(rules) - set(RULED):
        raise ValueError(f"rules for unknown kinds {sorted(bad)}; known: {', '.join(RULED)}")
    if stated == "base":
        stated = set(arity) - {h[0] for h, _ in clauses}
    if stated is not None and not set(stated) <= set(arity):
        raise ValueError(f"stated predicates {sorted(set(stated) - set(arity))} are not in the program")
    return props, stated


def _typed_sorts(arity, types, sorts, props, inverse, disjoint):
    """The sort table, the default sort and each predicate's argument sorts, refusing built-in z3 sort
    names, lowercased collisions, undeclared sorts and the mismatches the declared properties expose."""
    sorts = {t: tuple(lex) for t, lex in sorts.items()} if sorts else {"Entity": tuple(NAMES)}
    default_sort = next(iter(sorts))
    if bad := set(sorts) & {"Int", "Bool", PROP}:
        raise ValueError(f"sort names {sorted(bad)} are built-in z3 sorts")
    if len({t.lower() for t in sorts}) < len(sorts):
        raise ValueError(f"sort names {sorted(sorts)} collide once lowercased (inequality symbol names)")
    types = {p: tuple((types or {}).get(p) or (default_sort,) * k) for p, k in arity.items()}
    for p, ts in types.items():
        if bad := set(ts) - set(sorts):
            raise ValueError(f"{p} uses undeclared sorts {sorted(bad)}")
    for p, ks in props.items():
        if set(ks) - {"functional"} and types[p][0] != types[p][1]:
            raise ValueError(f"{', '.join(ks)} {p!r} needs both arguments of one sort, has {types[p]}")
    for p, q in inverse:
        if types[p] != types[q][::-1]:
            raise ValueError(f"inverse {p!r} {types[p]} and {q!r} {types[q]}: argument sorts must be swapped")
    for p, q in disjoint:
        if types[p] != types[q]:
            raise ValueError(f"disjoint {p!r} {types[p]} and {q!r} {types[q]}: argument sorts must agree")
    return sorts, types, default_sort


def _clause_sorts(atoms, types, constants, const_sort, inequalities=True):
    """Each variable's and constant's sort, read off argument positions."""
    out = {}
    for p, args in atoms:
        for a, t in zip(args, types.get(p, ())):
            if out.setdefault(a, t) != t:
                raise ValueError(f"{a} is used as {out[a]} and as {t} in {atoms}")
    for p, args in atoms:  # X != c types a constant c from X (only constants: a variable must be bound)
        if p == DIFFER:
            for a, b in (args, args[::-1]):
                if a in out and b not in out and b in constants and (not inequalities or b not in const_sort):
                    out[b] = out[a]
    if not inequalities:
        return out
    out.update((a, const_sort[a]) for p, args in atoms if p == DIFFER for a in args
               if a in const_sort and a not in out)
    for p, args in atoms:
        if p == DIFFER and (missing := [a for a in args if a not in out]):
            raise ValueError(f"{', '.join(missing)} in X != Y is not an argument of any atom in {atoms}")
        if p == DIFFER and out[args[0]] != out[args[1]]:
            raise ValueError(f"X != Y compares {out[args[0]]} with {out[args[1]]} in {atoms}")
    return out


def _inferred_sorts(parsed, clauses, arity, types, constants, sorts, default_sort):
    """Each constant's sort, the sorts X != Y compares, the per-sort inequality symbol names, and the
    clauses with their `differ` atoms renamed to those symbols."""
    const_sort = {}  # a constant's sort is program-wide: X != c may compare with a c typed in another clause
    for h, body in parsed:
        for a, t in _clause_sorts(_atoms_of(h, body), types, constants, const_sort, inequalities=False).items():
            if a in constants and const_sort.setdefault(a, t) != t:
                raise ValueError(f"constant {a} has sorts {const_sort[a]} and {t}")
    differ_sorts = set()
    for h, body in parsed:
        vs = _clause_sorts(_atoms_of(h, body), types, constants, const_sort)
        differ_sorts |= {vs[args[0]] for p, args in body if p == DIFFER}
    neq = lambda t: DIFFER if t == default_sort else f"{DIFFER}_{t.lower()}"
    if bad := set(arity) & {neq(t) for t in sorts}:
        raise ValueError(f"predicates {sorted(bad)} take the name of a generated inequality symbol")
    # the text and the rules name each sort's inequality symbol; the axioms read X != Y directly
    shown = [(h, [(neq(_clause_sorts(_atoms_of(h, body), types, constants, const_sort)[a[0]]), a) if p == DIFFER else (p, a)
                  for p, a in body]) for h, body in clauses]
    return const_sort, [t for t in sorts if t in differ_sorts], neq, shown


def _axiom(h, body, types, constants, const_sort):
    """A clause as a closed z3 axiom over the pack's relations, its variables quantified; a None head
    is an integrity constraint, concluded false."""
    def build(m):
        env, vs = {}, _clause_sorts(_atoms_of(h, body), types, constants, const_sort)
        term = lambda x: m.terms[x] if x in constants else env.setdefault(x, m.var(vs[x]))
        app = lambda p, args: term(args[0]) != term(args[1]) if p == DIFFER else _rel(m, p, types)(*map(term, args))
        concl = app(*h) if h is not None else z3.BoolVal(False)
        prem = [app(*b) for b in body]
        if not env:  # a ground rule has no quantifier
            return z3.Implies(z3.And(prem), concl)
        return z3.ForAll(list(env.values()), z3.Implies(z3.And(prem), concl) if prem else concl)
    build.declares = {a: const_sort[a] for _, args in _atoms_of(h, body) for a in args if a in constants}
    return build


def _binary(p, f, q=None, *, types):
    """An axiom over x, y (and z) of a binary predicate's argument sorts."""
    def build(m):
        s0, s1 = (m.sort(t) for t in types[p])
        return f(_rel(m, p, types), _rel(m, q, types) if q else None,
                 z3.Const("_x", s0), z3.Const("_y", s1), z3.Const("_z", s1))
    return build


_SHAPES = {
    "asymmetric": lambda r, _, x, y, z: z3.ForAll([x, y], z3.Implies(r(x, y), z3.Not(r(y, x)))),
    "irreflexive": lambda r, _, x, y, z: z3.ForAll([x], z3.Not(r(x, x))),
    "symmetric": lambda r, _, x, y, z: z3.ForAll([x, y], z3.Implies(r(x, y), r(y, x))),
    "transitive": lambda r, _, x, y, z: z3.ForAll([x, y, z], z3.Implies(z3.And(r(x, y), r(y, z)), r(x, z))),
    "functional": lambda r, _, x, y, z: z3.ForAll([x, y, z], z3.Implies(z3.And(r(x, y), r(x, z)), y == z)),
    "inverse": lambda r, s, x, y, z: z3.ForAll([x, y], r(x, y) == s(y, x)),
    "disjoint": lambda r, s, x, y, z: z3.ForAll([x, y], z3.Not(z3.And(r(x, y), s(x, y)))),
}


def _symbols(templates, negated, arity, types, stated, distinct_args, differ_sorts, neq, noun):
    """The program's relations as Symbols, with default templates where none is given, the per-sort
    inequality symbols and only `stated` predicates usable in premises; the merged templates, the
    normalized negations and the default template come back for sentence rendering."""
    default = lambda p: ("{0} " + p.replace("_", " ") if arity[p] == 1 else
                         "{0} " + p.replace("_", " ") + " " + " and ".join(f"{{{i}}}" for i in range(1, arity[p])))
    templates = {**{neq(t): (f"{{0}} and {{1}} are different {noun(t)}",) for t in differ_sorts},
                 **{p: _tmpls(v, f"templates[{p!r}]") for p, v in templates.items()}}
    negated = {p: _tmpls(v, f"negated[{p!r}]") for p, v in negated.items()}
    symbols = [Symbol(p, types[p], templates.get(p) or (default(p),), negated.get(p, ()),
                      lambda m, *a, p=p: _rel(m, p, types)(*a), stated=stated is None or p in stated,
                      distinct_args=((0, 1),) if p in distinct_args else ())
               for p, k in sorted(arity.items())]
    symbols += [inequality(t, neq(t), templates[neq(t)][0]) for t in differ_sorts]
    return templates, negated, symbols, default


def _sentences(templates, negated, default, types, constants, asymmetric, noun):
    """The English theory sentence of each property kind, and of an integrity constraint's body."""
    tmpl = lambda p: templates[p][0] if p in templates else default(p)
    fill = lambda t, *a: re.sub(r"\{(\d+)(?::\w+)?\}", lambda mm: a[int(mm.group(1))], t)
    pos = lambda p, *a: fill(tmpl(p), *a)
    neg = lambda p, *a: fill(negated[p][0] if p in negated else "it is not the case that " + tmpl(p), *a)
    listed = lambda xs: xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + ("," if len(xs) > 2 else "") + " and " + xs[-1]
    sentences = {
        "asymmetric": lambda p: f"For any X and Y: if {pos(p, 'X', 'Y')}, then {neg(p, 'Y', 'X')}; " + (
            f"no one {pos(p, '', 'themselves').strip()}." if p in asymmetric and noun(types[p][0]) == "people"
            else f"so {neg(p, 'X', 'X')}."),
        "irreflexive": lambda p: f"For any X: {neg(p, 'X', 'X')}.",
        "symmetric": lambda p: f"For any X and Y: if {pos(p, 'X', 'Y')}, then {pos(p, 'Y', 'X')}.",
        "transitive": lambda p: f"For any X, Y, and Z: if {pos(p, 'X', 'Y')} and {pos(p, 'Y', 'Z')}, "
                                f"then {pos(p, 'X', 'Z')}.",
        "functional": lambda p: f"For any X, Y, and Z: if {pos(p, 'X', 'Y')} and {pos(p, 'X', 'Z')}, "
                                f"then Y and Z are the same.",
        "inverse": lambda p, q: f"For any X and Y: {pos(p, 'X', 'Y')} if and only if {pos(q, 'Y', 'X')}.",
        "disjoint": lambda p, q: f"For any X and Y: if {pos(p, 'X', 'Y')}, then {neg(q, 'X', 'Y')}.",
    }

    def constraint_text(body):
        lits = [pos(p, *(constants.get(a, a) for a in args)) for p, args in body]
        names = sorted({a for _, args in body for a in args if a not in constants})
        never = "these never both hold: " if len(lits) == 2 else "these never all hold: "
        return (f"For any {listed(names)}, " if names else "") + never + "; ".join(lits) + "."
    return sentences, constraint_text


def _property_kinds(props, inverse, disjoint):
    """(kind, predicates) pairs in the fixed axiom and sentence order: asymmetric, irreflexive
    (kinship's order), the other properties, then inverse and disjoint pairs."""
    by_kind = lambda k: [p for p, ks in props.items() if k in ks]
    extra = [(k, (p,)) for k in ("asymmetric", "irreflexive") for p in by_kind(k)]
    extra += [(k, (p,)) for p, ks in props.items() for k in ks if k not in ("asymmetric", "irreflexive")]
    extra += [("inverse", pq) for pq in inverse] + [("disjoint", pq) for pq in disjoint]
    return extra


def _calculus_rules(shown, rules, extra, asymmetric, extra_rules):
    """The calculus rules: the program's clauses, their contrapositives on request, the ruled property
    kinds and the caller's extra rules, with colliding generated names refused."""
    out = [rule(f"{h[0]}_{i}", ", ".join(f"({p} {' '.join(a)})" for p, a in body) + f" |- {h[0]} {' '.join(h[1])}",
                kind=h[0]) for i, (h, body) in enumerate(shown)]
    ruled = {
        "asymmetric": lambda p: [(f"{p}_asymmetric", f"({p} X Y) |- not ({p} Y X)")],
        "symmetric": lambda p: [(f"{p}_symmetric", f"({p} X Y) |- {p} Y X")],
        "transitive": lambda p: [(f"{p}_transitive", f"({p} X Y), ({p} Y Z) |- {p} X Z")],
        "tollens": lambda p: [(f"{p}_tollens_left", f"({p} X Y), not ({p} X Z) |- not ({p} Y Z)"),
                              (f"{p}_tollens_right", f"({p} Y Z), not ({p} X Z) |- not ({p} X Y)")],
        "inverse": lambda p, q: [(f"{p}_to_{q}", f"({p} X Y) |- {q} Y X"), (f"{q}_to_{p}", f"({q} X Y) |- {p} Y X")],
        "disjoint": lambda p, q: [(f"{p}_not_{q}", f"({p} X Y) |- not ({q} X Y)"),
                                  (f"{q}_not_{p}", f"({q} X Y) |- not ({p} X Y)")],
    }
    if "contrapositive" in rules:
        out += [rule(f"{h[0]}_{i}_contrapositive", f"not ({h[0]} {' '.join(h[1])}) |- not ({b[0][0]} {' '.join(b[0][1])})",
                     kind="contrapositive")
                for i, (h, b) in enumerate(shown) if len(b) == 1 and b[0][0] != DIFFER and set(b[0][1]) <= set(h[1])]
    for k, ps in extra:
        if k in rules or (k == "asymmetric" and ps[0] in asymmetric):
            out += [rule(n, s, kind=k) for n, s in ruled[k](*ps)]
        if k == "transitive" and "tollens" in rules:
            out += [rule(n, s, kind="tollens") for n, s in ruled["tollens"](*ps)]
    for er in extra_rules:
        if isinstance(er, Rule):
            out.append(er)
        elif isinstance(er, tuple) and len(er) == 2 and all(isinstance(x, str) for x in er):
            out.append(rule(*er))
        else:
            raise ValueError(f"extra_rules entries must be Rule or (name, schema) tuples, got {er!r}")
    if dup := sorted({r.name for r in out if sum(x.name == r.name for x in out) > 1}):
        raise ValueError(f"generated rule names collide: {dup}; rename a predicate")
    return out


def from_datalog(name: str, text: str, templates: dict = None, negated: dict = None, asymmetric: tuple = (),
                 irreflexive: tuple = (), stated=None, *, types: dict = None, sorts: dict = None, nouns: dict = None,
                 properties: dict = None, inverse: tuple = (), disjoint: tuple = (), rules: tuple = (),
                 connectives: tuple = (), extra_rules: tuple = (), distinct_args: tuple = ()):
    """A pack whose rules are the program's clauses with a body and whose axioms are all its clauses.
    `asymmetric`: binary predicates p for which p(X, Y) excludes p(Y, X) (hence p(X, X)): an axiom, a theory
    sentence and a rule "p X Y |- not p Y X" each. `irreflexive`: binary predicates p with no p(X, X), so that
    a stated p(a, a) is inconsistent (an axiom and a theory sentence; the calculus has no rule for it).
    `distinct_args`: binary predicates whose two arguments never coincide in a generated formula
    (`Symbol.distinct_args`, a generation policy: "Ada is a parent of Ada" is not drawn, but is still accepted).
    `stated`: the predicates a premise may use (base facts); the others are derived only, so constructed
    passages never state an intermediate conclusion. "base" means the predicates no clause concludes.
    Default: all.

    Typed relational theories, all optional:
    `sorts`: {sort: lexicon}, the first being the default sort (default {"Entity": NAMES}).
    `types`: {predicate: (sort, ...)}, argument sorts (default: the default sort everywhere). A predicate
    listed here but used by no clause is a base relation that only properties or constraints mention.
    `nouns`: {sort: plural noun} for "X and Y are different <noun>" (default "people" for the default sort,
    the lowercased sort name otherwise). X != Y compares two arguments of one sort; each sort compared this
    way gets its own symbol ("differ" for the default sort, "differ_<sort>" otherwise).
    `properties`: {predicate: kinds}, kinds among symmetric, transitive, functional (p(X, Y) and p(X, Z)
    give Y = Z), asymmetric and irreflexive. `inverse`: pairs (p, q) with p(X, Y) iff q(Y, X).
    `disjoint`: pairs (p, q) never both true of the same arguments.
    A clause ":- body." is an integrity constraint: the body never holds.
    Each property, pair and constraint gives a semantic axiom and a theory sentence. It gives calculus rules
    only when its kind is listed in `rules`: every extra rule is a new possible step, which can shortcut
    the clauses or blow up closures (kinship's transitive ancestor did). `"tollens"` in `rules` emits both
    contrapositive rules (`<p>_tollens_left`, `<p>_tollens_right`) next to `<p>_transitive` for each
    transitive predicate. `"contrapositive"` adds "not h |- not b" for each clause "h :- b" with one body atom
    whose variables all occur in h (kinship: "not ancestor(X, Y)" gives "not parent(X, Y)"); clauses with
    several body atoms would need a disjunction, so they get none. `templates` and `negated` values may be a string or non-empty tuple of alternatives
    (theory sentences use the first). `extra_rules` (with `connectives`) is the escape hatch for rules over
    connectives the importer does not generate (`Rule` objects or `(name, schema)` pairs). Constraints never
    give rules: they restrict the models (consistency, contradiction labels) without being steps; so do
    functional and irreflexive, whose violation is an inconsistency, not a conclusion (a rule "p X Y, differ
    Y Z |- not p X Z" would leave Z unbound). Reflexivity is not offered: a reflexive axiom over an open
    lexicon has no finite grounding."""
    parsed, clauses, constraints, arity, constants = _program(text, types)
    templates, negated = templates or {}, negated or {}
    props, stated = _declarations(arity, clauses, properties, asymmetric, irreflexive,
                                  inverse, disjoint, rules, stated)
    sorts, types, default_sort = _typed_sorts(arity, types, sorts, props, inverse, disjoint)
    const_sort, differ_sorts, neq, shown = _inferred_sorts(parsed, clauses, arity, types, constants, sorts, default_sort)
    nouns = {default_sort: "people", **(nouns or {})}
    noun = lambda t: nouns.get(t, t.lower())
    templates, negated, symbols, default = _symbols(templates, negated, arity, types, stated, distinct_args,
                                                   differ_sorts, neq, noun)
    sentences, constraint_text = _sentences(templates, negated, default, types, constants, asymmetric, noun)
    tmpl = lambda p: templates[p][0] if p in templates else default(p)
    # unique names: a functional label (r(a, b) excludes r(a, c)) rests on b and c being different, so say it
    named_sorts = [t for t in sorts if t in differ_sorts or any(
        "functional" in ks and types[p][1] == t for p, ks in props.items())]
    extra = _property_kinds(props, inverse, disjoint)
    reserved = {c.casefold() for c in constants}
    # Axioms and sentences in a fixed order: clauses, asymmetric, irreflexive (kinship's order), the other
    # properties, pairs, constraints, then unique names.
    sig = Signature.of(sorts=[Sort(t, tuple(n for n in lex if n.casefold() not in reserved))
                              for t, lex in sorts.items()],
                       symbols=symbols, connectives=("not", *(c for c in connectives if c != "not")),
                       axioms=tuple(_axiom(h, b, types, constants, const_sort) for h, b in clauses)
                       + tuple(_binary(ps[0], _SHAPES[k], *ps[1:], types=types) for k, ps in extra)
                       + tuple(_axiom(None, b, types, constants, const_sort) for b in constraints),
                       theory=tuple(_clause_text(h, b, tmpl, constants) for h, b in shown)
                       + tuple(sentences[k](*ps) for k, ps in extra)
                       + tuple(constraint_text(b) for b in constraints)
                       # differ is decided by comparing names (unique names): a label may rest on it, so say it
                       # (agent audit 2026-12-02: kinship contradictions read as neutral without this sentence)
                       + tuple(f"Different names refer to different {noun(t)}." for t in named_sorts))
    out = _calculus_rules(shown, rules, extra, asymmetric, extra_rules)
    return declare(name, sig, out, render=Realizer(sig, classical_surface, names=constants).render)


# The last three rules make stated (leaf) premises read as in English: "A and B are siblings" is symmetric and a
# grandparent is an ancestor. Without them a stated sibling(a, b) left sibling(b, a) neutral, or false in closed world.
KINSHIP = """
grandparent(X, Z) :- parent(X, Y), parent(Y, Z).
ancestor(X, Y) :- parent(X, Y).
ancestor(X, Z) :- parent(X, Y), ancestor(Y, Z).
sibling(X, Y) :- parent(Z, X), parent(Z, Y), X != Y.
cousin(X, Y) :- parent(A, X), sibling(A, B), parent(B, Y), X != Y.
uncle(X, Y) :- sibling(X, Z), parent(Z, Y).
sibling(Y, X) :- sibling(X, Y).
cousin(Y, X) :- cousin(X, Y).
ancestor(X, Z) :- grandparent(X, Z).
"""

PACK = from_datalog("kinship", KINSHIP, templates={
    "parent": "{0} is a parent of {1}", "grandparent": "{0} is a grandparent of {1}",
    "ancestor": "{0} is an ancestor of {1}", "sibling": "{0} and {1} are siblings",
    "cousin": "{0} is a cousin of {1}", "uncle": "{0} is an aunt or uncle of {1}"}, negated={
    "parent": "{0} is not a parent of {1}", "grandparent": "{0} is not a grandparent of {1}",
    "ancestor": "{0} is not an ancestor of {1}", "sibling": "{0} and {1} are not siblings",
    "cousin": "{0} is not a cousin of {1}", "uncle": "{0} is not an aunt or uncle of {1}"},
    asymmetric=("parent", "ancestor"), irreflexive=("sibling", "cousin"), rules=("contrapositive",),
    distinct_args=("parent", "grandparent", "ancestor", "sibling", "cousin", "uncle"))
# Known gap (2026-11-30): two stated ancestor links do not chain (ancestor(a, b), ancestor(b, c) leaves ancestor(a, c)
# neutral); the transitivity rule made closures on family forests blow up. Kinship work is deferred.  # 2026-11-27: no one is their own sibling, parent or ancestor


# A typed organization microtheory after the W3C Organization Ontology (ORG, https://www.w3.org/TR/vocab-org/):
# org:memberOf, org:subOrganizationOf, org:headOf, org:reportsTo. ORG's transitive org:transitiveSubOrganizationOf
# is `within`: transitive by declaration, with a transitivity rule (the program is small; kinship's ancestor is not).
ORGANIZATION = """
within(U, V) :- sub_unit_of(U, V).
member_of(P, U) :- head_of(P, U).
belongs_to(P, U) :- member_of(P, U).
belongs_to(P, V) :- member_of(P, U), within(U, V).
reports_to(P, Q) :- member_of(P, U), head_of(Q, U), P != Q.
colleague(P, Q) :- member_of(P, U), member_of(Q, U), P != Q.
:- reports_to(P, Q), reports_to(Q, P).
"""
UNITS = ["Sales", "Legal", "Finance", "Research", "Support", "Marketing", "Audit", "Design", "Logistics", "Payroll",
         "Security", "Training", "Hiring", "Quality", "Billing", "Archives"]
ORG_PACK = from_datalog("organization", ORGANIZATION, sorts={"Person": NAMES, "Unit": UNITS}, nouns={"Unit": "units"},
    types={"member_of": ("Person", "Unit"), "head_of": ("Person", "Unit"), "headed_by": ("Unit", "Person"),
           "belongs_to": ("Person", "Unit"), "sub_unit_of": ("Unit", "Unit"), "within": ("Unit", "Unit"),
           "reports_to": ("Person", "Person"), "colleague": ("Person", "Person")},
    templates={"member_of": "{0} is a member of {1}", "head_of": "{0} is the head of {1}",
               "headed_by": "{0} is headed by {1}", "belongs_to": "{0} belongs to {1}",
               "sub_unit_of": "{0} is a part of {1}", "within": "{0} is within {1}",
               "reports_to": "{0} reports to {1}", "colleague": "{0} and {1} are colleagues"},
    negated={"member_of": "{0} is not a member of {1}", "head_of": "{0} is not the head of {1}",
             "headed_by": "{0} is not headed by {1}", "belongs_to": "{0} does not belong to {1}",
             "sub_unit_of": "{0} is not a part of {1}", "within": "{0} is not within {1}",
             "reports_to": "{0} does not report to {1}", "colleague": "{0} and {1} are not colleagues"},
    properties={"sub_unit_of": ("asymmetric",), "within": ("transitive", "asymmetric"),
                "reports_to": ("irreflexive",), "colleague": ("irreflexive",), "headed_by": ("functional",)},
    inverse=(("head_of", "headed_by"),), rules=("inverse", "asymmetric", "transitive"),
    stated=("member_of", "head_of", "headed_by", "sub_unit_of", "within"))
