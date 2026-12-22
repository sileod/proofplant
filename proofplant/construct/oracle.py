"""The z3 oracle, compiled from a signature: entailment over any pack with no pack-specific solver code.

Sorts become z3 sorts: entity sorts are uninterpreted (with all constants pairwise distinct when the
sort has unique names), predicate sorts are unary functions to Bool, propositional atoms are Bools.
Each symbol's `z3` function receives the model and its translated arguments. Entailment is
unsatisfiability of premises ∧ ¬goal, so labels are exact whenever z3 decides the fragment (it does for
every pack here: propositional, monadic first-order, finite-domain constraints).

With `Signature.world`, formulas are true at worlds (the standard translation): atoms become predicates
over that sort, symbols get their formula arguments as functions of a world, and entailment is local
consequence at a fresh world.
"""
from __future__ import annotations

import json
import weakref
from collections import Counter, defaultdict
from itertools import count, product

import z3

from .signature import PROP, Signature


class Undecided(RuntimeError):
    """z3 returned unknown (e.g. incomplete quantifier instantiation): no certifiable label."""


class Model:
    """Translation context for one entailment query; symbol `z3` functions use `var` and `fn`."""

    def __init__(self, sig: Signature, formulas):
        self.sig, self.kinds = sig, sig.infer(formulas)
        for axiom in sig.axioms:  # constants a theory axiom quantifies over exist whether or not the query names them
            for c, sort in getattr(axiom, "declares", {}).items():
                if self.kinds.setdefault(c, sort) != sort:
                    raise ValueError(f"{c!r} declared as {sort} but used as {self.kinds[c]}")
        self._sorts, self._fns, self._n = {}, {}, count()
        self.consts = defaultdict(list)
        self.terms = {c: self._term(c, s) for c, s in self.kinds.items()}

    def sort(self, name):
        if name not in self._sorts:
            self._sorts[name] = z3.DeclareSort(name)
        return self._sorts[name]

    def _term(self, c, sort):
        if sort == PROP:
            return z3.Function(f"p_{c}", self.sort(self.sig.world), z3.BoolSort()) if self.sig.world \
                else z3.Bool(f"p_{c}")
        spec = self.sig.sorts[sort]
        if spec.kind == "predicate":
            return z3.Function(f"{sort}_{c}", self.sort(spec.over), z3.BoolSort())
        if spec.kind == "relation":
            doms = (spec.over, spec.over) if isinstance(spec.over, str) else spec.over
            return z3.Function(f"{sort}_{c}", *(self.sort(d) for d in doms), z3.BoolSort())
        t = z3.Const(f"{sort}_{c}", self.sort(sort))
        self.consts[sort].append(t)
        return t

    def var(self, sort):
        """A fresh bound variable of an entity sort, for quantifier symbols."""
        return z3.Const(f"_x{next(self._n)}", self.sort(sort))

    def fn(self, name, *sorts):
        """A pack function, e.g. fn("colour", "Person", "Colour"): the last sort is the range ("Int" and
        PROP are z3's integers and Booleans)."""
        if name not in self._fns:
            *dom, rng = sorts
            builtin = {PROP: z3.BoolSort(), "Int": z3.IntSort()}
            sort = lambda s: builtin[s] if s in builtin else self.sort(s)
            self._fns[name] = z3.Function(name, *map(sort, dom), sort(rng))
        return self._fns[name]

    def formula(self, f, w=None):
        """f as a z3 Bool; at world w when the signature has worlds."""
        if isinstance(f, str):
            return self.terms[f](w) if self.sig.world else self.terms[f]
        op, args = f[0], f[1:]
        if op == "not":
            return z3.Not(self.formula(args[0], w))
        if op == "and":
            return z3.And([self.formula(a, w) for a in args])
        if op == "or":
            return z3.Or([self.formula(a, w) for a in args])
        if op == "->":
            return z3.Implies(self.formula(args[0], w), self.formula(args[1], w))
        if op == "<->":
            return self.formula(args[0], w) == self.formula(args[1], w)
        if op == "xor":
            return z3.Xor(self.formula(args[0], w), self.formula(args[1], w))
        sym = self.sig.symbols[op]
        if not self.sig.world:
            return sym.z3(self, *(self.formula(a) if s == PROP else self.term(a) for a, s in zip(args, sym.args)))
        return sym.z3(self, *((lambda v, a=a: self.formula(a, v)) if s == PROP else self.term(a)
                              for a, s in zip(args, sym.args)), w)

    def term(self, t):
        """A non-formula argument: a constant's translation, or a term constructor (Symbol.ret) applied to
        its translated arguments (for a predicate or relation sort, a callable over entities)."""
        if isinstance(t, str):
            return self.terms[t]
        sym = self.sig.symbols[t[0]]
        if self.sig.world and PROP in sym.args:
            raise NotImplementedError("term constructors over formulas in a signature with worlds")
        return sym.z3(self, *(self.formula(a) if s == PROP else self.term(a) for a, s in zip(t[1:], sym.args)))

    def axioms(self, unique_names: bool = True):
        distinct = [z3.Distinct(cs) for s, cs in self.consts.items() if self.sig.sorts[s].distinct and len(cs) > 1]
        return (distinct if unique_names else []) + [a(self) for a in self.sig.axioms]


# Frame properties of a binary relation symbol r over an entity sort, as Signature.axioms entries.

def _rel(m, r, sort):
    return m.fn(r, sort, sort, PROP)


def reflexive(r, sort):
    def axiom(m):
        x = m.var(sort)
        return z3.ForAll([x], _rel(m, r, sort)(x, x))
    return axiom


def irreflexive(r, sort):
    def axiom(m):
        x = m.var(sort)
        return z3.ForAll([x], z3.Not(_rel(m, r, sort)(x, x)))
    return axiom


def symmetric(r, sort):
    def axiom(m):
        x, y = m.var(sort), m.var(sort)
        return z3.ForAll([x, y], z3.Implies(_rel(m, r, sort)(x, y), _rel(m, r, sort)(y, x)))
    return axiom


def transitive(r, sort):
    def axiom(m):
        x, y, z = m.var(sort), m.var(sort), m.var(sort)
        R = _rel(m, r, sort)
        return z3.ForAll([x, y, z], z3.Implies(z3.And(R(x, y), R(y, z)), R(x, z)))
    return axiom


# Closed-world axioms for a finite, fully stated structure (model checking rather than open entailment).
# Each declares the constants it is about (`axiom.declares`), and Model registers them before translating
# the query, so the structure never depends on which names the premises and goal happen to mention.
# Any axiom may also set `sizes` ({sort: n}) when it forces n distinct elements of a sort (domain_sizes).

def _declaring(axiom, declares):
    axiom.declares = declares
    return axiom


def domain_closure(sort, constants):
    """The named constants are all the elements of `sort`."""
    def axiom(m):
        x = m.var(sort)
        return z3.ForAll([x], z3.Or([x == m.terms[c] for c in constants] or [z3.BoolVal(False)]))
    return _declaring(axiom, {c: sort for c in constants})


def exactly(r, sort, pairs):
    """Relation symbol r over `sort` holds of exactly the listed pairs of constants (its completion)."""
    def axiom(m):
        x, y = m.var(sort), m.var(sort)
        listed = [z3.And(x == m.terms[a], y == m.terms[b]) for a, b in pairs]
        return z3.ForAll([x, y], _rel(m, r, sort)(x, y) == z3.Or(listed or [z3.BoolVal(False)]))
    return _declaring(axiom, {c: sort for pair in pairs for c in pair})


def true_exactly_at(atom, sort, worlds):
    """Propositional atom `atom` (with `Signature.world`) is true at exactly the listed worlds."""
    def axiom(m):
        x = m.var(sort)
        listed = [x == m.terms[w] for w in worlds]
        return z3.ForAll([x], m.terms[atom](x) == z3.Or(listed or [z3.BoolVal(False)]))
    return _declaring(axiom, {atom: PROP, **{w: sort for w in worlds}})


def query(sig: Signature, premises, goal, domain=0, unique_names: bool = True) -> z3.Solver:
    """A solver holding premises ∧ ¬goal (and the theory axioms): unsat iff the premises entail the goal.
    With `domain` = k > 0 (or {sort: k}, 0 leaving a sort unbounded), each bounded sort has at most k
    elements: a model then is still a countermodel (non-entailment is exact), but unsat proves nothing.
    Without `unique_names`, distinct constants may denote the same object (for schematic checks, where they
    are metavariables)."""
    m = Model(sig, [*premises, goal])
    w = z3.Const("_actual", m.sort(sig.world)) if sig.world else None
    s = z3.Solver()
    s.add(*m.axioms(unique_names), *(m.formula(p, w) for p in premises), z3.Not(m.formula(goal, w)))
    if domain:
        for name, sort in m._sorts.items():
            k = domain.get(name, 0) if isinstance(domain, dict) else domain
            if k <= 0:
                continue
            reuse = unique_names and name in sig.sorts and sig.sorts[name].distinct
            existing = m.consts[name][:k] if reuse else []
            elems = [*existing, *(z3.Const(f"_e{i}_{name}", sort) for i in range(k - len(existing)))]
            x = z3.Const(f"_d_{name}", sort)
            s.add(z3.ForAll([x], z3.Or([x == e for e in elems])))
    return s


UNITS_PER_MS = 5_000  # z3 resource units per millisecond of solving; z3 runs 3-5M units per second


def limit(s, timeout_ms: int):
    """Bound a z3 solver by about `timeout_ms` of work, counted in z3's deterministic resource units, so machine
    load cannot change which checks come back unknown and hence what a seed generates. The wall clock stays as a
    backstop at 10 times the budget."""
    s.set("rlimit", UNITS_PER_MS * timeout_ms)
    s.set("timeout", 10 * timeout_ms)
    return s


_CLOSED: dict = {}  # id(signature) -> (weakref to it, {sort: z3 constants}); evicted when the signature is collected


def _evict_closed(key, ref):
    if _CLOSED.get(key, (None,))[0] is ref:
        _CLOSED.pop(key, None)


def closed_sorts(sig: Signature) -> dict:
    """{sort name: its fixed constants as z3 terms} for the entity sorts whose domain the theory axioms close:
    every element is one of the sort's `fixed` constants. Proved by z3 once per signature, on the axioms of a
    query without premises (premises only add constraints, so closure holds in every query). A sort whose
    closure is not proved within the budget is left out. Assumes, as every pack does, that axioms translate the
    same way whatever constants a query mentions. Cached per signature and recomputed when its axioms, sorts or
    world change (`_closure_inputs`)."""
    fp = _closure_inputs(sig)
    hit = _CLOSED.get(id(sig))
    if hit is not None and hit[0]() is sig and hit[2] == fp:
        return hit[1]
    out = {}
    if sig.world is None and sig.axioms:
        m = Model(sig, [])
        for name, spec in sig.sorts.items():
            if spec.kind != "entity" or not spec.fixed:
                continue
            srt = m.sort(name)
            named = [z3.Const(f"{name}_{c}", srt) for c, _ in spec.fixed]
            x = z3.FreshConst(srt, "outside")  # fresh: an axiom cannot already constrain it
            s = limit(z3.Solver(), 10_000)
            s.add(*m.axioms(True), *(x != c for c in named))
            if s.check() == z3.unsat:
                out[name] = named
    ref = weakref.ref(sig)
    _CLOSED[id(sig)] = (ref, out, fp)
    weakref.finalize(sig, _evict_closed, id(sig), ref)
    return out


def _closure_inputs(sig: Signature):
    """What a closure proof and the grounding decision read from a signature (it is mutable)."""
    return (tuple(map(id, sig.axioms)), sig.world,
            tuple((n, s.kind, tuple(s.fixed or ())) for n, s in sig.sorts.items()))


_SIMPLE_SORTS = (z3.Z3_UNINTERPRETED_SORT, z3.Z3_BOOL_SORT, z3.Z3_INT_SORT, z3.Z3_REAL_SORT)


def ground_closed(assertions, closed: dict, cache: dict | None = None):
    """The assertions with every quantifier over closed sorts (`closed_sorts`) expanded over the sort's fixed
    constants, plus closure constraints: each constant of a closed sort, and each function into a closed sort
    applied to fixed constants, equals one of that sort's fixed constants. Equisatisfiable with the assertions
    when they entail closure: a model of the result restricted to the fixed constants' denotations is closed
    under every function and satisfies every expanded quantifier, hence the original assertions. None when
    a quantifier mixes in a variable of another sort, a lambda appears, or a function into a closed sort takes
    an argument of an open sort (no finite closure), a term has a compound sort (an array can hide a closed
    sort in its index), or the expansion of this call would exceed GROUND_LIMIT instances; the caller then keeps
    the quantified query. `cache` keeps grounded top-level assertions across calls (the theory axioms recur in
    every query of a signature); it is bound to the closed constants and cleared when they change. A cache hit is
    not charged to GROUND_LIMIT (it fitted when it was grounded), so the limit bounds the new expansion per call;
    it is a cost bound, and the result is equisatisfiable either way."""
    by_sort = {z3.DeclareSort(name): cs for name, cs in closed.items()}
    memo, decls, budget = {}, {}, [GROUND_LIMIT]
    cache = {} if cache is None else cache
    bound = tuple((n, tuple(c.get_id() for c in cs)) for n, cs in sorted(closed.items()))
    if cache.get("closed") != bound:
        cache.clear()
        cache["closed"] = bound

    def spend(k):
        budget[0] -= k
        if budget[0] < 0:
            raise _Open

    class _Open(Exception):
        pass

    def touches_closed(e):
        """e mentions a closed sort anywhere (a term of it, or a variable bound over it)."""
        todo, seen = [e], set()
        while todo:
            x = todo.pop()
            if x.get_id() in seen:
                continue
            seen.add(x.get_id())
            if z3.is_quantifier(x):
                if any(x.var_sort(i) in by_sort for i in range(x.num_vars())):
                    return True
                todo.append(x.body())
            elif z3.is_app(x):
                if x.sort() in by_sort or any(x.decl().domain(i) in by_sort for i in range(x.decl().arity())):
                    return True
                todo.extend(x.children())
        return False

    def closed_decls(e):
        """{decl id: decl} of the uninterpreted functions and constants into a closed sort in e. A closed-sort
        term built by an interpreted operator other than if-then-else (an array select, say) has no closure
        constraint here: raises _Open."""
        out, todo, seen = {}, [e], set()
        while todo:
            x = todo.pop()
            if x.get_id() in seen or not z3.is_app(x):
                continue
            seen.add(x.get_id())
            d = x.decl()
            if x.sort() in by_sort:
                if d.kind() == z3.Z3_OP_UNINTERPRETED:
                    out[d.get_id()] = d
                elif d.kind() != z3.Z3_OP_ITE:
                    raise _Open
            todo.extend(x.children())
        return out

    def g(e):
        key = e.get_id()
        hit = memo.get(key)
        if hit is not None and hit[0].eq(e):  # ids of freed temporaries can be reused: compare the term
            return hit[1]
        if z3.is_quantifier(e):
            if e.is_lambda():
                raise _Open
            n = e.num_vars()
            if any(e.var_sort(i).kind() not in _SIMPLE_SORTS for i in range(n)):
                raise _Open
            pools = [by_sort.get(e.var_sort(i)) for i in range(n)]
            if not any(p is not None for p in pools):
                if touches_closed(e.body()):
                    raise _Open  # a closed-sort term under an open quantifier: no finite closure argument
                out = e
            elif any(p is None for p in pools):
                raise _Open
            else:  # de Bruijn: substitute_vars takes the values of the innermost-bound variable first
                k = 1
                for p in pools:
                    k *= len(p)
                spend(k)
                parts = [g(z3.substitute_vars(e.body(), *reversed(combo))) for combo in product(*pools)]
                out = z3.And(parts) if e.is_forall() else z3.Or(parts)
        elif z3.is_app(e):
            d = e.decl()
            if e.sort().kind() not in _SIMPLE_SORTS:
                raise _Open
            out = d(*[g(c) for c in e.children()]) if e.num_args() else e
        else:
            out = e
        memo[key] = (e, out)
        return out

    def scan(e):
        """For a quantifier-free assertion, what g and closed_decls would find (the same declarations, in the same
        order), in one walk without rebuilding: g would return e itself (z3 shares structurally equal terms).
        Raises _Open where either would. None when e has a quantifier. Iterative, so unlike g it also accepts
        assertions nested deeper than Python's recursion limit."""
        out, todo, seen = {}, [e], set()
        while todo:
            x = todo.pop()
            if z3.is_quantifier(x):
                return None
            if x.get_id() in seen or not z3.is_app(x):
                continue
            seen.add(x.get_id())
            srt = x.sort()
            if srt.kind() not in _SIMPLE_SORTS:
                raise _Open
            if srt in by_sort:
                d = x.decl()
                if d.kind() == z3.Z3_OP_UNINTERPRETED:
                    out[d.get_id()] = d
                elif d.kind() != z3.Z3_OP_ITE:
                    raise _Open
            todo.extend(x.children())
        return out

    grounded = []
    try:
        for a in assertions:
            hit = cache.get(a.get_id())
            if hit is not None and hit[0].eq(a):
                grounded.append(hit[1])
                decls.update(hit[2])
                continue
            found = scan(a)
            if found is not None:
                grounded.append(a)
                decls.update(found)
                continue
            out = g(a)
            found = closed_decls(out)  # read off the grounded output, so memo sharing cannot hide one
            if _has_quantifier(a):
                if len(cache) > 512:
                    cache.clear()
                    cache["closed"] = bound
                cache[a.get_id()] = (a, out, found)
            decls.update(found)
            grounded.append(out)
    except _Open:
        return None
    finally:
        # g is a closure over itself (a reference cycle): without this, the memo's z3 terms are freed whenever the
        # cycle collector runs, z3 then reuses their ids, and later countermodels and certificate text depend on
        # that timing (nondeterministic rows for the same seed)
        memo.clear()
    extra = []
    for d in decls.values():
        named = by_sort[d.range()]
        pools = [by_sort.get(d.domain(i)) for i in range(d.arity())]
        if any(p is None for p in pools):
            return None
        rows = 1
        for p in pools:
            rows *= len(p)
        budget[0] -= rows
        if budget[0] < 0:
            return None
        for args in product(*pools):
            t = d(*args)
            if not (d.arity() == 0 and any(t.eq(c) for c in named)):
                extra.append(z3.Or([t == c for c in named]))
    return grounded + extra


def _has_quantifier(e) -> bool:
    todo, seen = [e], set()
    while todo:
        x = todo.pop()
        if z3.is_quantifier(x):
            return True
        if x.get_id() not in seen and z3.is_app(x):
            seen.add(x.get_id())
            todo.extend(x.children())
    return False


GROUND_LIMIT = 5_000  # quantifier instances in a signature's axioms beyond which grounding is not tried


def _grounding_pays(sig: Signature, closed: dict) -> bool:
    """Ground a signature's queries only if its axioms ground (no quantifier mixes in an open sort) into at most
    GROUND_LIMIT instances: grid's frame expands to 870, boxes' would need about a million and z3's own
    instantiation is faster there. Decided once per signature, so a failing expansion is not retried per query."""
    by_sort = {z3.DeclareSort(name): len(cs) for name, cs in closed.items()}
    total = 0

    def count(e, mult):
        nonlocal total
        if z3.is_quantifier(e):
            k = mult
            for i in range(e.num_vars()):
                k *= by_sort.get(e.var_sort(i), 1)
            total += k
            if total <= GROUND_LIMIT:
                count(e.body(), k)
        elif z3.is_app(e) and total <= GROUND_LIMIT:
            for c in e.children():
                count(c, mult)

    axioms = Model(sig, []).axioms(True)
    for a in axioms:
        count(a, 1)
    return total <= GROUND_LIMIT and ground_closed(axioms, closed) is not None


def z3_entails(sig: Signature, timeout_ms: int = 10_000):
    """Entailment by z3. A query z3 cannot settle within its budget (quantified frame axioms over nested
    modalities can make it search indefinitely) raises Undecided: the instance is dropped, never guessed.
    The budget is deterministic (`limit`). Quantifiers over sorts the axioms close (`closed_sorts`, e.g. the
    houses and values of a grid puzzle) are expanded over their fixed constants (`ground_closed`), which
    keeps every answer and spares z3 model-based quantifier instantiation; only where the expansion is small
    (`_grounding_pays`)."""
    cache, state = {}, {}

    def entails(premises, goal) -> bool:
        fp = _closure_inputs(sig)
        if state.get("inputs") != fp:  # first query (pack import stays cheap), or the signature changed
            closed = closed_sorts(sig)
            state["closed"] = closed if closed and _grounding_pays(sig, closed) else {}
            state["inputs"] = fp
        closed = state["closed"]
        s = query(sig, premises, goal)
        if closed:
            flat = ground_closed(s.assertions(), closed, cache)
            if flat is not None:
                g = limit(z3.Solver(), timeout_ms)
                g.add(*flat)
                r = g.check()
                if r != z3.unknown:
                    return r == z3.unsat
                # grounded query undecided within the budget: the quantified one may still settle it
        s = limit(s, timeout_ms)
        r = s.check()
        if r == z3.unknown:
            raise Undecided(f"z3 undecided: {s.reason_unknown()}")
        return r == z3.unsat
    entails.semantics = sig  # marks the reference oracle: check.oracle_agreement skips comparing it with itself
    entails.timeout_ms = timeout_ms
    return entails


class Session:
    """Incremental per-world z3 solver session: translates signature axioms and `premises` once, then
    answers `entails(goal)` via push/pop. Any goal introducing a constant not already in the session (which
    changes Model.kinds / Distinct) falls back to a fresh `query`. Intended for generation only; replay
    (`rowcheck`) keeps fresh solvers so generation and verification remain independent."""

    def __init__(self, sig: Signature, premises, timeout_ms: int = 10_000):
        self.sig = sig
        self.premises = tuple(premises)
        self.timeout_ms = timeout_ms
        self._model = Model(sig, self.premises)
        self._w = z3.Const("_actual", self._model.sort(sig.world)) if sig.world else None
        self._solver = z3.Solver()
        self._solver.add(*self._model.axioms(True), *(self._model.formula(p, self._w) for p in self.premises))

    def _compatible(self, goal) -> bool:
        try:
            gkinds = self.sig.infer([goal])
        except (ValueError, KeyError):
            return False
        return all(self._model.kinds.get(c) == sort for c, sort in gkinds.items())

    def _fresh(self, goal) -> bool:
        s = limit(query(self.sig, self.premises, goal), self.timeout_ms)
        r = s.check()
        if r == z3.unknown:
            raise Undecided(f"z3 undecided: {s.reason_unknown()}")
        return r == z3.unsat

    def entails(self, goal) -> bool:
        if not self._compatible(goal):
            return self._fresh(goal)
        self._solver.push()
        try:
            self._solver.add(z3.Not(self._model.formula(goal, self._w)))
            limit(self._solver, self.timeout_ms)
            r = self._solver.check()
            reason = self._solver.reason_unknown() if r == z3.unknown else ""
        finally:
            self._solver.pop()
        if r == z3.unknown:
            # Incremental z3 skips preprocessing tactics after the first push; on a non-budget unknown
            # (e.g. incomplete quantifier instantiation on modal frames), retry once on a fresh solver.
            if "resource" not in reason and "timeout" not in reason and "canceled" not in reason:
                return self._fresh(goal)
            raise Undecided(f"z3 undecided: {reason}")
        return r == z3.unsat


def session_for(pack, premises):
    """Return an incremental `goal -> bool` entailment callable for fixed `premises` when `pack.entails` is
    the signature's reference z3 oracle, else a plain closure over `pack.entails`."""
    ps = tuple(premises)
    if pack.signature is not None and getattr(pack.entails, "semantics", None) is pack.signature:
        return Session(pack.signature, ps, getattr(pack.entails, "timeout_ms", 10_000)).entails
    return lambda goal: pack.entails(ps, goal)


def sort_floors(sig: Signature, premises, goal) -> tuple:
    """(named_counts, forced_counts, entity_sorts) for a query.
    `named_counts`: distinct uniquely named entity constants per sort (query + axiom.declares).
    `forced_counts`: distinct elements forced by theory axioms (`axiom.sizes`).
    `entity_sorts`: entity sorts `Model` will declare."""
    named = sig.infer([*premises, goal])
    for axiom in sig.axioms:
        named.update(getattr(axiom, "declares", {}))
    counts, entity_sorts = Counter(), set()
    for sort in named.values():
        if sort == PROP:
            continue
        spec = sig.sorts[sort]
        if spec.kind == "entity":
            entity_sorts.add(sort)
            if spec.distinct:
                counts[sort] += 1
        elif spec.over is not None:
            over = (spec.over,) if isinstance(spec.over, str) else spec.over
            entity_sorts.update(over)
    if sig.world:
        entity_sorts.add(sig.world)
    forced = {}
    for axiom in sig.axioms:  # elements an axiom forces apart, named in the query or not
        for sort, n in getattr(axiom, "sizes", {}).items():
            forced[sort] = max(forced.get(sort, 0), n)
            entity_sorts.add(sort)
    return counts, forced, entity_sorts


def domain_sizes(sig: Signature, premises, goal, sizes):
    # Drop scalar bounds too small for the query's uniquely named entity constants or forced axiom sizes.
    counts, forced, _ = sort_floors(sig, premises, goal)
    minimum = max([*counts.values(), *forced.values()], default=1)
    return (k for k in sizes if k == 0 or k >= minimum)


def domain_bounds(sig: Signature, premises, goal, sizes):
    """Per-sort bounds for `query(..., domain=...)`, built on top of `axiom.sizes`. For each positive k:
    sorts whose `axiom.sizes` forces more than k elements stay unbounded (0) so the axiom's own size stands;
    other sorts take `max(k, named_counts[s])` when at least one unforced sort fits within k. Uniform bounds
    collapse to scalar k; duplicates are skipped; k = 0 yields 0 (all sorts unbounded)."""
    counts, forced, entity_sorts = sort_floors(sig, premises, goal)
    seen = set()
    for k in sizes:
        if k == 0:
            if 0 not in seen:
                seen.add(0)
                yield 0
            continue
        if not entity_sorts:
            if k not in seen:
                seen.add(k)
                yield k
            continue
        unforced = [s for s in entity_sorts if forced.get(s, 0) <= k]
        if not unforced or not any(counts.get(s, 0) <= k for s in unforced):
            continue
        bounds = {s: (0 if forced.get(s, 0) > k else max(k, counts.get(s, 0))) for s in sorted(entity_sorts)}
        vals = set(bounds.values())
        item = next(iter(vals)) if len(vals) == 1 else bounds
        key = item if isinstance(item, int) else tuple(item.items())
        if key not in seen:
            seen.add(key)
            yield item


def countermodel(sig: Signature, premises, goal, timeout_ms: int = 10_000, sizes=(1, 2, 3, 4, 6, 8)):
    """A finite model of premises ∧ ¬goal, as a certificate `proofplant.certcheck` evaluates without z3:
    {"smt2": the assertions, "model": {"sorts": {sort: [elements]}, "functions": {name: {"else": value,
    "rows": [[*args, value]]}}}}: a total table, listing the argument tuples whose value is not `else`. Small models are tried first (per-sort bounds from `sizes`, then
    unbounded) to keep tables short. None when there is none (entailment), z3 does not find one in time,
    or a function takes integer arguments (its table would be infinite)."""
    for dom in domain_bounds(sig, premises, goal, (*sizes, 0)):
        s = query(sig, premises, goal, domain=dom)
        limit(s, timeout_ms if dom == 0 else min(timeout_ms, 1000))
        r = s.check()
        if r == z3.sat:
            break
        if r == z3.unsat and dom == 0:
            return None
    else:
        return None
    m, decls, seen = s.model(), {}, set()
    todo = list(s.assertions())
    while todo:
        e = todo.pop()
        if e.get_id() in seen:
            continue
        seen.add(e.get_id())
        if z3.is_quantifier(e):
            todo.append(e.body())
        elif z3.is_app(e):
            if e.decl().kind() == z3.Z3_OP_UNINTERPRETED:
                decls[e.decl().name()] = e.decl()
            todo.extend(e.children())
    sorts = {}
    for d in decls.values():
        for srt in [d.domain(i) for i in range(d.arity())] + [d.range()]:
            if srt.kind() == z3.Z3_UNINTERPRETED_SORT and srt.name() not in sorts:
                if srt not in m.sorts():
                    return None
                sorts[srt.name()] = (srt, list(m.get_universe(srt)))
    value = lambda v: (z3.is_true(v) if z3.is_bool(v) else v.as_long() if z3.is_int_value(v) else str(v))
    elements = lambda srt: ([z3.BoolVal(True), z3.BoolVal(False)] if srt.kind() == z3.Z3_BOOL_SORT
                            else sorts[srt.name()][1] if srt.kind() == z3.Z3_UNINTERPRETED_SORT else None)
    functions = {}
    for name, d in decls.items():
        domains = [elements(d.domain(i)) for i in range(d.arity())]
        if any(x is None for x in domains):
            return None
        table = [[*map(value, args), value(m.eval(d(*args), model_completion=True))] for args in product(*domains)]
        default = max({json.dumps(r[-1]): r[-1] for r in table}.values(), key=[r[-1] for r in table].count)
        functions[name] = {"else": default, "rows": [r for r in table if r[-1] != default]}
    return {"smt2": s.to_smt2(),
            "model": {"sorts": {n: [str(x) for x in u] for n, (_, u) in sorts.items()}, "functions": functions}}
