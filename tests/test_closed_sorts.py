"""Closed-sort grounding in the z3 oracle (oracle.closed_sorts, ground_closed): proved closure per signature, and
the same answers as the quantified query on random literal sets over the fixed constants."""
import random

import pytest
import z3

from proofplant.construct import oracle
from proofplant.construct.packs import get

CLOSED = {"grid": {"House": 5, "Value": 20}, "boxes": {"Place": 8, "Time": 40}, "swaps": {"Obj": 5, "Box": 5, "Time": 8}}


def _quantified(sig, premises, goal):
    s = oracle.limit(oracle.query(sig, premises, goal), 10_000)
    r = s.check()
    return None if r == z3.unknown else r == z3.unsat


def _literals(sig, rng, n):
    fixed = {name: [c for c, _ in spec.fixed] for name, spec in sig.sorts.items() if spec.fixed}
    syms = [s for s in sig.symbols.values() if s.templates and s.args and all(a in fixed for a in s.args)]
    out = []
    for _ in range(n):
        sym = rng.choice(syms)
        atom = (sym.name, *(rng.choice(fixed[a]) for a in sym.args))
        out.append(("not", atom) if rng.random() < 0.3 else atom)
    return out


@pytest.mark.parametrize("name", sorted(CLOSED))
def test_closure_is_proved_where_the_axioms_close_the_domain(name):
    sig = get(name).signature
    assert {k: len(v) for k, v in oracle.closed_sorts(sig).items()} == CLOSED[name]


def test_grounding_is_used_only_where_it_pays():
    assert {n: oracle._grounding_pays(get(n).signature, oracle.closed_sorts(get(n).signature)) for n in CLOSED} == \
        {"grid": True, "boxes": False, "swaps": True}


def test_open_signatures_have_no_closed_sorts():
    for name in ("propositional", "monadic", "csp", "order"):
        assert oracle.closed_sorts(get(name).signature) == {}


def _agree(name, n, seed):
    sig = get(name).signature
    entails, rng, checked = oracle.z3_entails(sig), random.Random(seed), 0
    for _ in range(n):
        lits = _literals(sig, rng, rng.randint(2, 6))
        premises, goal = lits[:-1], lits[-1]
        want = _quantified(sig, premises, goal)
        if want is None:
            continue
        assert entails(premises, goal) == want, (premises, goal)
        checked += 1
    return checked


@pytest.mark.parametrize("name", sorted(CLOSED))
def test_grounded_answers_equal_quantified(name):
    assert _agree(name, 5, 7) >= 4


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(CLOSED))
def test_grounded_answers_equal_quantified_many(name):
    assert _agree(name, 40, 11) >= 35


def test_open_quantifier_over_a_closed_term_falls_back():
    house = z3.DeclareSort("House")
    h1 = z3.Const("House_h1", house)
    x = z3.Int("_i")
    f = z3.Function("f", z3.IntSort(), house)
    assert oracle.ground_closed([z3.ForAll([x], f(x) == h1)], {"House": [h1]}) is None
    assert oracle.ground_closed([f(3) == h1], {"House": [h1]}) is None  # function from an open sort into House


def _sat(assertions):
    s = z3.Solver()
    s.add(*assertions)
    return s.check()


def test_hand_built_cases_from_review():
    """Review of #242: closure constraints must not depend on memo sharing, on declaration names, or miss
    closed-sort terms built by interpreted operators."""
    A, B = z3.DeclareSort("A"), z3.DeclareSort("B")
    a = [z3.Const(f"A_a{i}", A) for i in range(3)]
    b = [z3.Const(f"B_b{i}", B) for i in range(2)]
    closed = {"A": a, "B": b}
    x, y = z3.Const("_x", A), z3.Const("_y", B)
    f = z3.Function("f", A, B, A)
    clos = [z3.ForAll([x], z3.Or([x == c for c in a])), z3.ForAll([y], z3.Or([y == c for c in b])),
            z3.Distinct(*a), z3.Distinct(*b)]
    q = z3.And(clos[0], z3.And([f(a[0], b[0]) != c for c in a]))
    cache = {}
    oracle.ground_closed([*clos[2:], f(a[0], b[0]) == a[0], q], closed, cache)
    assert _sat(oracle.ground_closed([*clos[2:], q], closed, cache)) == _sat([*clos[2:], q]) == z3.unsat
    g1, g2 = z3.Function("g", A, A), z3.Function("g", B, B)
    same = [*clos, z3.And([g1(a[0]) != c for c in a]), g2(b[0]) == b[0]]
    assert _sat(oracle.ground_closed(same, closed)) == z3.unsat
    arr = z3.Const("arr", z3.ArraySort(A, A))
    assert oracle.ground_closed([*clos, z3.And([z3.Select(arr, a[0]) != c for c in a])], closed) is None


def test_closure_is_checked_on_the_first_query_not_at_construction():
    import copy
    sig = copy.deepcopy(get("grid").signature)
    entails = oracle.z3_entails(sig)
    assert id(sig) not in oracle._CLOSED  # building the oracle (pack import) runs no z3 check
    with pytest.raises(Exception):
        entails((), ("no_such_symbol",))
    assert id(sig) in oracle._CLOSED


def test_closed_cache_does_not_keep_signatures_alive():
    import copy
    import gc
    sig = copy.deepcopy(get("swaps").signature)
    oracle.closed_sorts(sig)
    key = id(sig)
    assert key in oracle._CLOSED
    del sig
    gc.collect()
    assert key not in oracle._CLOSED


# Review of #242 (2026-12-11): each case answered differently from the quantified query before the fix.
def _one_element_sig(*axioms):
    from proofplant.construct.signature import Signature, Sort, Symbol

    def all_equal(m, a):
        x = m.var("A")
        return z3.ForAll([x], x == a)
    return Signature.of([Sort("A", fixed=(("a", "a"),))], [Symbol("all", ("A",), z3=all_equal)], axioms=axioms)


def _same_as_quantified(sig, goal):
    expected = oracle.query(sig, (), goal).check() == z3.unsat
    assert oracle.z3_entails(sig)((), goal) == expected


def test_closure_witness_is_fresh():
    def pin(m):
        return z3.Const("_outside", m.sort("A")) == m.terms["a"]
    pin.declares = {"a": "A"}
    sig = _one_element_sig(pin)
    assert oracle.closed_sorts(sig) == {}
    _same_as_quantified(sig, ("all", "a"))


def test_compound_sort_over_a_closed_sort_falls_back():
    from proofplant.construct.signature import Symbol
    sig = _one_element_sig(oracle.domain_closure("A", ("a",)))
    sig.symbols["three_arrays"] = Symbol("three_arrays", (), z3=lambda m: z3.Distinct(
        *[z3.Array(f"u{i}", m.sort("A"), z3.BoolSort()) for i in range(3)]))
    _same_as_quantified(sig, ("not", ("three_arrays",)))


def test_closure_is_recomputed_when_the_signature_changes():
    sig, goal = _one_element_sig(oracle.domain_closure("A", ("a",))), ("all", "a")
    entails = oracle.z3_entails(sig)
    assert entails((), goal)
    sig.axioms = ()
    assert not entails((), goal)
    assert not oracle.z3_entails(sig)((), goal)


def test_ground_cache_is_bound_to_the_closed_constants():
    A = z3.DeclareSort("A")
    a, b, x = z3.Const("A_a", A), z3.Const("A_b", A), z3.Const("x", A)
    q = z3.ForAll([x], x == a)
    cache = {}
    oracle.ground_closed([q], {"A": [a]}, cache)
    out = oracle.ground_closed([z3.ForAll([x], z3.Or(x == a, x == b)), a != b, q], {"A": [a, b]}, cache)
    s = z3.Solver()
    s.add(*out)
    assert s.check() == z3.unsat


def test_expansion_beyond_the_limit_falls_back():
    A = z3.DeclareSort("A")
    a, b = z3.Const("A_a", A), z3.Const("A_b", A)
    xs = [z3.Const(f"x{i}", A) for i in range(13)]  # 2**13 instances > GROUND_LIMIT
    assert oracle.ground_closed([z3.ForAll(xs, z3.Or([v == a for v in xs]))], {"A": [a, b]}) is None


def test_grounded_unknown_retries_the_quantified_query():
    sig = get("grid").signature
    goal = ("other", "h1", "h2")
    assert oracle.z3_entails(sig, timeout_ms=1)((), goal) == oracle.z3_entails(sig)((), goal)


def test_quantifier_free_assertions_pass_through_unchanged():
    """The single-scan path: quantifier-free assertions come back as the same terms, followed by closure
    constraints for each function into a closed sort, shared subterms included; deep nesting does not recurse."""
    A = z3.DeclareSort("A")
    a = [z3.Const(f"a{i}", A) for i in range(2)]
    f, g = z3.Function("f", A, A), z3.Function("g", A, A)
    p = z3.Function("p", A, z3.BoolSort())
    shared = f(a[0])
    e = p(z3.If(p(shared), g(shared), a[1]))
    out = oracle.ground_closed([e, z3.Distinct(*a)], {"A": a})
    assert out[0].eq(e) and out[1].eq(z3.Distinct(*a))
    closure = {str(c) for c in out[2:]}
    assert closure == {f"Or({h}({x}) == a0, {h}({x}) == a1)" for h in "fg" for x in ("a0", "a1")}
    deep = a[0]
    for _ in range(3000):
        deep = f(deep)
    out = oracle.ground_closed([p(deep)], {"A": a[:1]})
    assert out is not None and out[0].eq(p(deep)) and _sat(out) == z3.sat
