import itertools
import random

import pytest

from proofplant.core.lattice import (Oracle, deletion, enumerate_lattice, find_constrained_support,
                                  minimum_support, necessary, quickxplain)


def dnf_oracle(terms):
    """holds(S) iff S contains one of the terms: the minimal supports are exactly the minimal terms."""
    return Oracle(lambda s: any(t <= s for t in terms), lambda s: next((t for t in terms if t <= s), None))


def minimal(terms):
    return {t for t in terms if not any(u < t for u in terms)}


def brute_minimal(items, holds):
    out = []
    for k in range(len(items) + 1):
        for c in itertools.combinations(items, k):
            c = frozenset(c)
            if holds(c) and not any(o <= c for o in out):
                out.append(c)
    return set(out)


@pytest.mark.slow
def test_random_dnfs_match_brute_force():
    rng = random.Random(0)
    for _ in range(200):
        n = rng.randint(1, 9)
        items = list(range(n))
        terms = [frozenset(rng.sample(items, rng.randint(1, n))) for _ in range(rng.randint(1, 4))]
        truth = minimal(set(terms))
        for algo in (quickxplain, lambda i, o: deletion(i, o), lambda i, o: deletion(i, o, use_core=False)):
            s = algo(items, dnf_oracle(terms))
            assert s in truth
        sups, mcs, complete = enumerate_lattice(items, dnf_oracle(terms))
        assert complete and set(sups) == truth
        assert set(sups) == brute_minimal(items, lambda s: any(t <= s for t in terms))
        # minimal corrections are the minimal hitting sets of the supports (sound and complete)
        expected_mcs = brute_minimal(items, lambda s: all(s & t for t in truth))
        assert set(mcs) == expected_mcs
        assert necessary(items, dnf_oracle(terms)) == frozenset.intersection(*truth)
        assert len(minimum_support(items, dnf_oracle(terms))) == min(map(len, truth))


def test_not_holding():
    o = dnf_oracle([frozenset({5})])
    assert quickxplain([1, 2], o) is None and deletion([1, 2], o) is None
    assert minimum_support([1, 2], o) is None


def test_empty_support_with_background_only():
    for items in ([], [1, 2]):
        assert minimum_support(items, Oracle(lambda s: True)) == frozenset()
    assert minimum_support([], Oracle(lambda s: False)) is None


def test_minimum_support_counts_each_item_once():
    oracle = dnf_oracle([frozenset({"a"}), frozenset({"b", "c"})])
    assert minimum_support(iter("aaabc"), oracle) == frozenset({"a"})
    assert minimum_support(iter("aaabc"), oracle, weight={"a": 3, "b": 2, "c": 2}.__getitem__) == frozenset({"a"})


def test_find_constrained_support_native_size_and_shrink():
    items = ["a", "b", "c", "d", "e"]
    # Minimal supports are {"a"} and {"b", "c"}
    up = Oracle(lambda s: "a" in s or {"b", "c"} <= s)

    # Lower bound respected by greedy shrink: cannot drop below lo=2 even though {"a"} suffices.
    s_lo = find_constrained_support(items, up, size=(2, 4))
    assert s_lo is not None and len(s_lo) == 2 and up.holds(s_lo)

    # Upper bound excludes {"b", "c"} when "a" is forbidden -> unsat.
    forb_a = Oracle(lambda s: "a" in s, core=lambda s: frozenset({"a"}) if "a" in s else None)
    assert find_constrained_support(items, up, forbidden=(forb_a,), size=(1, 1)) is None
    assert find_constrained_support(items, up, forbidden=(forb_a,), size=(1, 2)) == frozenset({"b", "c"})

    # Open-ended bounds (lo, None) and (None, hi), plus exact (k, k) and impossible sizes.
    assert find_constrained_support(items, up, forbidden=(forb_a,), size=(3, None)) is not None
    assert len(find_constrained_support(items, up, forbidden=(forb_a,), size=(3, 3))) == 3
    assert find_constrained_support(items, up, size=(None, 1)) == frozenset({"a"})
    assert find_constrained_support([], Oracle(lambda s: True), size=(1, 2)) is None
    assert find_constrained_support([], Oracle(lambda s: True), size=(0, 1)) == frozenset()
    assert find_constrained_support(["a"], up, size=(2, 3)) is None

    for bad in ((-1, 2), (0, -1), (3, 2)):
        with pytest.raises(ValueError):
            find_constrained_support(items, up, size=bad)


def test_oracle_miss_one_call_blocking_and_contract():
    # Hitting-set problem over 12 items: must hit {0, 1}, {2, 3}, {4, 5}.
    items = list(range(12))
    required = [frozenset({0, 1}), frozenset({2, 3}), frozenset({4, 5})]
    all_items = frozenset(items)

    def holds(s):
        return all(s & req for req in required)

    def miss(s):
        for req in required:
            if not (s & req):
                return all_items - req
        return None

    o_grow = Oracle(holds)
    o_miss = Oracle(holds, miss=miss)
    s_grow = find_constrained_support(items, o_grow, shrink=False)
    s_miss = find_constrained_support(items, o_miss, shrink=False)
    assert s_grow is not None and holds(s_grow)
    assert s_miss is not None and holds(s_miss)
    # 1-call miss avoids the O(|items|) grow loop per failing candidate.
    assert o_miss.calls < o_grow.calls

    # Fallback when miss=None mirrors core=None, and non-superset miss raises ValueError.
    plain = Oracle(lambda s: 0 in s)
    assert plain.miss({1}) == frozenset({1})
    assert plain.miss({0, 1}) is None
    bad = Oracle(lambda s: 0 in s, miss=lambda s: frozenset())
    with pytest.raises(ValueError):
        bad.miss({1})
