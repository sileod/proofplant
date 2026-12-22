"""Fast paths in terms.matches/canonical/subst: outputs pinned to the generic
implementation's, in order, including unordered groups (symmetric pairs, a 3-group, two groups, nesting)."""
from proofplant.construct.terms import canonical, is_ground, matches, subst

U = {"eq": [(1, 2)], "set3": [(1, 2, 3)], "q": [(1, 2), (3, 4)]}

MATCHES = [
    (("eq", "?x", "?y"), ("eq", "a", "b"), {}, [{"?x": "a", "?y": "b"}, {"?x": "b", "?y": "a"}]),
    (("eq", "?x", "?x"), ("eq", "a", "a"), {}, [{"?x": "a"}]),
    (("eq", "?x", "b"), ("eq", "b", "a"), {}, [{"?x": "a"}]),
    (("p", ("eq", "?x", "?y"), "?x"), ("p", ("eq", "a", "b"), "b"), {}, [{"?x": "b", "?y": "a"}]),
    (("set3", "?x", "?y", "c"), ("set3", "a", "c", "b"), {}, [{"?x": "a", "?y": "b"}, {"?x": "b", "?y": "a"}]),
    (("q", "?x", "?y", "?z", "d"), ("q", "a", "b", "d", "c"), {"?x": "b"}, [{"?x": "b", "?y": "a", "?z": "c"}]),
    (("p", "?x", ("eq", "?y", "c")), ("p", "a", ("eq", "c", "b")), {}, [{"?x": "a", "?y": "b"}]),
    (("p", "?x", "?x"), ("p", "a", "b"), {}, []),
    (("p", "?x", "b"), ("p", "a", "b"), {"?x": "c"}, []),
]

CANONICAL = [
    (("eq", "b", "a"), ("eq", "a", "b")),
    (("p", ("eq", "b", "a"), ("set3", "c", "a", "b")), ("p", ("eq", "a", "b"), ("set3", "a", "b", "c"))),
    (("q", "b", "a", "d", "c"), ("q", "a", "b", "c", "d")),
    (("eq", 3, "3"), ("eq", "3", 3)),  # by repr, as sorted(key=repr)
]


def test_matches_pinned():
    for p, f, s, want in MATCHES:
        before = dict(s)
        assert list(matches(p, f, s, U)) == want, (p, f)
        assert s == before  # the caller's substitution is not mutated


def test_canonical_subst_is_ground():
    for x, want in CANONICAL:
        assert canonical(x, U) == want
    assert subst(("p", "?y", ("eq", "?x", "c")), {"?y": "?x", "?x": "a"}) == ("p", "a", ("eq", "a", "c"))
    assert subst("?z", {"?z": ("p", "?x")}) == ("p", "?x") and subst((), {}) == ()
    assert is_ground(("p", "a", ("q", "b"))) and not is_ground(("p", "a", ("q", "?b"))) and not is_ground("?x")


def test_match_without_new_bindings_yields_the_callers_dict():
    from proofplant.construct.terms import matches
    s = {"?x": "a"}
    assert next(matches("a", "a", s)) is s
    assert next(matches("?x", "a", s)) is s


class _SameRepr:
    def __init__(self, k):
        self.k = k

    def __repr__(self):
        return "R"

    def __eq__(self, other):
        return isinstance(other, _SameRepr) and other.k == self.k

    def __hash__(self):
        return hash(self.k)


def test_ties_and_unary_groups_as_master():  # values computed with 449ee1b4's terms.py
    u = {"eq": [(1, 2)], "u": [(1,)], "set3": [(1, 2, 3)]}
    a, b = _SameRepr(1), _SameRepr(2)
    ks = lambda t: [getattr(x, "k", x) for x in t[1:]]  # noqa: E731
    assert ks(canonical(("eq", a, b), u)) == [1, 2] and ks(canonical(("eq", b, a), u)) == [2, 1]  # stable on ties
    assert ks(canonical(("set3", b, a, "c"), u)) == ["c", 2, 1]
    assert list(matches(("u", "?x"), ("u", "a"), {}, u)) == [{"?x": "a"}]
    assert list(matches(("p", ("u", "?x"), "?x"), ("p", ("u", "a"), "a"), {}, u)) == [{"?x": "a"}]
    assert list(matches(("u", "b"), ("u", "a"), {}, u)) == []
