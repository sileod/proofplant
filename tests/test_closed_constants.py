"""A closed sort's constants exist whether or not a problem names them (boxes: "no box")."""
from proofplant.construct.packs import get

PRE = [("in", "fish", "box0", "t0"), ("remove", "fish", "box0", "t0"), ("idle", "t1")]


def test_oracle_tells_unnamed_place_apart():
    p = get("boxes")
    assert p.label([("put", "fish", "box0", "t0"), ("remove", "fish", "box0", "t1")],
                   ("in", "fish", "box0", "t2")) == "contradiction"


def test_proofs_pass_through_unnamed_place():
    got = get("boxes").answers(PRE, ("not", ("in", "fish", "box0", "?T")))
    assert [b for b, _ in got] == [{"T": "t1"}, {"T": "t2"}]  # removed at t0, nothing happens at t1


def test_arithmetic_proofs_do_not_depend_on_which_sums_are_named():
    from proofplant.construct.calculus import analyze
    p = get("arithmetic")
    pre = [("score", "ann", "n2"), ("more", "bob", "ann", "n3"), ("more", "cy", "bob", "n1")]
    goal = ("score", "cy", "n6")
    got = []
    for extra in ([], [("score", "dee", "n5")], [("score", "dee", "n4")]):
        ps = [p.calculus.canonical(f) for f in pre + extra]
        a = analyze(p.calculus, ps, goal, p.universe(ps + [goal]))
        got.append((a.derivable, len(a.mandatory_steps)))
    assert got == [(True, 0)] * 3  # (2+3)+1 and 2+(3+1): no step is in every proof
