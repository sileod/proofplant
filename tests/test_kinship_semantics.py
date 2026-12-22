"""Kinship: parent and ancestor are asymmetric (so irreflexive) and siblings differ (2026-11-27). The solver
and the calculus must agree on each case; "X != Y" is a computed relation over the open sort of people."""
import pytest

from proofplant.construct.packs import get

P = get("kinship")
FAMILY = [("parent", "zed", "ben"), ("parent", "zed", "cid"), ("parent", "ben", "ada")]


@pytest.mark.parametrize("goal,lab,derived", [
    (("sibling", "ben", "cid"), "entailment", True),
    (("sibling", "ben", "ben"), "contradiction", False),  # irreflexive (2026-11-30)
    (("uncle", "cid", "ada"), "entailment", True),
    (("uncle", "ben", "ada"), "neutral", False),
    (("not", ("ancestor", "ada", "zed")), "entailment", True),
    (("ancestor", "ada", "ada"), "contradiction", False),
])
def test_kinship_semantics(goal, lab, derived):
    assert P.label(FAMILY, goal) == lab
    assert bool(P.answers(FAMILY, goal)) == derived


def test_differ_is_decided_only_when_bound():
    bg = P.calculus.background_set
    assert ("differ", "ben", "cid") in bg and ("differ", "ben", "ben") not in bg
    assert list(bg.solutions(("differ", "?X", "ben"), {})) == []


def test_datalog_named_constants():
    import random
    from proofplant.construct.packs.datalog import from_datalog

    for fact in ("pet(alice).", "pet(X)."):  # bodyless clauses, ground or universal, are not rules
        with pytest.raises(ValueError, match="state facts as instance premises"):
            from_datalog("pets", fact)
    p = from_datalog("family", "parent(X, bob) :- friend(X, ada).",
                     templates={"parent": "{0} is a parent of {1}", "friend": "{0} knows {1}"})
    prem, goal = [("friend", "cy", "ada")], ("parent", "cy", "bob")
    assert p.entails(prem, goal) and not p.entails([("friend", "cy", "dee")], goal)
    assert not p.entails(prem, ("parent", "cy", "ada"))
    assert [binding for binding, _ in p.answers(prem, "parent cy Y")] == [{"Y": "bob"}]
    assert ("not", "bob") not in p.universe(prem).literals
    text, hyp = p.render(prem, goal, random.Random(0))
    assert "For any X: if X knows Ada, then X is a parent of Bob." in text
    assert text.endswith(" knows Ada.") and hyp.endswith(" is a parent of Bob.")
