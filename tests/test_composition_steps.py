from proofplant.construct.packs import get


def test_unpacking_is_not_composition():
    p = get("propositional")
    (_, a), = p.answers([("and", "p", "q"), ("->", "p", "r")], "r")  # and-elimination, then modus ponens
    assert len(a.mandatory_steps) == 2 and len(a.composition_steps) == 1
    (_, b), = p.answers([("and", "p", "q")], "p")
    assert len(b.mandatory_steps) == 1 and not b.composition_steps


def test_regrouped_chain_has_composition_size_but_no_mandatory_steps():
    p = get("order")
    (_, a), = p.answers([("taller", "a", "b"), ("taller", "b", "c"), ("taller", "c", "d")], "taller a d")
    assert not a.composition_steps and a.composition_size == 2
