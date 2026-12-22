"""A Universe built from raw formulas still admits derived formulas whose unordered operands come out in a
different order (regression of 6aac1f0e: "and"/"or" operands became unordered, rule conclusions are
canonicalized, and a raw universe dropped an MP conclusion "z or g" whose canonical form is "g or z")."""
import pytest

from proofplant.construct.calculus import Calculus, Universe, analyze
from proofplant.construct.packs import get
from proofplant.construct.signature import rule

RULES = [rule("modus_ponens", "A, (-> A B) |- B"), rule("ds_right", "(or A B), not B |- A")]


@pytest.mark.parametrize("disj", [("or", "g", "z"), ("or", "z", "g")])
def test_derived_disjunction_in_either_order(disj):
    pk = get("propositional")
    calc = Calculus(RULES, signature=pk.signature)
    prem = ["p", ("->", "p", disj), ("not", "z")]
    raw = analyze(calc, prem, "g", Universe([*prem, "g"], pk.negate, pk.closed))
    via_pack = analyze(calc, prem, "g", pk.universe([*prem, "g"]))
    assert raw.derivable and via_pack.derivable
    assert raw.n_proofs == via_pack.n_proofs


def test_pack_universe_is_not_recanonicalized():
    pk = get("propositional")
    u = pk.universe(["a", ("or", "b", "a")])
    assert u.canonicalized(pk.calculus) is u


def test_mirrored_rules_rejected_under_unordered_or():
    pk = get("propositional")
    mirrored = [rule("ds_left", "(or A B), not A |- B"), rule("ds_right", "(or A B), not B |- A")]
    with pytest.raises(ValueError, match="same schema"):
        Calculus(mirrored, signature=pk.signature)
    Calculus(mirrored)  # without unordered groups the two are different rules
