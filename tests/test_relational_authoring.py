"""Typed relational theories in Datalog: sorts, properties, inverse and disjoint pairs, constraints."""
import pytest

from proofplant.construct.packs import get
from proofplant.construct.packs.datalog import from_datalog

TYPED = dict(sorts={"Person": ("Ada", "Ben", "Cleo"), "Unit": ("Sales", "Legal")},
             types={"member_of": ("Person", "Unit"), "colleague": ("Person", "Person")})
KINSHIP_AXIOMS = "df34b194f8e37deb"  # sha256 prefix of master's kinship axiom S-expressions, in order
COLLEAGUE = "colleague(P, Q) :- member_of(P, U), member_of(Q, U), P != Q."


def _rules(pack):
    return set(pack.calculus.rules)


def test_constraint_is_an_axiom_and_a_sentence_never_a_rule():
    base = "q(X) :- p(X).\ns(X) :- r(X)."
    pack, free = from_datalog("con", base + "\n:- q(X), r(X)."), from_datalog("free", base)
    contra = (("p", "a"), ("r", "a"))
    assert pack.entails(contra, ("not", ("p", "a")))  # p and r together are inconsistent
    assert not free.entails(contra, ("not", ("p", "a")))
    assert _rules(pack) == _rules(free)
    assert pack.signature.theory[-1] == "For any X, these never both hold: X q; X r."


def test_constraint_with_inequality_and_bodyless_clause_refused():
    with pytest.raises(ValueError, match="integrity constraint"):
        from_datalog("bad", "q(X) :- p(X).\n:- p(X), p(Y), X != Y.")
    with pytest.raises(ValueError, match="bodyless"):
        from_datalog("bad", "q(a).")


@pytest.mark.parametrize("kind, premises, goal", [
    ("symmetric", [("r", "a", "b")], ("r", "b", "a")),
    ("transitive", [("r", "a", "b"), ("r", "b", "c")], ("r", "a", "c")),
    ("asymmetric", [("r", "a", "b")], ("not", ("r", "b", "a"))),
])
def test_property_axioms_entail_and_rules_only_on_request(kind, premises, goal):
    plain = from_datalog("plain", "s(X) :- r(X, Y).")
    axiom_only = from_datalog("ax", "s(X) :- r(X, Y).", properties={"r": (kind,)})
    ruled = from_datalog("ru", "s(X) :- r(X, Y).", properties={"r": (kind,)}, rules=(kind,))
    assert not plain.entails(premises, goal)
    assert axiom_only.entails(premises, goal) and ruled.entails(premises, goal)
    assert _rules(axiom_only) == _rules(plain)
    assert _rules(ruled) == _rules(plain) | {f"r_{kind}"}
    assert len(axiom_only.signature.theory) == len(plain.signature.theory) + 1


def test_irreflexive_and_functional_are_axioms_only():
    pack = from_datalog("f", "s(X) :- r(X, Y).", properties={"r": ("functional", "irreflexive")})
    assert pack.entails([("r", "a", "b"), ("r", "a", "c")], ("not", ("s", "a")))  # b != c: inconsistent
    assert not pack.entails([("r", "a", "b"), ("r", "c", "b")], ("not", ("s", "a")))
    assert pack.entails([("r", "a", "a")], ("not", ("s", "a")))
    with pytest.raises(ValueError, match="unknown kinds"):
        from_datalog("f", "s(X) :- r(X, Y).", properties={"r": ("functional",)}, rules=("functional",))


def test_inverse_and_disjoint_pairs():
    inv = from_datalog("inv", "s(X) :- r(X, Y).", types={"t": ("Entity", "Entity")}, inverse=(("r", "t"),),
                       rules=("inverse",))
    assert inv.entails([("r", "a", "b")], ("t", "b", "a")) and inv.entails([("t", "b", "a")], ("r", "a", "b"))
    assert {"r_to_t", "t_to_r"} <= _rules(inv)
    assert "a b if and only if" not in " ".join(inv.signature.theory)
    dis = from_datalog("dis", "s(X) :- r(X, Y).", types={"t": ("Entity", "Entity")}, disjoint=(("r", "t"),))
    assert dis.entails([("r", "a", "b")], ("not", ("t", "a", "b")))
    assert not dis.entails([("r", "a", "b")], ("not", ("t", "b", "a")))
    assert not ({"r_not_t", "t_not_r"} & _rules(dis))


def test_typed_sorts_and_per_sort_inequality():
    pack = from_datalog("typed", COLLEAGUE, **TYPED)
    sig = pack.signature
    assert set(sig.sorts) == {"Person", "Unit"}
    assert sig.symbols["member_of"].args == ("Person", "Unit")
    assert "differ" in sig.symbols and "differ_unit" not in sig.symbols  # the first sort is the default
    assert sig.theory[-1] == "Different names refer to different people."
    units = from_datalog("units", "apart(U, V) :- member_of(P, U), member_of(Q, V), U != V.", **{
        **TYPED, "types": {"member_of": ("Person", "Unit"), "apart": ("Unit", "Unit")}}, nouns={"Unit": "units"})
    assert "differ_unit" in units.signature.symbols and "differ" not in units.signature.symbols
    assert units.signature.theory[-1] == "Different names refer to different units."


@pytest.mark.parametrize("text, kw, match", [
    ("colleague(P, Q) :- member_of(P, U), member_of(U, Q).", TYPED, "used as"),
    ("colleague(P, Q) :- member_of(P, U), member_of(Q, V), P != U.", TYPED, "compares"),
    (COLLEAGUE, {**TYPED, "types": {"member_of": ("Person", "Team"), "colleague": ("Person", "Person")}}, "undeclared"),
    (COLLEAGUE, {**TYPED, "types": {"member_of": ("Person",), "colleague": ("Person", "Person")}}, "arity"),
    (COLLEAGUE, {**TYPED, "properties": {"member_of": ("symmetric",)}}, "one sort"),
    (COLLEAGUE, {**TYPED, "properties": {"colleague": ("reflexive",)}}, "unknown properties"),
    (COLLEAGUE, {**TYPED, "properties": {"nobody": ("symmetric",)}}, "binary predicate"),
    (COLLEAGUE, {**TYPED, "inverse": (("member_of", "member_of"),)}, "pairs of two"),
    (COLLEAGUE, {**TYPED, "inverse": (("member_of", "colleague"),)}, "swapped"),
    (COLLEAGUE, {**TYPED, "disjoint": (("member_of", "colleague"),)}, "agree"),
    (COLLEAGUE, {**TYPED, "types": {**TYPED["types"], "differ": ("Person", "Person")}}, "reserved"),
])
def test_typed_programs_are_validated(text, kw, match):
    with pytest.raises(ValueError, match=match):
        from_datalog("bad", text, **kw)


def test_organization_pack():
    pack = get("organization")
    sig = pack.signature
    assert set(sig.sorts) == {"Person", "Unit"}
    assert not sig.symbols["reports_to"].stated and sig.symbols["member_of"].stated
    # head_of/headed_by inverse; one head per unit; no mutual reporting (a constraint)
    assert pack.entails([("head_of", "ada", "sales")], ("headed_by", "sales", "ada"))
    assert pack.entails([("headed_by", "sales", "ada"), ("headed_by", "sales", "ben")],
                        ("not", ("member_of", "ada", "sales")))  # inconsistent premises entail anything
    assert pack.entails([("member_of", "ada", "sales"), ("head_of", "ben", "sales"), ("member_of", "ben", "legal"),
                         ("head_of", "ada", "legal")], ("colleague", "cleo", "cleo"))
    assert any("never both hold" in t for t in sig.theory)


@pytest.mark.slow
def test_organization_passes_construct_check():
    import io
    from proofplant.construct.check import check
    assert check(get("organization"), out=io.StringIO())


# Regressions from the external review of PR #75 (2026-12-03).

def test_emitted_property_rules_are_proved_by_their_axioms():
    from proofplant.construct.check import prove_rule
    pack = from_datalog("all", "s(X) :- r(X, Y).", types={"t": ("Entity", "Entity"), "u": ("Entity", "Entity")},
                        properties={"r": ("symmetric", "transitive", "asymmetric")}, inverse=(("r", "t"),),
                        disjoint=(("t", "u"),), rules=("symmetric", "transitive", "asymmetric", "inverse", "disjoint"))
    emitted = [n for n in pack.calculus.rules if n != "s_0"]
    assert len(emitted) == 7
    for n in emitted:  # symmetric and asymmetric together are unsatisfiable on r, so every schema is valid
        assert prove_rule(pack, pack.calculus.rules[n]) == "proved", n
    sound = from_datalog("ok", "s(X) :- r(X, Y).", types={"t": ("Entity", "Entity"), "u": ("Entity", "Entity")},
                         inverse=(("r", "t"),), disjoint=(("t", "u"),), rules=("inverse", "disjoint"))
    assert all(prove_rule(sound, r) == "proved" for r in sound.calculus.rules.values())
    assert "For any X and Y: X r Y if and only if Y t X." in sound.signature.theory


def test_per_sort_inequality_rule_applies_only_to_distinct_constants():
    from proofplant.construct.check import prove_rule
    pack = from_datalog("units", "apart(U, V) :- member_of(P, U), member_of(Q, V), U != V.", **{
        **TYPED, "types": {"member_of": ("Person", "Unit"), "apart": ("Unit", "Unit")}})
    assert prove_rule(pack, pack.calculus.rules["apart_0"]) == "proved"
    facts = [("member_of", "ada", "sales"), ("member_of", "ben", "legal")]
    assert pack.entails(facts, ("apart", "sales", "legal"))
    assert not pack.entails([("member_of", "ada", "sales")], ("apart", "sales", "sales"))


def test_generated_names_cannot_collide():
    kw = dict(sorts={"Person": ("Ada",), "Unit": ("Sales", "Legal")},
              types={"u": ("Unit",), "out": ("Unit", "Unit"), "apart": ("Unit", "Unit"), "differ_unit": ("Unit", "Unit")})
    with pytest.raises(ValueError, match="generated inequality"):
        from_datalog("c", "out(X, Y) :- u(X), u(Y), differ_unit(X, Y).\napart(X, Y) :- u(X), u(Y), X != Y.", **kw)
    with pytest.raises(ValueError, match="lowercased"):
        from_datalog("c", "q(X) :- p(X).", sorts={"Unit": ("a",), "UNIT": ("b",)})
    with pytest.raises(ValueError, match="rule names collide"):
        from_datalog("i", "s(X) :- a_to_b(X, Y), c(X, Y), a(X, Y), b_to_c(X, Y).",
                     inverse=(("a_to_b", "c"), ("a", "b_to_c")), rules=("inverse",))
    for builtin in ("Int", "Prop"):
        with pytest.raises(ValueError, match="built-in"):
            from_datalog("p", "q(X) :- p(X).", sorts={builtin: ("a",)})


def test_inequality_with_a_constant_found_nowhere_else():
    pack = from_datalog("ne", "ok(X) :- p(X), X != bob.")  # accepted on master; bob takes X's sort
    assert pack.entails([("p", "ada")], ("ok", "ada"))
    assert not pack.entails([("p", "bob")], ("ok", "bob"))


def test_functional_labels_state_unique_names():
    pack = from_datalog("f", "s(X) :- r(X, Y).", properties={"r": ("functional",)})
    assert pack.signature.theory[-1] == "Different names refer to different people."


def test_asymmetric_sentence_does_not_assume_the_first_slot_is_the_subject():
    pack = from_datalog("w", "s(X) :- works_for(X, Y).", templates={"works_for": "{1} works for {0}"},
                        properties={"works_for": ("asymmetric",)})
    text = [t for t in pack.signature.theory if "works" in t and "if" in t][-1]
    assert text.endswith("so it is not the case that X works for X.") and "themselves" not in text


def test_kinship_axioms_unchanged():
    import hashlib
    from proofplant.construct.oracle import Model
    pack = get("kinship")
    sexprs = [a.sexpr() for a in Model(pack.signature, [("parent", "a", "b")]).axioms(True)]
    # master's from_datalog before #75 (head visited before body when allocating quantified variables)
    assert hashlib.sha256("\n".join(sexprs).encode()).hexdigest()[:16] == KINSHIP_AXIOMS


def test_organization_within_is_transitive_and_certificates_are_well_sorted():
    from proofplant.certcheck import check
    from proofplant.construct.certificate import certificate_fields
    from proofplant.construct.synth import Instance, export_certificate
    pack = get("organization")
    chain = [("within", "sales", "legal"), ("within", "legal", "audit")]
    assert pack.label(chain, ("within", "sales", "audit")) == "entailment"
    assert pack.entails([*chain, ("within", "audit", "sales")], ("not", ("within", "sales", "legal")))  # no cycles
    prem = [("member_of", "ada", "sales"), ("head_of", "ben", "sales")]
    goal = ("reports_to", "ada", "ben")
    universe = pack.universe([*prem, goal])
    assert certificate_fields(pack, prem, goal, universe)["background"] == [["differ", "ada", "ben"], ["differ", "ben", "ada"]]
    cert = export_certificate(pack, Instance(prem, goal, "entailment", goal, universe))
    assert cert is not None and check(cert) == []


def test_tollens_emits_both_contrapositives_next_to_transitive():
    both = from_datalog("t", "", types={"beats": ("Entity", "Entity")},
                        properties={"beats": ("transitive",)}, rules=("transitive", "tollens"))
    assert list(both.calculus.rules) == ["beats_transitive", "beats_tollens_left", "beats_tollens_right"]
    assert both.calculus.rules["beats_tollens_left"].kind == "tollens"
    assert both.calculus.rules["beats_tollens_right"].kind == "tollens"
    assert both.answers([("beats", "a", "b"), ("not", ("beats", "a", "c"))], ("not", ("beats", "b", "c")))
    assert both.answers([("beats", "b", "c"), ("not", ("beats", "a", "c"))], ("not", ("beats", "a", "b")))
    only = from_datalog("t2", "", types={"beats": ("Entity", "Entity")},
                        properties={"beats": ("transitive",)}, rules=("tollens",))
    assert list(only.calculus.rules) == ["beats_tollens_left", "beats_tollens_right"]
    plain = from_datalog("t3", "", types={"beats": ("Entity", "Entity")},
                         properties={"beats": ("transitive",)}, rules=("transitive",))
    assert list(plain.calculus.rules) == ["beats_transitive"]


def test_contrapositive_for_single_body_clauses_only():
    text = "q(X, Y) :- p(X, Y).\nr(X, Z) :- p(X, Y), p(Y, Z).\ns(X) :- p(X, Y)."
    pack = from_datalog("c", text, rules=("contrapositive",))
    # r has two body atoms (a disjunction), s's body has a variable its head lacks: neither gets a rule
    assert [n for n in pack.calculus.rules if "contrapositive" in n] == ["q_0_contrapositive"]
    assert pack.answers([("not", ("q", "a", "b"))], ("not", ("p", "a", "b")))
    assert not any("contrapositive" in n for n in from_datalog("c2", text).calculus.rules)


def test_kinship_negation_through_contraposition():
    """#82: "Ben is an ancestor of Mia" makes Mia not Ben's ancestor (asymmetry), so not his parent."""
    kin = get("kinship")
    prem = [("ancestor", "ben", "mia")]
    assert kin.entails(prem, ("not", ("parent", "mia", "ben")))
    assert kin.answers(prem, ("not", ("parent", "mia", "ben")))
    assert kin.answers([("parent", "ann", "ben")], ("not", ("grandparent", "ben", "ann")))


def test_alternative_templates_and_theory_uses_first():
    pack = from_datalog(
        "alt", "", types={"beats": ("Entity", "Entity")},
        templates={"beats": ("{0} beats {1}", "{1} loses to {0}")},
        negated={"beats": ("{0} does not beat {1}", "{1} does not lose to {0}")},
        properties={"beats": ("asymmetric", "transitive")},
    )
    sym = pack.signature.symbols["beats"]
    assert sym.templates == ("{0} beats {1}", "{1} loses to {0}")
    assert sym.negated == ("{0} does not beat {1}", "{1} does not lose to {0}")
    theory_text = " ".join(pack.signature.theory)
    assert "beats" in theory_text and "loses to" not in theory_text
    assert "does not beat" in theory_text and "does not lose" not in theory_text
    with pytest.raises(ValueError, match="template string"):
        from_datalog("bad", "", types={"beats": ("Entity", "Entity")}, templates={"beats": ()})
    with pytest.raises(ValueError, match="template string"):
        from_datalog("bad", "", types={"beats": ("Entity", "Entity")}, negated={"beats": (123,)})


def test_extra_connectives_and_rules():
    from proofplant.construct.signature import rule
    pack = from_datalog(
        "conn", "", types={"r": ("Entity", "Entity")},
        connectives=("and", "or"),
        extra_rules=(rule("ds", "(or P Q), not P |- Q"), ("ae", "(and P Q) |- P")),
    )
    assert pack.signature.connectives == ("not", "and", "or")
    assert set(pack.calculus.rules) == {"ds", "ae"}
    assert pack.answers([("or", ("r", "a", "b"), ("r", "b", "c")), ("not", ("r", "a", "b"))], ("r", "b", "c"))
    assert pack.answers([("and", ("r", "a", "b"), ("r", "b", "c"))], ("r", "a", "b"))
    with pytest.raises(ValueError, match="unknown connectives"):
        from_datalog("bad", "", types={"r": ("Entity", "Entity")}, connectives=("bogus",))
    with pytest.raises(ValueError, match="extra_rules"):
        from_datalog("bad", "", types={"r": ("Entity", "Entity")}, extra_rules=("not_a_rule",))
    with pytest.raises(ValueError, match="rule names collide"):
        from_datalog("bad", "", types={"r": ("Entity", "Entity")},
                     properties={"r": ("transitive",)}, rules=("transitive",),
                     extra_rules=(("r_transitive", "(r X Y) |- r X Y"),))


def test_order_pack_migration_preserves_interface_and_axioms():
    import z3
    from proofplant.construct.oracle import Model, irreflexive, transitive

    order = get("order")
    assert order.name == "order"
    assert order.signature.connectives == ("not", "and", "or")
    sym = order.signature.symbols["taller"]
    assert sym.args == ("Person", "Person")
    assert sym.templates == ("{0} is taller than {1}", "{1} is shorter than {0}")
    assert sym.negated == ("{0} is not taller than {1}",)
    assert sym.stated

    expected_rules = {
        "taller_transitive": ((("taller", "?X", "?Y"), ("taller", "?Y", "?Z")), ("taller", "?X", "?Z")),
        "taller_asymmetric": ((("taller", "?X", "?Y"),), ("not", ("taller", "?Y", "?X"))),
        "taller_tollens_left": ((("taller", "?X", "?Y"), ("not", ("taller", "?X", "?Z"))), ("not", ("taller", "?Y", "?Z"))),
        "taller_tollens_right": ((("taller", "?Y", "?Z"), ("not", ("taller", "?X", "?Z"))), ("not", ("taller", "?X", "?Y"))),
        "disjunctive_syllogism": ((("or", "?P", "?Q"), ("not", "?P")), "?Q"),
        "and_elimination": ((("and", "?P", "?Q"),), "?P"),
    }
    actual_rules = {r.name: (r.premises, r.conclusion) for r in order.calculus.rules.values()}
    assert actual_rules == expected_rules

    m = Model(order.signature, [("taller", "a", "b")])
    old_ax = z3.And(irreflexive("taller", "Person")(m), transitive("taller", "Person")(m))
    new_ax = z3.And(*[a(m) for a in order.signature.axioms])
    for premise, concl in ((old_ax, new_ax), (new_ax, old_ax)):
        s = z3.Solver()
        s.add(premise, z3.Not(concl))
        assert s.check() == z3.unsat
