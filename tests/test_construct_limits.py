"""Small test packs with known construction boundaries."""
from collections import Counter
from random import Random

import pytest

from proofplant.construct import build
from proofplant.construct.calculus import Calculus, analyze
from proofplant.construct.packs.datalog import from_datalog
from proofplant.construct.signature import Signature, Sort, Symbol, rule
from proofplant.construct.synth import Synthesizer
from proofplant.construct.target import Distractors, Target


class FirstCandidateRandom(Random):
    def shuffle(self, values):
        pass  # Keep the dead branch first in tests that exercise backtracking.


@pytest.fixture
def shared_lemma_pack():
    return from_datalog("shared_lemma_limit", """
        goal(X) :- left(X), middle(X), right(X).
        left(X) :- lemma(X), left_evidence(X).
        middle(X) :- lemma(X), middle_evidence(X).
        right(X) :- lemma(X), right_evidence(X).
        lemma(X) :- primary(X).
        lemma(X) :- backup(X).
    """, stated="base")


def test_three_consumers_share_one_derived_node(shared_lemma_pack):
    calc = shared_lemma_pack.calculus
    plan = tuple(calc.rules)[:-1]
    root = ("goal", "claim")
    d = build.derive(calc, plan, Random(0), build.Fresh(), root=root)
    assert d is not None
    lemma, = [at for _, at, _ in d.steps if d.nodes[at] == ("lemma", "claim")]
    assert {d.nodes[at][0] for _, at, children in d.steps if lemma in children} == {"left", "middle", "right"}
    assert len(d.links) == 2 and {node for _, node in d.links} == {lemma}
    assert all(calc.signature.statable(p) for p in d.premises)
    replay = build.derive(calc, plan, Random(1), build.Fresh(), root=root, script=d.steps)
    assert replay == d


def test_alternative_shared_lemma_preserves_all_consumers(shared_lemma_pack):
    *shared, primary, _ = shared_lemma_pack.calculus.rules
    target = Target("entailment", (*shared, primary), proofs=2, shared=tuple(shared))
    inst = Synthesizer(shared_lemma_pack, atlas=False).realize(target, Random(0))
    assert inst is not None
    assert inst.analysis.n_proofs == 2
    assert inst.analysis.mandatory_kinds == Counter(goal=1, left=1, middle=1, right=1)


def test_link_prunes_a_symbolic_merge_and_tries_the_next_lemma():
    pack = from_datalog("symbolic_merge_limit", """
        goal(A, B) :- lemma(B), lemma(A), consumer(A), anchor(B).
        consumer(A) :- lemma(A), evidence(A).
        lemma(X) :- seed(X).
    """, stated="base")
    goal, consumer, lemma = pack.calculus.rules
    d = build.derive(pack.calculus, (goal, consumer, lemma, lemma), FirstCandidateRandom(0), build.Fresh(),
                     ordered=True)
    assert d is not None
    _, a, b = d.conclusion
    assert a != b
    (_, producer), = d.links
    assert d.nodes[producer] == ("lemma", a)


def test_grounding_failure_can_backtrack_to_a_different_rule_placement():
    pack = from_datalog("restricted_lemma_limit", """
        goal(X) :- lemma(bad), lemma(good), consumer(X).
        consumer(X) :- lemma(good), marker(X).
        lemma(X) :- restricted(X), X != bad.
        lemma(X) :- general(X).
    """, stated="base")
    # Ordered placement tries the restricted rule at lemma(bad) first, where X != bad fails.
    d = build.derive(pack.calculus, tuple(pack.calculus.rules), FirstCandidateRandom(0), build.Fresh(),
                     root=("goal", "claim"), ordered=True)
    assert d is not None and d.links
    assert set(d.premises) == {("marker", "claim"), ("restricted", "good"), ("general", "bad")}
    assert pack.entails(d.premises, d.conclusion)


def test_recursive_derived_only_rules_cannot_close_a_cycle():
    pack = from_datalog("recursive_lemma_limit", """
        left(X) :- right(X).
        right(X) :- left(X).
        left(X) :- seed(X).
    """, stated="base")
    left, right, base = pack.calculus.rules
    root = ("right", "claim")
    assert build.derive(pack.calculus, (right, left), Random(0), build.Fresh(), root=root) is None
    script = [(right, 0, (1,)), (left, 1, (0,))]
    assert build.derive(pack.calculus, (), Random(0), build.Fresh(), root=root, script=script) is None
    d = build.derive(pack.calculus, (right, base), Random(0), build.Fresh(), root=root)
    assert d is not None and d.premises == [("seed", "claim")]


def test_shared_proof_depth_is_bounded_during_search_and_replay():
    pack = from_datalog("linked_depth_limit", """
        goal(X) :- branch(X), lemma(X).
        branch(X) :- inner(X).
        inner(X) :- lemma(X).
        lemma(X) :- seed(X).
    """, stated="base")
    calc, root = pack.calculus, ("goal", "claim")
    plan = tuple(calc.rules)
    d = build.derive(calc, plan, Random(0), build.Fresh(), root=root, max_depth=4)
    assert d is not None and d.links
    proof = analyze(calc, d.premises, root, pack.universe([*d.premises, root]))
    assert proof.depth == 4
    for script in (None, d.steps):
        assert build.derive(calc, plan, Random(0), build.Fresh(), root=root, max_depth=3, script=script) is None


def test_unsatisfiable_link_search_respects_budget(monkeypatch):
    # Four producers can each fill five more slots. No producer can fill unreachable(X0).
    body = ", ".join([*(f"lemma(X{i})" for i in range(9)), "unreachable(X0)"])
    pack = from_datalog("link_budget_limit", f"""
        goal(X0) :- {body}.
        lemma(X) :- seed(X).
        unreachable(X) :- other_seed(X).
    """, stated="base")
    goal, lemma, _ = pack.calculus.rules
    unifiers = build.unifiers
    attempts = 0

    def count_lemma_attempts(a, b, *args):
        nonlocal attempts
        if isinstance(a, tuple) and a[0] == "lemma" and isinstance(b, tuple) and b[0] == "lemma":
            attempts += 1
        yield from unifiers(a, b, *args)

    monkeypatch.setattr(build, "unifiers", count_lemma_attempts)
    budget = 12
    d = build.derive(pack.calculus, (goal, lemma, lemma, lemma, lemma), FirstCandidateRandom(0), build.Fresh(),
                     ordered=True, budget=budget)
    assert d is None
    assert 4 < attempts <= budget  # The search reaches linking after the four lemma placements.


@pytest.fixture
def symmetric_lemma_calculus():
    binary, unary = ("Entity", "Entity"), ("Entity",)
    sig = Signature.of(sorts=[Sort("Entity")], symbols=[
        Symbol("goal", binary),
        Symbol("pair", binary, unordered=((0, 1),), stated=False),
        Symbol("tag", unary, stated=False),
        Symbol("consumer", binary, stated=False),
        Symbol("source", binary),
        Symbol("marker", unary),
        Symbol("evidence", binary),
    ])
    return Calculus([
        rule("replay", "(pair X Y), (pair A B), (tag X), (tag B) |- goal X Y"),
        rule("symmetric_merge", "(pair X Y), (pair Y X), (consumer X Y) |- goal X Y"),
        rule("reuse_merge", "(pair X X), (pair Y Y), (consumer X X) |- goal X Y"),
        rule("pair", "(source X Y) |- pair X Y"),
        rule("tag", "(marker X) |- tag X"),
        rule("consumer", "(pair X Y), (evidence X Y) |- consumer X Y"),
    ], sig)


def test_script_replay_tries_both_unifiers_of_a_symmetric_link(symmetric_lemma_calculus):
    # Matching pair(A, B) to pair(a, b) needs B = a for the subsequent link to tag(a).
    script = [("replay", 0, (1, 1, 3, 3)), ("pair", 1, (5,)), ("tag", 3, (6,))]
    d = build.derive(symmetric_lemma_calculus, (), Random(0), build.Fresh(),
                     root=("goal", "a", "b"), script=script)
    assert d is not None and d.steps == script
    assert d.links == ((2, 1), (4, 3))
    assert set(d.premises) == {("source", "a", "b"), ("marker", "a")}


def test_symmetric_conclusions_cannot_collapse_into_one(symmetric_lemma_calculus):
    script = [("symmetric_merge", 0, (1, 2, 3)), ("pair", 1, (4,)), ("pair", 2, (5,)), ("consumer", 3, (1, 7))]
    assert build.derive(symmetric_lemma_calculus, (), Random(0), build.Fresh(), script=script) is None


def test_reused_entities_cannot_merge_ground_conclusions(symmetric_lemma_calculus):
    script = [("reuse_merge", 0, (1, 2, 3)), ("pair", 1, (4,)), ("pair", 2, (5,)), ("consumer", 3, (1, 7))]
    assert build.derive(symmetric_lemma_calculus, (), Random(0), build.Fresh(), script=script) is not None
    reuse = ({"Entity": ["same"]}, 1.0)
    assert build.derive(symmetric_lemma_calculus, (), Random(0), build.Fresh(), script=script, reuse=reuse) is None


def test_near_miss_can_restore_a_derived_only_chain():
    pack = from_datalog("derived_near_miss_limit", """
        goal(X) :- lemma(Y), related(Y, X).
        lemma(Y) :- stage(Y), badge(Y).
        stage(Y) :- seed(Y).
    """, stated="base")
    target = Target("entailment", tuple(pack.calculus.rules), distractors=Distractors(near_miss=1))
    inst = Synthesizer(pack, atlas=False).realize(target, Random(0))
    assert inst is not None and inst.near_miss_shortfall == 0
    (missing, aim), = inst.near_misses
    shown_support = [p for p in inst.premises if inst.roles[p] == "near_miss"]
    assert len(shown_support) == 2 and missing not in inst.premises
    assert not pack.entails(shown_support, aim)
    assert pack.entails([*shown_support, missing], aim)


def test_later_near_misses_leave_earlier_missing_facts_absent():
    pack = from_datalog("overlapping_miss_limit", """
        goal(X) :- lemma(X), consumer(X).
        consumer(X) :- lemma(X), left_evidence(X, Y), right_evidence(X, Z).
        lemma(X) :- source(X, Y).
    """, stated="base")
    target = Target("entailment", tuple(pack.calculus.rules), shared=(),
                    distractors=Distractors(near_miss=3, shared=1.0))
    inst = Synthesizer(pack, atlas=False).realize(target, Random(5))
    assert inst is not None and len(inst.near_misses) >= 2
    assert all(missing not in inst.premises for missing, _ in inst.near_misses)
