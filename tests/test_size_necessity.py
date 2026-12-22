import random

import pytest

from proofplant.construct.calculus import analyze
from proofplant.construct.packs import get
from proofplant.construct.synth import Synthesizer
from proofplant.construct.target import Target


def test_transitive_chains_need_size_necessity():
    """A < B < C < D can be proved through either middle lemma: no step is mandatory, yet no proof is
    shorter and every premise is needed. Step necessity cannot build it; size necessity can."""
    pack, rules = get("order"), ("taller_transitive", "taller_transitive", "taller_transitive")
    rng = random.Random(0)
    assert Synthesizer(pack).realize(Target("entailment", rules), rng) is None
    syn = Synthesizer(pack)
    built = [syn.realize(Target("entailment", rules, necessity="size"), rng) for _ in range(5)]
    assert all(built)
    for inst in built:
        a = inst.analysis
        assert a.size == 3 and a.n_proofs > 1  # regrouped, never shorter
        assert {p for p, r in inst.roles.items() if r == "proof"} <= a.mandatory_premises


def test_necessity_values():
    with pytest.raises(ValueError):
        Target("entailment", ("taller_transitive",), necessity="weak")
    with pytest.raises(ValueError):
        Target("entailment", ("taller_transitive",), necessity="size", exposed=1)


def test_world_accepts_size_necessity():
    pack = get("order")
    target = Target(None, ("taller_transitive",) * 2, necessity="size")
    world = Synthesizer(pack).world(random.Random(0), target=target)
    assert world is not None
    analysis = analyze(pack.calculus, world.premises, world.goal, pack.universe([*world.premises, world.goal]))
    assert analysis.exact and analysis.size == 2
    assert not analysis.mandatory_steps
