"""A custom `Pack.entails` is an accelerator of the signature's z3 semantics."""
import dataclasses
import random

import pytest

from proofplant.construct.check import oracle_agreement
from proofplant.construct.oracle import z3_entails
from proofplant.construct.packs import get
from proofplant.construct.synth import Synthesizer, Target, label_evidence


def _atoms(f):
    return {f} if isinstance(f, str) else set().union(*map(_atoms, f[1:]))


def _custom(kind):
    """Two oracles that break the contract: one knows an extra law (any premise atom entails any atom), one
    forgets entailments from more than three premises."""
    pack = get("propositional")
    z3e = z3_entails(pack.signature)
    if kind == "stronger":
        def entails(ps, g):
            return z3e(ps, g) or (isinstance(g, str) and any(isinstance(p, str) for p in ps))
    else:
        def entails(ps, g):
            return len(ps) <= 3 and z3e(ps, g)
    return dataclasses.replace(pack, name=f"propositional_{kind}", entails=entails)


def _pool(pack, rng):
    return sorted({f for _ in range(40) for w in [Synthesizer(pack).world(rng, 2)] if w for f in w.premises}, key=repr)


def test_the_reference_oracle_is_not_compared_with_itself():
    pack = get("propositional")
    assert oracle_agreement(pack, _pool(pack, random.Random(0)), random.Random(0)) == []


@pytest.mark.parametrize("kind", ["stronger", "weaker"])
def test_an_oracle_breaking_the_contract_fails_the_agreement_check(kind):
    pack = _custom(kind)
    pool = _pool(get("propositional"), random.Random(0))
    bad = oracle_agreement(pack, pool, random.Random(0), n=300, max_premises=5)
    assert bad and all(a != b for _, _, a, b in bad)


@pytest.mark.parametrize("kind", ["stronger", "weaker"])
def test_generation_never_certifies_a_label_z3_does_not_give(kind):
    pack, ref = _custom(kind), get("propositional")
    syn, rng, made = Synthesizer(pack), random.Random(0), 0
    for _ in range(30):
        label = rng.choice(("entailment", "contradiction", "neutral"))
        inst = syn.realize(Target(label, syn.sample_plan(rng, 2)), rng)
        if inst is None:
            continue
        made += 1
        assert ref.label(inst.premises, inst.hypothesis) == inst.label
    assert made


def test_label_evidence_refuses_a_pack_without_signature():
    pack = dataclasses.replace(get("propositional"), signature=None)
    with pytest.raises(ValueError, match="no signature"):
        label_evidence(pack, ["p"], "q", "neutral")
