"""Pack semantics regressions: each case was satisfiable before its fix."""
from proofplant.construct.packs import arithmetic, boxes, planning


def _inconsistent(pack, premises, probe):
    return pack.entails(premises, probe) and pack.entails(premises, pack.negate(probe))


def test_arithmetic_scores_lie_in_range():
    premises = [("not", ("score", "ann", n)) for n in arithmetic.NUMS]
    assert _inconsistent(arithmetic.PACK, premises, ("score", "ann", "n0"))


def test_boxes_removal_needs_the_object_in_that_box():
    premises = [("in", "fish", "box1", "t0"), ("remove", "fish", "box0", "t0")]
    assert _inconsistent(boxes.PACK, premises, ("in", "fish", "box2", "t0"))


def test_planning_one_action_per_step():
    assert planning.PACK.entails([("wait", "t0")], ("not", ("move", "kitchen", "hall", "t0")))
    premises = [("wait", "t0"), ("move", "kitchen", "hall", "t0"), ("at", "study", "t0")]
    assert _inconsistent(planning.PACK, premises, ("at", "attic", "t0"))
    assert planning.PACK.entails([("move", "kitchen", "hall", "t0")], ("not", ("move", "hall", "study", "t0")))
