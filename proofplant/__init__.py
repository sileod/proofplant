"""proofplant: generate and audit logical reasoning data with certified proof structure.

  generate, analyze, summarize, audit_premises, rules, register_pack, LOGICS, Problem
            the public API (proofplant.api)

  core      domain-independent machinery: premise lattices (MARCO), provenance chase, dependency patterns
            and the edits that diversify them, certified variation, reasoner ladders, generation stats
"""
from .core.lattice import Oracle, deletion, enumerate_lattice, minimum_support, necessary, quickxplain
from .core.provenance import IncompleteProvenance, Provenance, logic_depth_provenance, provenance_chase

_API = {"LOGICS", "GenerationError", "Problem", "analyze", "audit_premises", "generate", "register_pack", "rules", "summarize"}


def __getattr__(name):  # the public API, imported on first use (keeps `python -m proofplant.certcheck` clean)
    if name in _API:
        from . import api
        return getattr(api, name)
    raise AttributeError(f"module 'proofplant' has no attribute {name!r}")
