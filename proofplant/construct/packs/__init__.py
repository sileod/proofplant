"""Packs: one module per logic, each exposing PACK."""
from importlib import import_module

NAMES = ("propositional", "monadic", "csp", "modal", "modal_s4", "modal_nested", "modal_nested_s4", "modal_hybrid", "order", "grid", "kinship", "planning", "arithmetic", "boxes", "monadic_syllogistic", "intervals", "swaps", "description", "propositional_iff", "description_eq", "organization", "relations", "subtyping")
MODULES = {"kinship": "datalog", "organization": "datalog", "monadic_syllogistic": "monadic", "propositional_iff": "propositional",
           "description_eq": "description"}
ATTRIBUTES = {"monadic_syllogistic": "SYLLOGISTIC", "propositional_iff": "IFF", "description_eq": "EQ_PACK", "organization": "ORG_PACK"}  # default PACK  # packs declared in a module of another name


# world-construction strategies; a constructed domain is named constructed_<pack>[_<strategy>] ("plan" unsuffixed),
# so no pack name may end in one (here, not in domains: construct must not import its drivers)
STRATEGIES = ("plan", "shape", "forward", "model_first")

REGISTERED = {}  # packs defined outside proofplant (register), found by get() like the built-in ones


def register(pack, replace: bool = False):
    """Make a pack built outside proofplant (with `construct.pack.declare` or `packs.datalog.from_datalog`)
    available by name to everything that looks packs up: `get`, the constructed domain, `audit.source`
    ("constructed_<name>"), certificate checking. Built-in names cannot be taken, nor names ending in a strategy
    suffix such as "_shape". Returns the pack."""
    if pack.name in NAMES or (pack.name in REGISTERED and not replace and REGISTERED[pack.name] is not pack):
        raise ValueError(f"pack name {pack.name!r} is taken")
    if any(pack.name.endswith("_" + s) for s in STRATEGIES):
        raise ValueError(f"pack name {pack.name!r} ends in a strategy suffix ({', '.join(STRATEGIES)})")
    REGISTERED[pack.name] = pack
    return pack


def get(name: str):
    if name in REGISTERED:
        return REGISTERED[name]
    if name not in NAMES:
        raise KeyError(f"unknown pack {name!r}; known: {', '.join(NAMES + tuple(REGISTERED))}")
    module = import_module(f".{MODULES.get(name, name)}", __name__)
    return getattr(module, ATTRIBUTES.get(name, "PACK"))
