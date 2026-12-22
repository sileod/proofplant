"""Public observations and a suggested question. Models, when supplied, are private witnesses."""
from dataclasses import dataclass
from typing import Optional

from .terms import canonical

TIE_BREAK_LIMIT = 5040


def term(value):
    if isinstance(value, (tuple, list)):
        return tuple(map(term, value))
    return value


@dataclass(frozen=True)
class World:
    premises: tuple
    goal: object
    models: tuple = ()
    source: str = "supplied"
    cell: Optional[tuple] = None  # the archive cell credited when a steered source built it (planted goal)
    evidence: Optional[dict] = None  # a certificate for the goal when no C_0 proof exists (discharge.certificate)
    selection: Optional[dict] = None  # the draw that chose this world, if a source selects among several

    def __post_init__(self):
        object.__setattr__(self, "premises", tuple(map(term, self.premises)))
        object.__setattr__(self, "goal", term(self.goal))
        object.__setattr__(self, "models", tuple(self.models))

    @classmethod
    def from_instance(cls, instance, source="synthesizer"):
        """Only the visible context crosses the boundary, including for neutral problems."""
        return cls(instance.premises, instance.hypothesis, source=source)


def _shape(f):
    if isinstance(f, str):
        return "_"
    return (f[0], *map(_shape, f[1:]))


def _rename(f, m):
    if isinstance(f, str):
        return m[f]
    return (f[0], *(_rename(x, m) for x in f[1:]))


def _occur(f, in_goal, occ, unordered):
    """Record one entry per occurrence of a name in f: (in_goal, head, position, enclosing shape, siblings).
    Positions inside an unordered argument group are reported as the group's first position."""
    if isinstance(f, str):
        occ.setdefault(f, []).append((in_goal, None, None, "_", ()))
        return
    pos = {i: min(g) for g in unordered.get(f[0], ()) for i in g}
    sibs = tuple(sorted((pos.get(i, i), x) for i, x in enumerate(f) if i and isinstance(x, str)))
    shape = _shape(f)
    for k, (i, x) in enumerate(sibs):
        occ.setdefault(x, []).append((in_goal, f[0], i, shape, sibs[:k] + sibs[k + 1:]))
    for x in f[1:]:
        if isinstance(x, tuple):
            _occur(x, in_goal, occ, unordered)


def _refine(occ, colour):
    """Refine a colouring (name -> int) by occurrence records and sibling colours until no class splits.
    Colours are renumbered by the sorted signatures, which mention only heads, positions and colours, so the
    result does not depend on how the names are spelled."""
    while True:
        sig = {n: (colour[n], tuple(sorted(repr((r[:4], tuple(sorted((j, colour[m]) for j, m in r[4]))))
                                           for r in recs))) for n, recs in occ.items()}
        rank = {v: i for i, v in enumerate(sorted(set(sig.values()), key=repr))}
        refined = {n: rank[v] for n, v in sig.items()}
        if len(rank) == len(set(colour.values())):
            return refined
        colour = refined


def _order(x):
    """Total order on formula forms: agrees with `<` wherever `<` is defined (str with str, number with number,
    tuple with tuple elementwise), and also orders a name against a compound term, which `<` cannot."""
    if isinstance(x, tuple):
        return (2, tuple(_order(y) for y in x))
    if isinstance(x, str):
        return (1, x)
    if isinstance(x, (int, float)):
        return (0, x)
    return (3, repr(x))


class _Budget(Exception):
    pass


def world_key(premises, goal, unordered: Optional[dict] = None, fixed=(), groups: Optional[dict] = None) -> tuple:
    """Canonical form of (premises, goal) under bijective renaming of names, premise order, premise
    duplication and, given `unordered` (head -> argument groups, as in terms.canonical), the order of
    arguments inside an unordered group: two worlds share a key iff one is such a renaming of the other.
    Tuple heads and the names in `fixed` (constants with a fixed meaning) are never renamed. With `groups`
    (name -> group label) the renaming may map a name only to a name of the same group: the label enters
    the initial colouring, so a grouped name never maps to an ungrouped one, and two groups never mix.

    Names are coloured by their occurrences and refined; while a colour class has several names, each of
    them is individualized in turn and the colouring refined again (individualization-refinement), and the
    key is the smallest renamed (goal, sorted premises) over all leaves. Past TIE_BREAK_LIMIT leaves the
    first colour order is kept and the key is prefixed "approx": it may then differ for two worlds that
    differ only by renaming."""
    unordered = unordered or {}
    groups = groups or {}
    tag = {g: i for i, g in enumerate(sorted(set(groups.values())))}
    # a fixed name becomes a nullary head no symbol can have (heads are never renamed), so it cannot collide
    # with a genuine nullary application ("lit",)
    pin = lambda f: (f"\x00{f}",) if isinstance(f, str) and f in fixed else f if isinstance(f, str) \
        else (f[0], *map(pin, f[1:]))
    ps = sorted({canonical(pin(p), unordered) for p in premises}, key=repr)
    goal = canonical(pin(goal), unordered)
    occ = {}
    _occur(goal, True, occ, unordered)
    for p in ps:
        _occur(p, False, occ, unordered)

    def form(colour):
        # a grouped name is renamed to a token carrying its group, so a group never maps to another group
        # or to a plain name (colour values alone are per-world ranks and would not tell them apart)
        m = {n: (f"g{tag[groups[n]]}_{i}" if n in groups else f"n{i}")
             for i, n in enumerate(sorted(colour, key=lambda n: (colour[n], repr(n))))}
        g = canonical(_rename(goal, m), unordered)
        renamed = {canonical(_rename(p, m), unordered) for p in ps}
        return g, tuple(sorted(renamed, key=lambda p: (repr(_shape(p)), repr(p))))

    leaves, best = [0], []

    def search(colour):
        colour = _refine(occ, colour)
        classes = {}
        for n, c in colour.items():
            classes.setdefault(c, []).append(n)
        cell = min((c for c, ns in classes.items() if len(ns) > 1), default=None)
        if cell is None:
            leaves[0] += 1
            if leaves[0] > TIE_BREAK_LIMIT:
                raise _Budget
            f = form(colour)
            if not best or _order(f) < _order(best[0]):
                best[:] = [f]
            return
        for n in sorted(classes[cell], key=repr):
            search({m: 2 * c + (m != n) for m, c in colour.items()})

    start = {n: tag[groups[n]] + 1 if n in groups else 0 for n in occ}
    try:
        search(start)
    except _Budget:
        return ("approx", *form(_refine(occ, start)))
    return best[0]
