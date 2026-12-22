"""Validate a pack before generating from it: `python -m proofplant.construct.check [pack ...]`.

Per rule, over random single-rule derivations:
  sorts       the rule's metavariables have one sort each (no "X is a thing here and a class there")
  sound       the oracle accepts premises |- conclusion on every derivation (else the rule is wrong, or
              the oracle is: either way labels and structure would disagree)
  required    how often the rule is required when it was the one planned; 0 means a redundant calculus
              hides it (another rule always gives an alternative proof), so targets naming it cannot be met
  x2          how often a plan using it twice certifies two required uses (a lower number means
              other rules shortcut chains of it, e.g. Barbara replacing a second instantiation)
  bypass      how often its conclusion still follows from its premises without it: the rules that make
              it redundant are listed
Pack-wide: rendering ambiguity (two different formulas with the same sentence under one lexicon), and
surface forms that are not equivalent to the formula they render.
Exit status 1 on an unsound rule, a sort clash, a sampled derivation missing from the input
universe or an ambiguous sentence. Redundancy is reported, since it is a fact about the calculus (e.g. Barbara lets two instantiations be skipped), not an error.
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict

from .build import Fresh, derive
from .calculus import Calculus, analyze


def check_rule(pack, name, n, rng):
    calc, rule = pack.calculus, pack.calculus.rules[name]
    out = dict(rule=name, sorts="ok", n=0, unsound=[], underivable=[], required=0, bypass=0, bypassed_by=Counter(), x2=0, n2=0)
    try:
        pack.signature.infer([*rule.premises, rule.conclusion])
    except (ValueError, KeyError) as e:
        out["sorts"] = str(e)
    others = Calculus([r for r in calc.rules.values() if r.family != rule.family], pack.signature, closed=calc.closed)
    formulas = []
    sig = pack.signature
    gen = pack.generation
    ok = (lambda f: sig.term_depth(f) <= gen.term_nesting) if sig is not None and sig.has_terms else None
    universe_of = lambda d: pack.universe([*d.premises, d.conclusion])  # the production universe
    for i in range(n):
        d = derive(calc, [name], rng, Fresh(f"{name}{i}_"), admissible=ok, gen=gen)  # distinct constants across derivations
        if d is None:
            continue
        out["n"] += 1
        formulas += [*d.premises, *d.intermediates, d.conclusion]
        if not pack.entails(d.premises, d.conclusion):
            out["unsound"].append((d.premises, d.conclusion))
            continue
        universe = universe_of(d)
        a = analyze(calc, d.premises, d.conclusion, universe)
        if not a.derivable:
            out["underivable"].append((d.premises, d.conclusion))
        out["required"] += a.required_rules[rule.family] > 0
        alt = analyze(others, d.premises, d.conclusion, universe)
        if alt.derivable:
            out["bypass"] += 1
            out["bypassed_by"].update(set(alt.required_rules) or {"?"})
        d = derive(calc, [name, name], rng, Fresh(f"{name}{i}x_"), admissible=ok, gen=gen)
        if d is not None and pack.entails(d.premises, d.conclusion):
            universe = universe_of(d)
            a = analyze(calc, d.premises, d.conclusion, universe)
            if not a.derivable:
                out["underivable"].append((d.premises, d.conclusion))
            out["n2"] += 1
            out["x2"] += a.required_rules[rule.family] >= 2
    # Embed each distinct child under this root. A homogeneous chain can hide a missing intermediate.
    for child in sorted(calc.rules.keys() - {name}):
        d = derive(calc, [name, child], rng, Fresh("mixed_"), ordered=True, admissible=ok, gen=gen)
        if d is None:
            continue
        if not analyze(calc, d.premises, d.conclusion, universe_of(d)).derivable:
            out["underivable"].append((d.premises, d.conclusion))
    return out, formulas


RULE_RLIMIT = 100_000_000  # z3 resource units per rule-schema check, see prove_rule


def prove_rule(pack, rule) -> str:
    """Soundness of the rule schema itself, for every instance: premises ⊨ conclusion with each
    metavariable an unconstrained symbol of its sort (formula metavariables as atoms, which is sound for
    logics closed under uniform substitution; entity metavariables without unique names, since two may
    denote one object). "proved", "refuted" (some instance is unsound), "unknown" (z3 budget exhausted), or
    "n/a: ..." when the semantics cannot take symbolic arguments (e.g. computed from constant names).
    The budget is z3's deterministic resource limit, so the verdict does not depend on machine load; the
    costliest shipped rule uses about 11M units (grid naked_single), the limit is 100M, and a wall-clock timeout
    stays as a backstop."""
    import z3
    from .oracle import query
    from .terms import is_var

    def plain(x):  # metavariable ?A -> constant mv_A
        if is_var(x):
            return "mv_" + x[1:]
        return tuple(plain(a) if i else a for i, a in enumerate(x)) if isinstance(x, tuple) else x
    try:
        s = query(pack.signature, [plain(p) for p in rule.premises], plain(rule.conclusion), unique_names=False)
    except Exception as e:  # noqa: BLE001 -- semantics that need concrete constants
        return f"n/a: {type(e).__name__}"
    s.set("rlimit", RULE_RLIMIT)
    s.set("timeout", 300_000)
    r = s.check()
    return "proved" if r == z3.unsat else "refuted" if r == z3.sat else "unknown"


def interpreted_disagreements(pack, rng, cap=2000) -> list:
    """Facts on which an interpreted symbol's `holds` and its z3 semantics disagree: every argument tuple
    when there are at most `cap`, otherwise a sample of `cap`. Labels come from z3 and structure from
    `holds`, so the two must define one relation."""
    from itertools import product
    import z3
    from .oracle import query
    out = []
    sig = pack.signature
    for name, (holds, domains) in pack.calculus.background_set.interpreted.items():
        # an open sort is tried on a few constants of its lexicon, including a repeated one
        doms = []
        samples = {}
        for domain, sort in zip(domains, sig.symbols[name].args):
            lex = sig.sorts[sort].lexicon
            if domain is None and sort not in samples:
                samples[sort] = tuple(lex(rng, 4) if callable(lex) else lex[:4])
            doms.append(domain if domain is not None else samples[sort])
        tuples = list(product(*doms))
        for args in (tuples if len(tuples) <= cap else rng.sample(tuples, cap)):
            f = (name, *args)
            if query(pack.signature, [], f if holds(*args) else pack.negate(f)).check() != z3.unsat:
                out.append(f)
    return out


def oracle_agreement(pack, formulas, rng, n=200, max_premises=3) -> list:
    """Queries on which `pack.entails` and the signature's z3 semantics disagree: `n` random queries over
    `formulas` (1 to `max_premises` premises, the goal or its negation drawn from the same pool). `[]` for the
    reference oracle itself. A query either side leaves undecided is skipped. See `declare` for the contract."""
    from .oracle import Undecided, z3_entails
    if getattr(pack.entails, "semantics", None) is pack.signature or not formulas:
        return []
    ref, pool, out = z3_entails(pack.signature), sorted(set(formulas), key=repr), []
    for _ in range(n):
        premises = rng.sample(pool, min(len(pool), rng.randint(1, max_premises)))
        goal = rng.choice(pool)
        goal = pack.negate(goal) if rng.random() < 0.5 else goal
        try:
            a, b = pack.entails(premises, goal), ref(premises, goal)
        except Undecided:
            continue
        if a != b:
            out.append((premises, goal, a, b))
    return out


def render_errors(pack, formulas, rng, samples=5) -> list:
    """Exercise `pack.render` when a pack overrides the default Realizer."""
    if pack.realizer is not None or not formulas:
        return []
    bg = pack.signature.background_heads if pack.signature else ()
    pool = sorted({f for f in formulas if not (isinstance(f, tuple) and f[0] in bg)}, key=repr)
    if not pool:
        return []
    out = []
    for _ in range(samples):
        k = min(len(pool), rng.randint(1, 3))
        ps = rng.sample(pool, k)
        h = rng.choice(pool)
        try:
            res = pack.render(ps, h, rng)
            if not isinstance(res, tuple) or len(res) != 2:
                out.append(f"render must return (premises, hypothesis), got {type(res).__name__}")
                continue
            premises_text, hyp_text = res
            if not isinstance(hyp_text, str) or not (isinstance(premises_text, str) or
                                                    (isinstance(premises_text, (list, tuple))
                                                     and all(isinstance(x, str) for x in premises_text))):
                out.append(f"render returned invalid text types: ({type(premises_text).__name__}, {type(hyp_text).__name__})")
        except Exception as e:  # noqa: BLE001
            out.append(f"render raised {type(e).__name__}: {e}")
    return out


def ambiguities(pack, formulas, rng, tries=3):
    """Sentences that realize two different formulas under one shared lexicon."""
    from .realize import Realizer
    if pack.realizer is None:
        return {}
    real = Realizer(pack.signature, wording=pack.wording)  # the pack's own words, without its theory names
    bg = pack.signature.background_heads
    formulas = sorted({f for f in formulas if not (isinstance(f, tuple) and f[0] in bg)}, key=repr)  # never rendered
    while True:
        try:
            lex = real.lexicon(formulas, rng)
            break
        except ValueError:  # more constants than a sort's lexicon: check fewer formulas
            formulas = formulas[:len(formulas) // 2]
    seen = defaultdict(set)
    for f in formulas:
        for _ in range(tries):
            seen[real.sentence(f, lex, rng)].add(f)
    return {s: fs for s, fs in seen.items() if len(fs) > 1}


def unfaithful_surfaces(pack, formulas):
    """Formulas whose rendered form for some role is not equivalent to them under the pack's oracle."""
    bad = []
    for f in sorted(set(formulas), key=repr):
        for role in ("premise", "hypothesis"):
            g = pack.surface(f, role)
            if g != f and not (pack.entails([f], g) and pack.entails([g], f)):
                bad.append((role, f, g))
    return bad


def background_unentailed(pack, timeout_ms: int = 2000) -> tuple:
    """(refuted, unknown): background facts the theory's z3 axioms do not entail (z3 found a countermodel),
    and facts z3 could not settle in `timeout_ms`. The calculus adds every Signature.background fact to each
    closure and z3 sees only Signature.axioms, so a refuted fact makes the two engines disagree (the calculus
    derives what z3 refutes). The rule: the axioms must entail the background.

    Each fact is judged by the ordinary query (`oracle.query`, unique names over that fact's constants). A
    single query over all facts without unique names comes first: when it is unsat, every per-fact query is
    too (they only add constraints), so the per-fact loop runs only when that shortcut fails."""
    import z3
    from .oracle import Model, limit, query
    sig, facts = pack.signature, list(pack.signature.background)
    if not facts:
        return [], []
    m = Model(sig, facts)
    w = z3.Const("_actual", m.sort(sig.world)) if sig.world else None
    s = limit(z3.Solver(), timeout_ms * 10)
    s.add(*m.axioms(unique_names=False), z3.Not(z3.And([m.formula(f, w) for f in facts])))
    if s.check() == z3.unsat:
        return [], []
    refuted, unknown = [], []
    for f in facts:
        r = limit(query(sig, [], f), timeout_ms).check()
        if r == z3.sat:
            refuted.append(f)
        elif r != z3.unsat:
            unknown.append(f)
    return refuted, unknown


def _pct(a, b):
    return f"{a / b:.0%}" if b else "-"


def check(pack, n=20, seed=0, out=sys.stdout):
    """True when the pack passes. A refuted rule schema fails it; schemas z3 could not settle ("unknown",
    "n/a") are listed but do not fail it, since sampled instances still check each rule."""
    rng, ok, pool, unproved = random.Random(seed), True, [], {}
    print(f"pack {pack.name}: {len(pack.calculus.rules)} rules, {len(pack.signature.symbols)} symbols, "
          f"{len(pack.signature.sorts)} sorts", file=out)
    print(f"  {'rule':28} {'sorts':6} {'sound':>7} {'schema':>9} {'required':>9} {'x2':>5} {'bypass':>7}  bypassed by", file=out)
    for name in sorted(pack.calculus.rules):
        r, formulas = check_rule(pack, name, n, rng)
        pool += formulas
        k = max(r["n"], 1)
        schema = prove_rule(pack, pack.calculus.rules[name])
        ok &= r["sorts"] == "ok" and not r["unsound"] and r["n"] > 0 and schema != "refuted"
        unproved.update({name: schema} if schema not in ("proved", "refuted") else {})
        print(f"  {name:28} {'ok' if r['sorts'] == 'ok' else 'CLASH':6} "
              f"{r['n'] - len(r['unsound'])}/{r['n']:<4} {schema[:9]:>9} {r['required'] / k:>8.0%} {_pct(r['x2'], r['n2']):>5} {r['bypass'] / k:>7.0%}  "
              f"{', '.join(sorted(r['bypassed_by'])) or '-'}", file=out)
        if schema == "refuted":
            print("    UNSOUND SCHEMA: some instance of the rule is invalid", file=out)
        if r["sorts"] != "ok":
            print(f"    sort clash: {r['sorts']}", file=out)
        for p, c in r["unsound"][:2]:
            print(f"    UNSOUND: {p} |- {c}", file=out)
        for p, c in r["underivable"][:2]:
            print(f"    UNDERIVABLE in the input universe: {p} |- {c}", file=out)
        ok &= not r["underivable"]
        if r["n"] == 0:
            print("    could not derive any instance", file=out)
        elif r["required"] == 0:  # not a failure: a composite rule kept on purpose is a one-rule shortcut
            print(f"    NEVER REQUIRED: a composite of {', '.join(sorted(r['bypassed_by']))}", file=out)
    amb = {}
    for _ in range(5):
        amb.update(ambiguities(pack, rng.sample(pool, min(len(pool), 12)), rng))  # within lexicon sizes
    rerr = render_errors(pack, pool, rng)
    print(f"  rendering: {len(amb)} ambiguous sentences"
          + (f", {len(rerr)} custom render errors" if pack.realizer is None else ""), file=out)
    for s, fs in list(amb.items())[:3]:
        print(f"    {s!r} <- {sorted(fs, key=repr)}", file=out)
    for err in rerr[:3]:
        print(f"    RENDER ERROR: {err}", file=out)
    hyps = pool + [pack.negate(f) for f in pool]  # hypotheses are also negated for contradictions
    bad = unfaithful_surfaces(pack, hyps)
    print(f"  surface forms: {sum(pack.surface(f, 'hypothesis') != f for f in set(hyps))} rewritten, "
          f"{len(bad)} not equivalent", file=out)
    for role, f, g in bad[:3]:
        print(f"    {role}: {f} -> {g}", file=out)
    if unproved:
        print(f"  schemas not proved for every instance: {unproved}", file=out)
    wrong = interpreted_disagreements(pack, rng)
    if pack.calculus.background_set.interpreted:
        print(f"  interpreted symbols: {len(wrong)} facts where holds and z3 disagree", file=out)
    for f in wrong[:3]:
        print(f"    {f}", file=out)
    unentailed, unsettled = background_unentailed(pack)
    if pack.signature.background:
        print(f"  background: {len(unentailed)} of {len(pack.signature.background)} facts refuted by the z3 "
              f"axioms, {len(unsettled)} unsettled", file=out)
    for f in unentailed[:3]:
        print(f"    REFUTED: {f}", file=out)
    for f in unsettled[:3]:
        print(f"    unsettled: {f}", file=out)
    disagree = oracle_agreement(pack, pool, rng)
    if getattr(pack.entails, "semantics", None) is not pack.signature:
        print(f"  oracle: {len(disagree)} queries where the pack's entails and z3 disagree", file=out)
    for ps, g, a, b in disagree[:3]:
        print(f"    {ps} |- {g}: pack {a}, z3 {b}", file=out)
    return ok and not amb and not rerr and not bad and not wrong and not unentailed and not disagree


def main(argv=None):
    from .packs import NAMES, get
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("packs", nargs="*", default=list(NAMES))
    ap.add_argument("-n", type=int, default=20, help="derivations per rule")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    ok = all([check(get(p), args.n, args.seed) for p in args.packs])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
