# Notes for coding agents

This file is for AI coding assistants (and humans) working on proofplant. Read README.md first for what the
library does.

## Commands

```bash
pip install -e '.[test]'
python -m pytest -q -m "not slow" tests            # quick suite, about a minute; keep it green
python -m pytest -q tests/test_api.py              # the public API
python -m proofplant.construct.check <logic>         # validate a logic after touching it (soundness, requiredness, rendering)
```

## Where things are

- `proofplant/api.py`: the public API (`generate`, `analyze`, `summarize`, `audit_premises`, `Problem`). Keep it small and stable;
  it wraps the machinery below.
- `proofplant/construct/signature.py`: the DSL (sorts, symbols, rule schemas, semantics, English templates).
- `proofplant/construct/packs/<logic>.py`: one module per logic, registered in `packs/__init__.py`.
  A new logic starts from `packs/order.py` (small) or `packs/grid.py` (background facts).
- `proofplant/construct/calculus.py`: closure and `Analysis` (mandatory steps and premises, topology, proofs).
- `proofplant/construct/build.py`, `synth.py`, `atlas.py`: atlas-guided backward construction (certification,
  shortcut atlas and nogood learning).
- `proofplant/certcheck.py`: the independent certificate checker.
- The dataset audits and training runs of the paper are in the `v0.1.0` tag.

## Invariants (do not break)

1. **The checker stays independent.** `proofplant/certcheck.py` must not import from `proofplant.construct`
   or share helpers with it. A bug in the generator must not be able to make a false certificate pass.
2. **Labels come from the solver, structure from the calculus.** Never derive a label from the calculus
   or from construction intent. A query the solver cannot settle raises `Undecided` and the problem is
   dropped, never guessed.
3. **Every output is certified in full.** Atlas pruning is an optimization; it may reject valid
   placements but must never be the reason an instance is accepted.
4. **Rules are sound.** A rule added to a logic must pass `python -m proofplant.construct.check <logic>`
   (proved for every instance by z3, or reported as not provable).
5. **Builds are deterministic** for a given seed and code version. Do not introduce unseeded randomness or
   iteration over unordered sets where order affects output.
6. **Claims are relative to a calculus.** Mandatory steps, depth and topology are defined relative to a
   logic's rules; do not describe them as absolute properties in docs or output.

## Conventions

- Python 3.10+, standard library plus z3 for the core; do not add dependencies.
- Add or update a test with every behavioural change; prefer small instances that run in seconds.
- Keep docstrings concrete: what is computed and relative to what.
