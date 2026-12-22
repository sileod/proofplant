# 🌱 proofplant: a controllable logical reasoning data generator with certified depth

[![arXiv](https://img.shields.io/badge/arXiv-2611.33303-b31b1b.svg)](https://arxiv.org/abs/2611.33303)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/sileod/proofplant/blob/main/LICENSE)

**proofplant is a Python library that generates synthetic logical reasoning problems for language models, and audits
existing reasoning benchmarks.** You choose the logic, the number of inference steps and the rules to exercise. You
get English problems, solver-checked labels, and a proof certificate that anyone can re-check.

- **Procedural generation in 23 logics**: propositional and first-order logic, syllogisms, modal logic, kinship,
  ordering, arithmetic, planning, zebra puzzles, state tracking, description logic and more.
- **Difficulty you can trust**: with `mandatory_steps=4`, *every* proof of the answer makes those four steps. No
  shortcut skips them.
- **Controllable generation**: choose the logic, depth, rules, label and distractors today. Steering whole datasets towards
  soft, combined preferences is in development and will come in a later release.
- **Exact labels** (entailment, contradiction, neutral), for pretraining and fine-tuning (SFT) data, as verifiable rewards in
  reinforcement learning (RLVR), or for evaluation.
- **Audits**: measure how much reasoning an existing problem really asks for, and whether a shortcut avoids it.

```bash
pip install proofplant
```

Paper: [Certify What You Plant: Shortcut-Free Proof Depth in Logical Reasoning Data](https://arxiv.org/abs/2611.33303).
This project was called `semforge` until December 2026. `import semforge` still works, with a warning.

[Quickstart](#quickstart) · [Logics](#logics) · [Audit a dataset](#audit-a-reasoning-dataset) ·
[Other generators](#how-is-it-different-from-other-reasoning-data-generators) · [Guarantees](#what-the-guarantees-cover) ·
[Citation](#citation)

## Quickstart

```python
import proofplant as pp

p = pp.generate("propositional", mandatory_steps=2, label="entailment", seed=3, distractors=0)
print(p.text)
print(p.mandatory_rules, p.proofs)
print(p.verify())        # [] = every claim re-checked by the independent checker
```

```
Tara drinks tea.
If Emma is happy, then Priya plays chess.
If Tara drinks tea, then Priya does not play chess.
Hypothesis: Emma is not happy.
Label: entailment
{'modus_ponens': 1, 'modus_tollens': 1} 1
[]
```

Every proof of the hypothesis must make both of those steps: none can be skipped by another route. That is
what `mandatory_steps` guarantees, relative to the logic's inference rules.
For a neutral problem, `mandatory_steps`, `proofs` and `depth` describe the problem with its withheld premises
restored (`p.scope == "counterfactual"`), and `p.proofs_exact` is False when proof enumeration hit its cap
(`proofs` is then a lower bound); `to_dict()` carries both fields.

To make sure problems exercise particular rules, pass `require_rules`: every problem then has a
mandatory step of one of them, so no proof avoids it (`pp.rules("modal")` lists a logic's rules):

```python
modal = {"necessity_elimination", "necessity_refutation", "impossibility_elimination", "possibility_introduction"}
p = pp.generate("modal", mandatory_steps=3, require_rules=modal)   # needs modal reasoning, certified
```

### Generate a dataset

A dataset is the same call with `n`. Leave `label` out to mix entailment, contradiction and neutral:

```python
import json
problems = pp.generate("monadic", mandatory_steps=4, n=1000, seed=0)
with open("monadic.jsonl", "w") as f:
    for i, p in enumerate(problems):
        f.write(json.dumps({"id": i, **p.to_dict()}) + "\n")
```

Every certificate can be re-checked on its own terms, without trusting the generator's code:

```bash
python -m proofplant.certcheck monadic.jsonl       # -> 0 certificate(s) failed
```

The CLI verifies the certificate's internal consistency against what the certificate itself carries: each
proof step, the claimed mandatory steps and premises, and the label queries evaluated over the certificate's
own countermodels — sharing no code with `proofplant.construct`. What it does not re-derive is the bind to
the stated problem (that the premises, rules and background mean what the pack says they mean); that check
needs the pack itself, via `proofplant.construct.queries.check_bound(cert, pack)`.

## Logics

`pp.LOGICS` lists all 23. Some generated examples, with two mandatory steps and no distractors (seed 3):

| logic | example (premises / hypothesis, all entailed) | mandatory steps |
|---|---|---|
| `propositional` | Tara drinks tea. If Emma is happy, then Priya plays chess. If Tara drinks tea, then Priya does not play chess. ⟹ *Emma is not happy.* | modus ponens, modus tollens |
| `monadic` (first-order, one-place predicates) | All felpuses are lorpuses. Either every belpus is a felpus or Bea is a rompus, or both. Bea is not a rompus. ⟹ *All belpuses are lorpuses.* | syllogism, disjunctive syllogism |
| `modal` (K; also `modal_s4`, `modal_nested`, `modal_hybrid`) | Both in every situation reachable from Quarry, the archive is sealed and in Calder, the bell rings. Dunmore is reachable from Quarry. ⟹ *In Dunmore, the archive is sealed.* | ∧-elimination, □-elimination |
| `order` | (transitivity, asymmetry) Sol is not taller than Tam. Either Pia is taller than Rue or Tam is shorter than Sol, or both. ⟹ *Rue is not taller than Pia.* | disjunctive syllogism, asymmetry |
| `arithmetic` | Bea has a higher score than Tia. Gus's score is 1 higher than Bea's. ⟹ *Gus has a higher score than Tia.* | gap, transitivity |
| `kinship` | (rules for parents, siblings, ancestors...) facts about a family ⟹ *Ben is not a grandparent of Suki.* | asymmetry, contrapositive |
| `planning` | a robot, rooms, doors and a sequence of moves ⟹ *At step 4, the robot is in the garden.* | blocked move ×2 |
| `grid` (zebra puzzles) | five houses, people, colours and clues ⟹ *The person in the red house is in the first house.* | left-of bound, only place left |
| `csp` | Either Mateo's house is white or Alice lives in the purple house, or both. Mateo and Lena live in houses of different colours. Alice does not live in the purple house. ⟹ *Lena does not live in the white house.* | disjunctive syllogism, inequality |
| `intervals` | The screening ends just as the banquet begins. The banquet ends before the concert begins. ⟹ *The concert does not end before the screening begins.* | meets-before, asymmetry |
| `description` (description logic) | Whenever someone knows a person who helps a third person, the first chases the third. Whenever someone feeds a person who visits a third person, the first knows the third. Otto visits Fred. Fred helps Sally. Stella feeds Otto. ⟹ *Stella chases Sally.* | chain ×2 |

Also `monadic_syllogistic` (instantiations and syllogisms only), `boxes` and `swaps` (state tracking), `propositional_iff`,
`description_eq`, `organization`, `relations` and `subtyping`. Most logics
produce a problem in about a second; `grid`, `boxes`, `propositional_iff` and the nested modal logics take seconds to a
minute, and `arithmetic` goes up to about 5 mandatory steps.

## Audit a reasoning dataset

Two levels, with different requirements.

**Premise level: no calculus, any dataset.** Give the premises and an entailment oracle (anything that says
whether a subset of premises still yields the label, e.g. a z3 call on the dataset's formulas). proofplant
enumerates the minimal premise sets:

```python
import z3
a, b, c = z3.Bools("a b c")
premises = [a, z3.Implies(a, b), z3.Implies(b, c), z3.Implies(a, c), c]

def entails(subset):
    s = z3.Solver(); s.add(*subset, z3.Not(c))
    return s.check() == z3.unsat

pp.audit_premises(premises, entails)
# {'supports': 3, 'min_support': 1, 'indispensable': [], 'never_needed': 0.0, ...}
```

Three different premise sets justify the label, the smallest has one premise, and no premise is needed by
all of them.

**Proof level: steps, relative to a logic's rules.** Write the problem in one of the logics' formulas:

```python
premises = ["a", ("->", "a", "b"), ("->", "b", "c"), ("->", "c", "d"), ("->", "d", "e"), ("->", "e", "f")]
pp.analyze("propositional", premises, "f")
# {'derivable': 'entailment', 'proofs': 42, 'mandatory_steps': 0, 'depth': 3, ...}
```

To check an advertised operator, name its rules: `families={"disjunction": {"disjunctive_syllogism",
"constructive_dilemma"}}` adds whether every proof needs one of them, even when no single step is
mandatory. Over a dataset, `pp.summarize` aggregates the per-problem results (and, given the dataset's
labels, how often they disagree with the derived label):

```python
results = [pp.analyze("propositional", p, h, families=fams) for p, h in problems]
pp.summarize(results, labels=gold)
# {'derivable': ..., 'mandatory_steps': ..., 'no_mandatory_step': ..., 'rule_in_every_proof': {...},
#  'family_in_every_proof': {'disjunction': 0.64}, 'label_disagreement': ...}
```

Our audits of ProofWriter, FLD×2, ZebraLogic, PlanBench, FOLIO, ProverQA and LogicGraph, and the training experiments of
the paper, are in the [v0.1.0 tag](https://github.com/sileod/proofplant/tree/v0.1.0).

## Why proofplant?

Logic datasets usually state how hard a problem is by the length of the proof they planted: "this problem
takes 5 steps". But a planted proof is only one proof. The audit above is a 5-step chain *a, a→b, …, e→f ⊢
f*: allow the rule that chains two implications, and it has 42 minimal proofs, none of whose steps is
needed by all of them. A model can solve it without making any particular step. Across published datasets,
some are as deep as they claim and others much less.

proofplant measures what a problem *requires*, and builds problems where what is planted is required. Its
atlas-guided backward construction algorithm avoids shortcuts using an atlas of shortcut patterns proved once per
logic, and certifies every output in full.

## How is it different from other reasoning data generators?

- **[ProofWriter](https://arxiv.org/abs/2012.13048), [FLD](https://github.com/hitachi-nlp/FLD) and similar deduction
  datasets** state difficulty by a proof they planted or found. proofplant checks what *every* proof needs, so the depth
  you ask for cannot be bypassed.
- **[Reasoning Gym](https://github.com/open-thought/reasoning-gym), [SynLogic](https://github.com/MiniMax-AI/SynLogic)
  and [reasoning-core](https://github.com/sileod/reasoning-core)** cover many tasks and check the answer. proofplant
  covers fewer kinds of problems, and also checks the reasoning the answer requires.
- **[ZebraLogic](https://arxiv.org/abs/2502.01100)-style puzzles** measure difficulty by puzzle size and solver conflicts. The `grid` logic counts the
  deductions a question needs.

Use proofplant when you need to control *which* reasoning a problem requires: depth generalization splits, rule-specific
training data, or benchmarks without shortcuts.

## What the guarantees cover

- **Labels** are exact relative to the logic's solver (z3).
- **Structure** (mandatory steps, proofs, depth) is exact relative to the logic's calculus over a bounded
  universe of formulas; calculi are ground and forward (no hypothetical steps). Adding rules can only make
  steps avoidable, never required, so a step found avoidable stays avoidable under any richer calculus.
- **Certificates** hold the proof, the mandatory steps and premises, the label as SMT queries and finite
  countermodels for neutral labels; `proofplant/certcheck.py` shares no code with the generator.
- **Difficulty for models** is measured, never certified.

## Going further

- **Finer targets** (proof shapes, several proofs, distractor types, deliberately bypassable steps):
  `proofplant.construct.target.Target` and `proofplant.construct.synth.Synthesizer`, which `pp.generate` wraps.
- **Your own logic**: a signature (symbols with z3 semantics and English templates) plus rules, about 50
  lines. Start from `proofplant/construct/packs/order.py` (small) or `packs/grid.py` (background facts), and
  validate it with `python -m proofplant.construct.check <name>`: every rule is proved sound by z3.
```
proofplant/api.py         generate, analyze, summarize, audit_premises, rules
proofplant/construct/     logics (packs/), calculus and analysis, atlas-guided backward construction, shortcut atlas
proofplant/certcheck.py   independent certificate checker
proofplant/core/          premise-level audits (minimal sufficient premise sets) and shared machinery
```

Development: `pip install -e '.[test]' && python -m pytest -q -m "not slow" tests` (about a minute).

## Citation

proofplant accompanies *Certify What You Plant: Shortcut-Free Proof Depth in Logical Reasoning Data*
([arXiv:2611.33303](https://arxiv.org/abs/2611.33303)). Version 0.2.0 is a research release: `generate`, `analyze`, `summarize`, `audit_premises` and the
certificate format are stable, internals may change.

```bibtex
@misc{juran2026certify,
  title  = {Certify What You Plant: Shortcut-Free Proof Depth in Logical Reasoning Data},
  author = {Juran, Baptiste and Kachler, Dimitri and Sileo, Damien},
  year   = {2026},
  eprint = {2611.33303},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url    = {https://arxiv.org/abs/2611.33303}
}
```

## License

Apache License 2.0 (see `LICENSE`).
