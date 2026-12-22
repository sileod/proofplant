"""Rows must not depend on when Python's cycle collector runs (it frees z3 terms, whose ids z3 then reuses, and
countermodels and certificate text follow those ids). Found 2026-12-11: closed-sort grounding kept its memo in a
reference cycle, so the same seed gave different swaps certificates after grid queries."""
import subprocess
import sys

SCRIPT = """
import gc, hashlib, json, sys
gc.set_threshold(int(sys.argv[1]))
from proofplant.construct.packs import get
from proofplant.api import generate
grid = get("grid")
for g in [("other", "h1", "h2")]:
    grid.entails((), g)
ps = generate("swaps", mandatory_steps=2, n=1, seed=0)
print(hashlib.sha1(json.dumps([p.certificate for p in ps], sort_keys=True, default=repr).encode()).hexdigest())
"""


def test_rows_do_not_depend_on_garbage_collection_timing():
    procs = {t: subprocess.Popen([sys.executable, "-c", SCRIPT, str(t)], stdout=subprocess.PIPE, text=True)
             for t in (10, 700)}  # collect often vs the default; in parallel
    out = {t: p.communicate(timeout=300)[0] for t, p in procs.items()}
    assert all(p.returncode == 0 for p in procs.values()) and out[10] == out[700]
