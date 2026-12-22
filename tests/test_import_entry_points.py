"""Every proofplant module imports on its own, in a fresh interpreter.

An import cycle between packages (e.g. construct.heads -> tasks.proof -> construct) only fails for the entry point
that closes it, so each module is the first import of its own process. Missing optional third-party packages skip.
"""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULES = sorted(".".join(p.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__")
                 for p in (ROOT / "proofplant").rglob("*.py"))
SCRIPT = """
import importlib, sys
try:
    importlib.import_module(sys.argv[1])
except ModuleNotFoundError as e:
    if (e.name or "").split(".")[0] == "proofplant":
        raise
    sys.exit(3)
"""


@pytest.mark.parametrize("module", MODULES)
def test_module_imports_first(module):
    run = subprocess.run([sys.executable, "-c", SCRIPT, module], cwd=ROOT, capture_output=True, text=True,
                         timeout=120)
    if run.returncode == 3:
        pytest.skip(f"{module}: optional dependency missing")
    assert run.returncode == 0, run.stderr[-2000:]


CONSTRUCT_SCRIPT = """
import importlib, sys
from pathlib import Path
for p in sorted(Path("proofplant/construct").rglob("*.py")):
    importlib.import_module(".".join(p.with_suffix("").parts).removesuffix(".__init__"))
loaded = [m for m in sys.modules if m.startswith("proofplant.tasks")]
assert not loaded, f"construct pulled in the task drivers: {loaded}"
"""


def test_construct_imports_no_task_driver():
    """The proof head's problem machinery lives in construct (proof_problem), so importing every
    construct module loads no proofplant.tasks module (the layering the design audit checks)."""
    run = subprocess.run([sys.executable, "-c", CONSTRUCT_SCRIPT], cwd=ROOT, capture_output=True, text=True,
                         timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr[-2000:]
