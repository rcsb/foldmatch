"""P11 step 5: library hygiene of the structural Stage 2 (``foldmatch.structural``; DESIGN W6, T-tests-parity §2.7).

* H1: importing the package and every module of it, in a fresh process, leaves the environment (thread variables
  included), threadpoolctl's thread counts, ``sys.path`` and the SIGALRM handler as they were; the package itself is
  a docstring (no imports: neither pyarrow nor the store).
* H2: while a pair is scored, inside a stage (patched to record ``threadpoolctl.threadpool_info()``), the scorer's
  one-thread regime is entered and numpy's BLAS runs at one thread; both are as before once scoring returns. Assembly
  path (:func:`~foldmatch.structural.assembly.score_assemblies`, stage ``stepone.step_one``) and chain path
  (:func:`~foldmatch.structural.chain.score_chains`, stage ``chain._score_pairs``). Only numpy's BLAS is asserted:
  scipy's own OpenBLAS escapes the limit and the engine never calls it (cKDTree uses no BLAS). Where threadpoolctl
  cannot see numpy's BLAS (Apple Accelerate) the BLAS half skips; the regime half runs everywhere.
* H3: an AST scan of ``src/foldmatch/structural``: no ``id(...)`` calls, no ``signal`` use, no writes to
  ``os.environ`` (or ``os.putenv``/``unsetenv``), no ``sys.path`` writes, no subprocess or ``os.system``-like call
  (no runtime compiler), no module-level ``threadpoolctl`` import.
"""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional
from unittest import mock

import numpy as np
import pytest

import foldmatch
import structure_assembly_cases as C

_SRC = str(Path(foldmatch.__file__).resolve().parent.parent)
_PACKAGE_DIR = Path(foldmatch.__file__).resolve().parent / "structural"
GOLDENS = Path(__file__).parent / "data" / "structure_assembly_goldens.npz"


# =====================================================================================================================
# H1: fresh-process imports
# =====================================================================================================================
_CHILD = r'''
import importlib, json, os, pkgutil, signal, sys

import foldmatch          # the top-level package first: its own import-time defaults are not this package's
import threadpoolctl


def state():
    pools = sorted((d.get("user_api"), d.get("internal_api"), d.get("filepath"), d.get("num_threads"))
                   for d in threadpoolctl.threadpool_info())
    return {"env": dict(os.environ), "pools": pools, "sys_path": list(sys.path),
            "sigalrm": repr(signal.getsignal(signal.SIGALRM))}


def import_all():
    import foldmatch.structural
    for info in pkgutil.iter_modules(foldmatch.structural.__path__):
        importlib.import_module("foldmatch.structural." + info.name)


def third_party(names):
    return [n for n in names if n.split(".")[0] not in sys.stdlib_module_names
            and n.split(".")[0] not in ("foldmatch", "threadpoolctl") and not n.startswith("_")]


if sys.argv[1] == "discover":
    before = set(sys.modules)
    import_all()
    print(json.dumps(third_party([n for n in sys.modules if n not in before])))
else:
    preload = json.loads(sys.argv[2])
    s0, before = state(), set(sys.modules)
    import foldmatch.structural
    package_new = sorted(set(sys.modules) - before)
    s1 = state()
    for name in preload:             # what the modules import, loaded first: their thread pools exist from here on
        try:
            importlib.import_module(name)
        except Exception:
            pass
    s2 = state()
    import_all()
    s3 = state()
    print(json.dumps({"package_new": package_new, "s0": s0, "s1": s1, "s2": s2, "s3": s3}))
'''


def _child(*args) -> str:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([_SRC] + [p for p in [os.environ.get("PYTHONPATH")] if p]),
               PYTHONDONTWRITEBYTECODE="1")
    run = subprocess.run([sys.executable, "-c", _CHILD, *args], env=env, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-4000:]
    return run.stdout.strip().splitlines()[-1]


@pytest.fixture(scope="module")
def imports():
    pytest.importorskip("threadpoolctl")
    preload = json.loads(_child("discover"))
    return json.loads(_child("check", json.dumps(preload)))


def _differences(a: dict, b: dict) -> dict:
    out = {}
    for key in a:
        if key == "env":
            ea, eb = a["env"], b["env"]
            changed = {k: (ea.get(k), eb.get(k)) for k in sorted(set(ea) | set(eb)) if ea.get(k) != eb.get(k)}
            if changed:
                out["env"] = changed
        elif a[key] != b[key]:
            out[key] = (a[key], b[key])
    return out


def test_h1_the_package_is_a_docstring(imports):
    """F12: ``import foldmatch.structural`` imports nothing else (neither pyarrow nor the store) and changes nothing."""
    assert imports["package_new"] == ["foldmatch.structural"]
    assert _differences(imports["s0"], imports["s1"]) == {}
    tree = ast.parse((_PACKAGE_DIR / "__init__.py").read_text())
    assert len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant)


def test_h1_importing_every_module_changes_no_process_state(imports):
    """Thread variables (the whole environment), threadpoolctl's pools and their counts, ``sys.path`` and the SIGALRM
    handler are the same before and after importing every module of the package."""
    assert imports["s2"]["pools"] is not None
    assert _differences(imports["s2"], imports["s3"]) == {}


# =====================================================================================================================
# H2: one BLAS thread inside scoring, restored after
# =====================================================================================================================
def _numpy_blas_threads(info) -> Optional[List[int]]:
    """The thread counts of numpy's own BLAS in a ``threadpool_info()`` list (entries under numpy's package or its
    ``.libs`` folder); None when threadpoolctl lists none (Apple Accelerate)."""
    root = str(Path(np.__file__).resolve().parent)
    counts = [d.get("num_threads") for d in info if d.get("user_api") == "blas"
              and str(Path(d.get("filepath", "")).resolve()).startswith((root + "/", root + ".libs/"))]
    return counts or None


class _Recorder:
    """A stage's stand-in: records the regime users and ``threadpool_info()`` (BI10), then runs the stage."""

    def __init__(self, stage):
        self.stage = stage
        self.inside = []

    def __call__(self, *args, **kwargs):
        import threadpoolctl
        from foldmatch.search import code_alignment
        self.inside.append((code_alignment._REGIME_USERS, threadpoolctl.threadpool_info()))
        return self.stage(*args, **kwargs)


def _scored(module, stage: str, score):
    """``(regime users before, recorder, regime users after, numpy BLAS before, after)`` of ``score()`` with
    ``module.stage`` recording; numpy's BLAS set to 2 threads around it, so that the restore is visible."""
    threadpoolctl = pytest.importorskip("threadpoolctl")
    from foldmatch.search import code_alignment
    rec = _Recorder(getattr(module, stage))
    with threadpoolctl.threadpool_limits(limits=2, user_api="blas"):
        users0, blas0 = code_alignment._REGIME_USERS, _numpy_blas_threads(threadpoolctl.threadpool_info())
        with mock.patch.object(module, stage, side_effect=rec):
            score()
        users1, blas1 = code_alignment._REGIME_USERS, _numpy_blas_threads(threadpoolctl.threadpool_info())
    assert rec.inside, f"{module.__name__}.{stage} was not called"
    return users0, rec, users1, blas0, blas1


def _assert_regime(scored):
    users0, rec, users1, _b0, _b1 = scored
    assert all(users > users0 for users, _info in rec.inside), "the stage ran outside the scorer's one-thread regime"
    assert users1 == users0


def _assert_numpy_blas(scored):
    _u0, rec, _u1, blas0, blas1 = scored
    if blas0 is None:
        pytest.skip("threadpoolctl cannot see numpy's BLAS here (Apple Accelerate): the regime test covers this "
                    "platform")
    for _users, info in rec.inside:
        assert _numpy_blas_threads(info) == [1] * len(blas0), info
    assert blas1 == blas0


@pytest.fixture(scope="module")
def system():
    from foldmatch.structural import system as S
    return S.get(S.DEFAULT_STRUCTURE_CODES)


@pytest.fixture(scope="module")
def cases():
    with np.load(GOLDENS, allow_pickle=False) as z:
        return C.build_cases(C.parse_from_npz(z))


@pytest.fixture(scope="module")
def assembly_records(fmsw_libs, cases):
    from foldmatch.structural import assembly

    def chain(c):
        n = len(c["row_ca"])
        res_id = np.zeros(n, dtype=np.int32)
        res_id[c["row_ca"] >= 0] = c["label_seq_id"]
        return assembly.AssemblyChain(name=c["chain"], copy=c["copy"], entity=c["entity"],
                                      entity_seq_id=c["entity_seq_id"], vector=c["vector"], row_ca=c["row_ca"],
                                      ca=c["ca"], res_id=res_id, ins_code=" " * n, codes=c["codes"], q16=c["q16"])
    return {cid: assembly.AssemblyRecord(cid, [chain(c) for c in cases[cid]]) for cid in ("G1", "G2")}


@pytest.fixture(scope="module")
def chain_pairs(fmsw_libs, cases):
    """``(query, targets)`` of the chain path: 2uzi A against the chains of G1 and G2 (itself included)."""
    from foldmatch.structural import chain

    def side(c):
        n = len(c["row_ca"])
        res_id = np.zeros(n, dtype=np.int64)
        res_id[c["row_ca"] >= 0] = c["label_seq_id"]
        return chain.ChainSide(row_ca=np.asarray(c["row_ca"], np.int64), ca=np.ascontiguousarray(c["ca"], np.float64),
                               keys=tuple((c["chain"], int(r), "") for r in res_id.tolist()))
    query = chain.ChainQuery(id="G2.A", q16=cases["G2"][0]["q16"], side=side(cases["G2"][0]))
    targets = [chain.ChainTarget(id=f"{cid}.{c['chain']}", codes=c["codes"], side=side(c))
               for cid in ("G1", "G2") for c in cases[cid]]
    return query, targets


@pytest.fixture(scope="module")
def assembly_scored(assembly_records, system):
    from foldmatch.structural import assembly, stepone
    q, t = assembly_records["G2"], [assembly_records["G1"], assembly_records["G2"]]
    with C.python_stages():
        return _scored(stepone, "step_one", lambda: assembly.score_assemblies(q, t, system))


@pytest.fixture(scope="module")
def chain_scored(chain_pairs, system):
    from foldmatch.structural import chain
    query, targets = chain_pairs
    return _scored(chain, "_score_pairs", lambda: chain.score_chains(query, targets, system))


def test_h2_assembly_scoring_runs_in_the_regime(assembly_scored):
    _assert_regime(assembly_scored)


def test_h2_assembly_scoring_runs_numpy_blas_at_one_thread(assembly_scored):
    _assert_numpy_blas(assembly_scored)


def test_h2_chain_scoring_runs_in_the_regime(chain_scored):
    """DESIGN §2.6 (W3): ``score_chains`` enters the one-thread regime itself."""
    _assert_regime(chain_scored)


def test_h2_chain_scoring_runs_numpy_blas_at_one_thread(chain_scored):
    _assert_numpy_blas(chain_scored)


# =====================================================================================================================
# H3: AST scan of the package
# =====================================================================================================================
_SUBPROCESS_MODULES = {"subprocess", "multiprocessing", "distutils", "setuptools", "ctypes.util"}
_OS_PROCESS_CALLS = {"system", "popen", "posix_spawn", "posix_spawnp", "fork", "forkpty", "spawnl", "spawnle",
                     "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe", "execl", "execle", "execlp",
                     "execlpe", "execv", "execve", "execvp", "execvpe", "putenv", "unsetenv"}
_MUTATORS = {"append", "insert", "extend", "remove", "pop", "clear", "update", "setdefault", "__setitem__",
             "__delitem__", "sort", "reverse", "popitem"}


def _dotted(node) -> Optional[str]:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return ".".join([node.id] + parts[::-1])
    return None


def _violations(tree: ast.AST, where: str) -> List[str]:
    out = []
    for node in ast.walk(tree):
        line = f"{where}:{getattr(node, 'lineno', '?')}"
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for name in names:
                if name.split(".")[0] == "signal":
                    out.append(f"{line} imports signal")
                if name in _SUBPROCESS_MODULES or name.split(".")[0] in _SUBPROCESS_MODULES:
                    out.append(f"{line} imports {name}")
        elif isinstance(node, ast.Call):
            name = _dotted(node.func)
            if name == "id":
                out.append(f"{line} calls id()")
            elif name and (name.split(".")[0] in _SUBPROCESS_MODULES or name.rsplit(".", 1)[0] in _SUBPROCESS_MODULES):
                out.append(f"{line} calls {name}()")
            elif name and name.split(".")[0] == "os" and name.split(".")[-1] in _OS_PROCESS_CALLS:
                out.append(f"{line} calls {name}()")
            elif name and name.rsplit(".", 1)[0] in ("os.environ", "sys.path") and name.rsplit(".", 1)[-1] in _MUTATORS:
                out.append(f"{line} calls {name}()")
        elif isinstance(node, ast.Attribute) and _dotted(node) and _dotted(node).startswith("signal."):
            out.append(f"{line} uses {_dotted(node)}")
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
            for target in targets:
                base = target.value if isinstance(target, ast.Subscript) else target
                if _dotted(base) in ("os.environ", "sys.path", "sys.meta_path", "sys.path_hooks"):
                    out.append(f"{line} writes {_dotted(base)}")
    for node in getattr(tree, "body", []):            # module level: threadpoolctl only inside a function
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(n.split(".")[0] == "threadpoolctl" for n in names):
                out.append(f"{where}:{node.lineno} imports threadpoolctl at module level")
    return out


def test_h3_the_scan_finds_what_it_looks_for():
    """The scan itself, on a module with every forbidden construct (and none of the allowed look-alikes)."""
    bad = "\n".join(["import signal", "import subprocess", "from multiprocessing import Pool", "import threadpoolctl",
                     "import os, sys", "x = id(object())", "signal.signal(14, None)", "os.environ['A'] = '1'",
                     "os.environ.update(A='1')", "del os.environ['A']", "os.putenv('A', '1')", "sys.path.insert(0, '')",
                     "sys.path = []", "sys.path[0] = ''", "os.system('gcc')", "subprocess.run(['cc'])"])
    found = _violations(ast.parse(bad), "m.py")
    assert sorted({int(v.split()[0].split(":")[1]) for v in found}) == [n for n in range(1, 17) if n != 5], found
    good = "\n".join(["import os, sys", "def f(store):", "    import threadpoolctl", "    v = os.environ.get('A')",
                      "    p = list(sys.path)", "    return store.id(3), f'{len(p)} id(s)'"])
    assert _violations(ast.parse(good), "m.py") == []


def test_h3_the_package_has_no_forbidden_construct():
    files = sorted(_PACKAGE_DIR.glob("*.py"))
    assert {"assembly.py", "chain.py", "search.py", "store.py", "mapper.py"} <= {p.name for p in files}
    found = [v for p in files for v in _violations(ast.parse(p.read_text(), filename=str(p)), p.name)]
    assert found == []
