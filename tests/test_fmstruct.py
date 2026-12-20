"""P11 step 2: the structural kernel library ``_fmstruct``.

* Goldens: every exported kernel function on the deterministic cases of ``tests/fmstruct_cases.py``, against the
  outputs of the research libraries the benchmarks ran (``tests/data/fmstruct_goldens.npz``, made on NERSC with
  ``work/p11/kernels/make_goldens.py``: gcc 14.3, Linux x86-64). Bit for bit on Linux x86-64; elsewhere the kernels'
  own libm calls (``pow``, ``atan2``, ``cos``, ``sin``) may round differently, so values are compared to a relative
  1e-12 and masks exactly.
* The vendored sources are the research bytes (VENDORED.md), the build uses the research flags, and the loader
  refuses a missing, stale or foreign library.
"""
import ctypes
import hashlib
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import fmstruct_cases
from foldmatch import _native
from foldmatch._native import build
from foldmatch.structural import native

GOLDENS = Path(__file__).parent / "data" / "fmstruct_goldens.npz"
GOLDENS_SHA256 = "a44799bb2c66e6dc96083e176dc2e9e73cff118880540d271258ea7d999cfe57"
EXACT = sys.platform.startswith("linux") and _native.normalized_machine() == "x86_64"


@pytest.fixture(scope="module")
def lib(fmsw_libs):
    return native.open_library()


# =====================================================================================================================
# goldens
# =====================================================================================================================
def test_goldens_file():
    assert hashlib.sha256(GOLDENS.read_bytes()).hexdigest() == GOLDENS_SHA256


def test_kernels_reproduce_the_research_libraries(lib):
    gold = np.load(GOLDENS)
    got = fmstruct_cases.run_cases(lib)
    assert sorted(got) == sorted(gold.files)
    for name in gold.files:
        want, have = gold[name], got[name]
        assert have.shape == want.shape and have.dtype == want.dtype, name
        if EXACT or want.dtype.kind in "biu":
            assert have.tobytes() == want.tobytes(), \
                f"{name}: {int((have != want).sum())} of {want.size} values differ from the research kernels"
        else:
            np.testing.assert_allclose(have, want, rtol=1e-12, atol=1e-12, err_msg=name)


def test_cases_are_deterministic(lib):
    a, b = fmstruct_cases.run_cases(lib), fmstruct_cases.run_cases(lib)
    assert all(a[k].tobytes() == b[k].tobytes() for k in a)


# =====================================================================================================================
# the library: identity, sources, build flags
# =====================================================================================================================
def test_library_identity(lib):
    info = lib.info()
    assert info["abi"] == native.ABI
    assert info["source_sha256"] == _native.fmstruct_source_sha256()
    for name, version in native.KERNEL_VERSIONS.items():
        assert getattr(lib, name)() == version
    assert lib.e0_tm_out_size() == ctypes.sizeof(native.TmOut)
    assert lib.lib.fmstruct_tm_out_size() == ctypes.sizeof(native.TmOut)       # fmstruct.c's copy of e0_tm_out
    with pytest.raises(AttributeError):
        lib.not_a_kernel


def test_vendored_sources_are_the_research_bytes():
    table = (_native.FMSTRUCT_DIR / "VENDORED.md").read_text()
    rows = dict(re.findall(r"^\| `([^`]+)` \| [^|]+ \| `([0-9a-f]{64})` \|", table, re.M))
    vendored = [f for f in _native.FMSTRUCT_SOURCE_FILES if f not in _native.FMSTRUCT_OWN_FILES]
    assert sorted(rows) == sorted(vendored)
    for name, sha in rows.items():
        assert hashlib.sha256((_native.FMSTRUCT_DIR / name).read_bytes()).hexdigest() == sha, name
    assert (_native.FMSTRUCT_DIR / "e0/tm_kernel.c").read_bytes() == \
        (_native.FMSTRUCT_DIR / "e1b/vendor/e0/tm_kernel.c").read_bytes()
    on_disk = sorted(str(p.relative_to(_native.FMSTRUCT_DIR)) for p in _native.FMSTRUCT_DIR.rglob("*.c"))
    assert on_disk == sorted(_native.FMSTRUCT_SOURCE_FILES)


def test_build_uses_the_research_flags(tmp_path):
    cmds = build.fmstruct_commands(tmp_path, tmp_path / "lib", cc="cc")
    units = [u for u, _ in _native.FMSTRUCT_UNITS]
    assert len(cmds) == len(units) + 1
    for cmd in cmds:
        for flag in ("-O2", "-std=c99", "-ffp-contract=off", "-fno-fast-math", "-fPIC"):
            assert flag in cmd
        assert not {"-O3", "-march=native", "-mfma", "-ffast-math", "-mavx2"} & set(cmd)
    tmc = next(c for c in cmds if c[-1].endswith("tmc_kernel_e1b.c"))
    assert "-De0_tm_score=fmstruct_tmc_e0_tm_score" in tmc
    sha = [c for c in cmds if any(a.startswith("-DFMSTRUCT_SOURCE_SHA256=") for a in c)]
    assert len(sha) == 1 and sha[0][-1].endswith("fmstruct.c")
    assert cmds[-1][-1] == "-lm" and "-shared" in cmds[-1]


def test_exports_each_kernel_once(lib):
    """The TMc unit's copy of E0's functions is renamed; E0's names resolve to the bounded unit's copy."""
    for name in native.SIGNATURES:
        assert hasattr(lib.lib, name)
    assert hasattr(lib.lib, "fmstruct_tmc_e0_tm_score")


# =====================================================================================================================
# refusals
# =====================================================================================================================
def test_missing_library_is_refused(tmp_path):
    with pytest.raises(native.FmstructError, match="not found"):
        native.open_library([tmp_path])


def test_stale_library_is_refused(lib, monkeypatch):
    monkeypatch.setattr(_native, "fmstruct_source_sha256", lambda source_dir=None: "0" * 64)
    with pytest.raises(native.FmstructError, match="stale"):
        native.open_library()


def test_foreign_library_is_refused(fmsw_libs, tmp_path):
    fmsw = _native.find_library(_native.machine_isas()[0])
    shutil.copy(fmsw, tmp_path / _native.fmstruct_library_filename())
    with pytest.raises(native.FmstructError, match="not a structural kernel library"):
        native.open_library([tmp_path], check_source=False)


def test_abi_mismatch_is_refused(lib, monkeypatch):
    monkeypatch.setattr(native, "ABI", native.ABI + 1)
    with pytest.raises(native.FmstructError, match="ABI"):
        native.open_library()


def test_another_abi_is_refused_whatever_it_exports(fmsw_libs, tmp_path):
    """A library of another ABI (e.g. the previous one, left by a checkout updated without a rebuild: it lacks the
    current exports) is refused for its ABI, before its exports are looked up."""
    src = tmp_path / "old.c"
    src.write_text(f"int fmstruct_abi(void) {{ return {native.ABI - 1}; }}\n")
    out = tmp_path / _native.fmstruct_library_filename()
    try:                                # current prebuilt libraries need no compiler (fmsw_libs); this test does
        cc = build.find_compiler()
    except build.NativeBuildError as e:
        if os.environ.get("FOLDMATCH_REQUIRE_NATIVE") == "1":
            pytest.fail(f"no C compiler: {e}")
        pytest.skip(f"no C compiler: {e}")
    subprocess.run([*shlex.split(cc), "-shared", "-fPIC", "-o", str(out), str(src)], check=True)
    with pytest.raises(native.FmstructError, match=f"has ABI {native.ABI - 1}, this FoldMatch declares {native.ABI}"):
        native.open_library([tmp_path], check_source=False)


def test_kernel_version_mismatch_is_refused(lib, monkeypatch):
    monkeypatch.setitem(native.KERNEL_VERSIONS, "d1x_version", 1)
    with pytest.raises(native.FmstructError, match="d1x_version"):
        native.open_library()


@pytest.mark.skipif(not hasattr(os, "register_at_fork"), reason="needs fork")
def test_a_child_forked_during_the_load_loads_the_library(lib, monkeypatch):
    """Another thread of the parent holds the lock while it loads the library: the child's copy stayed locked, and
    load() waited for it for ever."""
    monkeypatch.setattr(native, "_LOADED", None)
    with native._LOCK, warnings.catch_warnings():
        warnings.filterwarnings("ignore", r"This process \(pid=\d+\) is multi-threaded", DeprecationWarning)
        pid = os.fork()
        if pid == 0:                                       # never back to pytest; a load that waits is killed
            status = 1
            try:
                signal.signal(signal.SIGALRM, signal.SIG_DFL)
                signal.alarm(30)
                status = 0 if native.load().abi == native.ABI else 2
            finally:
                os._exit(status)
        assert os.waitpid(pid, 0)[1] == 0
