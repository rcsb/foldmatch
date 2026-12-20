"""Native Smith-Waterman kernel (``fmsw``): library discovery.

The kernel source lives in ``fmsw/fmsw.c``, ``fmsw/fmsw.h`` and ``fmsw/fmswi_body.h`` (the integer Smith-Waterman
template that ``fmsw.c`` includes twice). It is compiled into one shared library per
instruction set, named ``_fmsw_<isa><suffix>`` and loaded with ctypes by :mod:`foldmatch.search.swkern`:

==========  =====================  ======================================
ISA         built on               extra compile flags
==========  =====================  ======================================
``sse2``    x86_64                 none (the x86_64 baseline)
``avx2``    x86_64                 ``-mavx2`` (no ``-mfma``)
``neon``    aarch64 / arm64        none
``generic`` every platform         ``-DFMSW_GENERIC`` (vector extensions)
==========  =====================  ======================================

Every x86_64 library is compiled with ``-march=x86-64 -mtune=generic`` first, so a compiler that defaults to a newer
``-march`` cannot put AVX2 code into the sse2 or generic library (see :mod:`foldmatch._native.build`).

Structural kernels (``fmstruct``)
    The structural Stage 2 (:mod:`foldmatch.structural`) uses a second library, ``_fmstruct<suffix>``: the TM-score,
    bounded-search, polish, TMc and mapper kernels of the research pipeline, copied byte for byte into ``fmstruct/``
    (``FMSTRUCT_SOURCE_FILES``, provenance in ``fmstruct/VENDORED.md``) plus FoldMatch's own ``fmstruct/fmstruct.c``.
    One library per machine (scalar double code, no ISA variants), compiled with the research flags
    ``-O2 -std=c99 -ffp-contract=off -fno-fast-math`` (strict IEEE) and loaded by :mod:`foldmatch.structural.native`.

Wheels ship the libraries next to this file. Editable installs and source checkouts build them in place with
``python -m foldmatch._native.build`` (the libraries are gitignored). This module only locates files; it never
compiles and never imports numpy or torch.
"""
from __future__ import annotations

import hashlib
import platform
import sys
from pathlib import Path
from typing import Iterable, Optional, Tuple

NATIVE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = NATIVE_DIR / "fmsw"
SOURCE_FILES = ("fmsw.h", "fmsw.c", "fmswi_body.h")
ISAS = ("sse2", "avx2", "neon", "generic")

REBUILD_COMMAND = "python -m foldmatch._native.build"
REINSTALL_COMMAND = "pip install --no-cache-dir --force-reinstall --no-binary foldmatch foldmatch"


def library_suffix() -> str:
    """Shared-library suffix of this platform."""
    return ".dylib" if sys.platform == "darwin" else ".so"


def library_filename(isa: str) -> str:
    if isa not in ISAS:
        raise ValueError(f"unknown fmsw ISA {isa!r}; expected one of {', '.join(ISAS)}")
    return f"_fmsw_{isa}{library_suffix()}"


def normalized_machine(machine: Optional[str] = None) -> str:
    """``x86_64``, ``arm64`` or the raw lower-cased ``platform.machine()`` for anything else."""
    m = (machine or platform.machine() or "").lower()
    if m in ("x86_64", "amd64", "x64"):
        return "x86_64"
    if m in ("arm64", "aarch64", "armv8l", "arm64e"):
        return "arm64"
    return m


def machine_isas(machine: Optional[str] = None) -> Tuple[str, ...]:
    """The ISA libraries built (and loadable) on a machine, in dispatch-preference order."""
    m = normalized_machine(machine)
    if m == "x86_64":
        return ("sse2", "avx2", "generic")
    if m == "arm64":
        return ("neon", "generic")
    return ("generic",)


def find_library(isa: str, search_dirs: Optional[Iterable[Path]] = None) -> Optional[Path]:
    """Path of the ``isa`` library in ``search_dirs`` (default: this package directory), or None."""
    name = library_filename(isa)
    for d in (search_dirs if search_dirs is not None else (NATIVE_DIR,)):
        p = Path(d) / name
        if p.is_file():
            return p
    return None


def source_sha256(source_dir: Optional[Path] = None) -> Optional[str]:
    """sha256 identifying the kernel source: over each of ``SOURCE_FILES`` (in that order) the bytes
    ``<name> NUL <decimal size> NUL <content>``. The build injects it into the library (``fmsw_source_sha256()``);
    a library whose value differs from the tree's is stale. None when the source files are not present."""
    d = Path(source_dir) if source_dir is not None else SOURCE_DIR
    h = hashlib.sha256()
    for name in SOURCE_FILES:
        p = d / name
        if not p.is_file():
            return None
        data = p.read_bytes()
        h.update(name.encode("ascii") + b"\0" + str(len(data)).encode("ascii") + b"\0")
        h.update(data)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# the structural kernels (fmstruct)
# ---------------------------------------------------------------------------------------------------------------------
FMSTRUCT_DIR = NATIVE_DIR / "fmstruct"
#: Every source file of the fmstruct library (paths relative to ``fmstruct/``), in source-sha256 order.
FMSTRUCT_SOURCE_FILES = ("fmstruct.c", "assembly.c", "e0/tm_kernel.c", "e0/d1_seed_kernel.c", "e1/e1bounded.c", "e1/e1polish.c",
                         "e1b/tmc_kernel_e1b.c", "e1b/vendor/e0/tm_kernel.c", "d1x/d1x_kernel.c")
#: FoldMatch's own files among them; the others are the research kernels, byte for byte (fmstruct/VENDORED.md).
FMSTRUCT_OWN_FILES = ("fmstruct.c", "assembly.c")
#: The compilation units (each its own object file) and the extra macros of each. ``e1bounded.c`` and
#: ``tmc_kernel_e1b.c`` each include a copy of ``tm_kernel.c`` (as the research libraries were built), so the TMc
#: unit's copies of E0's seven exported functions are renamed to keep one definition of each name in the library.
FMSTRUCT_UNITS = (
    ("fmstruct.c", ()),
    ("assembly.c", ()),
    ("e1/e1bounded.c", ()),
    ("e1/e1polish.c", ()),
    ("e1b/tmc_kernel_e1b.c", tuple(f"-D{n}=fmstruct_tmc_{n}" for n in (
        "e0_tm_kernel_version", "e0_kabsch", "e0_tmscore8_search", "e0_params_final", "e0_params_search",
        "e0_tm_out_size", "e0_tm_score"))),
    ("e0/d1_seed_kernel.c", ()),
    ("d1x/d1x_kernel.c", ()),
)


def fmstruct_library_filename() -> str:
    return f"_fmstruct{library_suffix()}"


def find_fmstruct_library(search_dirs: Optional[Iterable[Path]] = None) -> Optional[Path]:
    """Path of the fmstruct library in ``search_dirs`` (default: this package directory), or None."""
    for d in (search_dirs if search_dirs is not None else (NATIVE_DIR,)):
        p = Path(d) / fmstruct_library_filename()
        if p.is_file():
            return p
    return None


def fmstruct_source_sha256(source_dir: Optional[Path] = None) -> Optional[str]:
    """sha256 identifying the fmstruct source (same construction as :func:`source_sha256`, over
    ``FMSTRUCT_SOURCE_FILES`` with their relative paths as names). Embedded in the library
    (``fmstruct_source_sha256()``). None when a source file is missing."""
    d = Path(source_dir) if source_dir is not None else FMSTRUCT_DIR
    h = hashlib.sha256()
    for name in FMSTRUCT_SOURCE_FILES:
        p = d / name
        if not p.is_file():
            return None
        data = p.read_bytes()
        h.update(name.encode("ascii") + b"\0" + str(len(data)).encode("ascii") + b"\0")
        h.update(data)
    return h.hexdigest()


def in_source_tree(native_dir: Optional[Path] = None) -> bool:
    """True for a source checkout or an editable install (``<root>/src/foldmatch/_native`` next to
    ``<root>/pyproject.toml``), False for an installed wheel."""
    src = Path(native_dir if native_dir is not None else NATIVE_DIR).parent.parent
    return src.name == "src" and (src.parent / "pyproject.toml").is_file()


def rebuild_hint(missing: bool = False, native_dir: Optional[Path] = None) -> str:
    """How to get working libraries, for refusal messages. ``missing``: no library at all was found (for an installed
    package that means a pure-Python wheel, built from the sdist without a C compiler)."""
    if in_source_tree(native_dir):
        return (f"build the native kernel with `{REBUILD_COMMAND}` (needs a C compiler); for a pip install from an "
                f"sdist, reinstall with a C compiler available: `{REINSTALL_COMMAND}`")
    if missing:
        return ("this FoldMatch was installed without its native kernel: a pure-Python wheel, built from the sdist "
                "where no C compiler was available (pip caches and reuses that wheel). Install a C compiler (gcc or "
                f"clang) and reinstall: `{REINSTALL_COMMAND}`")
    return f"reinstall FoldMatch with a C compiler available: `{REINSTALL_COMMAND}`"
