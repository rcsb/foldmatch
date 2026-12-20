"""The structural kernel library ``_fmstruct`` (ctypes): loading, version checks and the exported signatures.

The library holds the research kernels byte for byte (``foldmatch/_native/fmstruct/VENDORED.md``): E0's TM-score
search (``e0_*``), E1's bounded scorer (``e1b_*``, ``e1_tm_score_bounded``) and polish (``e1p_*``), E1b's TMc
(``e1b_tmc_*``), the d1_seed mapper's superposition (``d1s_*``) and Stage B's mapper loops (``d1x_*``), plus
FoldMatch's own chain-path loop over one code-alignment chunk (``fmstruct_chain_pairs``, fmstruct.c) and assembly pair
(``fmstruct_assembly_*``, assembly.c; :mod:`foldmatch.structural.assembly_kernel`). :func:`load`
returns a :class:`Library` with every function's ``argtypes`` and ``restype`` declared, after checking FoldMatch's ABI
number, every kernel's version and (in a source checkout or an installed tree that ships the source) that the library
was built from the source next to it. Coordinates are C-contiguous float64 ``(n, 3)`` arrays; transforms follow the
research convention ``x_target = R @ x_query + t``.

Importing this module loads no library and imports neither numpy nor torch; :func:`load` loads the library once per
process (thread-safe).
"""
from __future__ import annotations

import ctypes as C
import os
import threading
from pathlib import Path
from typing import Dict, Iterable, Optional

from foldmatch import _native

#: The ABI this module declares (``fmstruct_abi()`` of fmstruct.c).
ABI = 3
#: Kernel versions of the vendored sources (VENDORED.md).
KERNEL_VERSIONS = {"e0_tm_kernel_version": 4, "e1b_version": 1, "e1p_version": 2, "e1b_tmc_version": 1,
                   "d1s_kernel_version": 1, "d1x_version": 1100}

_D = C.POINTER(C.c_double)
_I = C.POINTER(C.c_int)
_LL = C.POINTER(C.c_longlong)
_I64 = C.POINTER(C.c_int64)
_I32 = C.POINTER(C.c_int32)
_U8 = C.POINTER(C.c_uint8)
_UC = C.POINTER(C.c_ubyte)
_V = C.c_void_p


class FmstructError(RuntimeError):
    """The structural kernel library is missing, stale or not the one this FoldMatch declares."""


class TmOut(C.Structure):
    """``e0_tm_out`` of tm_kernel.c: index 0 / 1 of ``tm`` are qTM / tTM in the US convention (``want`` selects the
    conventions computed; see tm_kernel.c ``e0_tm_score``)."""
    _fields_ = [("tm", C.c_double * 4), ("u", (C.c_double * 9) * 4), ("t", (C.c_double * 3) * 4),
                ("rmsd", C.c_double * 2), ("detailed_score", C.c_double), ("d0_q", C.c_double),
                ("d0_t", C.c_double), ("d0s_q", C.c_double), ("d0s_t", C.c_double), ("search_Lnorm", C.c_double),
                ("search_d0", C.c_double), ("search_d0_search", C.c_double), ("score_d8", C.c_double),
                ("n_evals", C.c_longlong), ("n_pairs", C.c_int), ("n_within_d8", C.c_int), ("status", C.c_int)]


class D1xCtx(C.Structure):
    """``d1x_ctx`` of d1x_kernel.c: one candidate's packed correspondences and chain bounds (all pointers borrowed
    from arrays the caller keeps alive)."""
    _fields_ = [("nq", C.c_int64), ("nt", C.c_int64), ("K", C.c_int64),
                ("qcen", _D), ("qrmax", _D), ("tcen", _D),
                ("trmax", C.c_double), ("near_extra", C.c_double), ("d0", C.c_double), ("d8sq", C.c_double),
                ("pi", _I64), ("pj", _I64), ("off", _I64), ("istart", _I64), ("X", _D), ("Y", _D)]


class AssemblyOut(C.Structure):
    """``pair_out`` of assembly.c: what one call of ``fmstruct_assembly_score`` reports. ``times`` and ``counts`` follow
    :class:`~foldmatch.structural.assembly.StageTimes` and :class:`~foldmatch.structural.assembly.StageCounts`."""
    _fields_ = [("qtm", C.c_double), ("ttm", C.c_double), ("R", C.c_double * 9), ("t", C.c_double * 3),
                ("times", C.c_double * 7), ("counts", C.c_int64 * 8), ("L", C.c_int64), ("n", C.c_int64),
                ("n_aligned", C.c_int64), ("n_chain_pairs", C.c_int64), ("n_input", C.c_int64),
                ("skipped_rows", C.c_int64), ("n_where", C.c_int64), ("stage", C.c_int32),
                ("has_transform", C.c_int32)]


class AssemblyLists(C.Structure):
    """``pair_lists`` of assembly.c: the addresses of the caller's arrays for the lists of a call (None: not wanted)."""
    _fields_ = [("where", C.c_void_p), ("residues", C.c_void_p), ("mapping", C.c_void_p), ("within_d8", C.c_void_p)]


_PTM = C.POINTER(TmOut)
_PCTX = C.POINTER(D1xCtx)

#: name -> (restype, argtypes) of every exported kernel function (prototypes of the vendored sources).
SIGNATURES = {
    # e0/tm_kernel.c (through e1bounded.c)
    "e0_tm_kernel_version": (C.c_int, []),
    "e0_kabsch": (C.c_int, [_D, _D, C.c_int, C.c_int, _D, _D, _D]),
    "e0_tmscore8_search": (C.c_int, [_D, _D, C.c_int, C.c_int, C.c_int, C.c_double, C.c_double, C.c_double,
                                     C.c_double, C.c_int, C.c_int, _D, _D, _D, _LL]),
    "e0_params_final": (None, [C.c_double, _D, _D]),
    "e0_params_search": (None, [C.c_int, C.c_int, _D, _D, _D, _D]),
    "e0_tm_out_size": (C.c_int, []),
    "e0_tm_score": (C.c_int, [_D, _D, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, _PTM, _UC]),
    # e1/e1bounded.c
    "e1_tm_score_bounded": (C.c_int, [_D, _D, C.c_int, C.c_int, C.c_int, _D, _D, C.c_int, C.c_int, C.c_int,
                                      C.c_int, _PTM, _UC]),
    "e1b_version": (C.c_int, []),
    "e1b_out_size": (C.c_int, []),
    "e1b_search": (C.c_int, [_D, _D, C.c_int, _D, _D, C.c_int, C.c_int, C.c_int, C.c_int, C.c_double, C.c_double,
                             C.c_double, C.c_double, C.c_int, _D, _D, _D, _LL]),
    "e1b_tm_score": (C.c_int, [_D, _D, C.c_int, C.c_int, C.c_int, _D, _D, C.c_int, C.c_int, C.c_int, C.c_int,
                               C.c_int, _PTM, _UC]),
    # e1/e1polish.c
    "e1p_version": (C.c_int, []),
    "e1p_nwdp": (C.c_int, [_D, _D, C.c_int, C.c_int, C.c_double, C.c_double, _I]),
    "e1p_se_units": (C.c_int, [_D, C.c_int, _D, C.c_int, C.c_int, _I, _D, _D, C.c_int, _D, _D, C.c_int, _D, _D,
                               C.c_double, C.c_double, C.c_double, C.c_double, C.c_int, C.c_double, _I, C.c_int, _I,
                               _I, _D, _UC, _LL]),
    "e1p_chain_bounds": (C.c_int, [_D, C.c_int, _I, _D, _D]),
    "e1p_band_window": (C.c_int, [C.c_int, C.c_int, _I, _I, C.c_int, C.c_int, _I, _I, _I]),
    "e1p_band_units": (C.c_int, [_D, C.c_int, _D, C.c_int, C.c_int, _I, _I, _I, _I, C.c_int, _D, _D, C.c_double,
                                 C.c_double, _I, C.c_int, _I, _I, _D, _LL]),
    # e1b/tmc_kernel_e1b.c
    "e1b_tmc_version": (C.c_int, []),
    "e1b_tmc_short": (C.c_int, [_D, _D, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, _D, _I]),
    "e1b_tmc_batch": (C.c_int, [_D, _D, _LL, C.c_int, _I, _I, C.c_int, C.c_int, C.c_int, _D, _I, _I]),
    # e0/d1_seed_kernel.c
    "d1s_kernel_version": (C.c_int, []),
    "d1s_tm_superpose": (C.c_int, [_D, _D, C.c_int, C.c_double, C.c_double, _D, _D, C.c_int, C.c_int, C.c_int, _D,
                                   _D, _D, _LL]),
    "d1s_kabsch": (C.c_int, [_D, _D, C.c_int, _D, _D]),
    # d1x/d1x_kernel.c
    "d1x_version": (C.c_int, []),
    "d1x_terms": (None, [_D, _D, C.c_int64, _D, _D, C.c_double, C.c_double, _D, _D]),
    "d1x_sum": (C.c_double, [_D, C.c_int64]),
    "d1x_apply": (None, [_D, _D, _D, _D]),
    "d1x_near": (None, [_D, C.c_int64, _D, C.c_double, _U8]),
    "d1x_extend": (C.c_int64, [_PCTX, _D, _D, C.c_double, C.c_int64, C.c_double, _D, _I64, _I64, _I64, _D, _U8,
                               _I64]),
    "d1x_prescore": (C.c_double, [_PCTX, _D, _D, C.c_double, _I64, C.c_int64, _D, _U8, _I64]),
    # fmstruct.c (FoldMatch's own): the chain path's pairs of one code-alignment chunk (chain._score_pairs)
    "fmstruct_chain_pairs": (C.c_int, [_I32, C.c_int64, _I64, C.c_int64, _UC, _I64, C.c_int64, _D, C.c_int64, _I64,
                                       C.c_int64, C.c_int, C.c_int, _D, _D, _UC, C.c_int64, _D, _D, _I64, _I32]),
    # assembly.c (FoldMatch's own): the assembly path's pairs (foldmatch.structural.assembly_kernel)
    "fmstruct_assembly_query": (_V, [_V, C.c_int, C.c_int, _V, _V, _V, _V, _V, C.c_double, C.c_double, C.c_int64, _V,
                                     _V]),
    "fmstruct_assembly_query_free": (None, [_V]),
    "fmstruct_assembly_score": (C.c_int, [_V, _V, C.c_int, C.c_double, _I32, C.POINTER(AssemblyOut),
                                          C.POINTER(AssemblyLists)]),
    "fmstruct_assembly_orbits": (C.c_int, [_V, C.c_int, _V, _I]),
    "fmstruct_assembly_tm_out_size": (C.c_int, []),
    "fmstruct_assembly_out_size": (C.c_int, []),
}


class Library:
    """The loaded fmstruct library: ``lib`` (the ctypes CDLL, every function of :data:`SIGNATURES` declared), its
    path, source sha256 and compiler. Kernel functions are reachable as attributes (``library.e1b_tm_score``)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        try:
            lib = C.CDLL(str(self.path))
        except OSError as e:
            raise FmstructError(f"cannot load the structural kernel library {self.path}: {e}; "
                                f"{_native.rebuild_hint()}") from e
        try:
            lib.fmstruct_abi.restype = C.c_int
            abi = lib.fmstruct_abi()
            if abi == ABI:                  # a library of another ABI is refused as such, whatever it exports
                lib.fmstruct_source_sha256.restype = C.c_char_p
                lib.fmstruct_compiler.restype = C.c_char_p
                lib.fmstruct_tm_out_size.restype = C.c_int
                for name, (res, args) in SIGNATURES.items():
                    fn = getattr(lib, name)
                    fn.restype, fn.argtypes = res, args
        except AttributeError as e:
            raise FmstructError(f"{self.path} is not a structural kernel library of this FoldMatch ({e}); "
                                f"{_native.rebuild_hint()}") from e
        if abi != ABI:
            raise FmstructError(f"{self.path} has ABI {abi}, this FoldMatch declares {ABI}; {_native.rebuild_hint()}")
        for name, want in KERNEL_VERSIONS.items():
            got = getattr(lib, name)()
            if got != want:
                raise FmstructError(f"{self.path}: {name}() = {got}, expected {want}; {_native.rebuild_hint()}")
        sizes = (lib.e0_tm_out_size(), lib.e1b_out_size(), lib.fmstruct_tm_out_size(),
                 lib.fmstruct_assembly_tm_out_size())
        if any(size != C.sizeof(TmOut) for size in sizes):
            raise FmstructError(f"{self.path}: e0_tm_out is {'/'.join(map(str, sizes))} bytes (e0, e1b, fmstruct.c, "
                                f"assembly.c), this FoldMatch declares {C.sizeof(TmOut)}")
        if lib.fmstruct_assembly_out_size() != C.sizeof(AssemblyOut):
            raise FmstructError(f"{self.path}: pair_out is {lib.fmstruct_assembly_out_size()} bytes, this FoldMatch "
                                f"declares {C.sizeof(AssemblyOut)}")
        self.lib = lib
        self.abi = abi
        self.source_sha256 = lib.fmstruct_source_sha256().decode()
        self.compiler = lib.fmstruct_compiler().decode()

    def __getattr__(self, name):
        if name in SIGNATURES:
            return getattr(self.lib, name)
        raise AttributeError(name)

    def info(self) -> Dict[str, object]:
        return dict(path=str(self.path), abi=self.abi, source_sha256=self.source_sha256, compiler=self.compiler,
                    kernel_versions=dict(KERNEL_VERSIONS))

    def __repr__(self):
        return f"<fmstruct {self.path.name} abi {self.abi} source {self.source_sha256[:12]}>"


_LOCK = threading.Lock()
_LOADED: Optional[Library] = None


def _fresh_lock() -> None:
    """In a forked child: another thread of the parent can have held the lock at the fork (while it loaded the
    library), and the child's copy would stay locked for good."""
    global _LOCK
    _LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_fresh_lock)


def open_library(search_dirs: Optional[Iterable[Path]] = None, *, check_source: bool = True) -> Library:
    """Load the library from ``search_dirs`` (default: the package's ``_native``), uncached. With ``check_source``
    a library whose embedded source sha256 differs from the source shipped next to it is refused."""
    dirs = tuple(search_dirs) if search_dirs is not None else None
    path = _native.find_fmstruct_library(dirs)
    if path is None:
        where = ", ".join(str(d) for d in (dirs or (_native.NATIVE_DIR,)))
        raise FmstructError(f"structural kernel library {_native.fmstruct_library_filename()} not found in {where}; "
                            f"{_native.rebuild_hint(missing=True)}")
    library = Library(path)
    if check_source:
        tree = _native.fmstruct_source_sha256()
        if tree is not None and library.source_sha256 != tree:
            raise FmstructError(f"stale structural kernel library {path}: built from source sha256 "
                                f"{library.source_sha256}, the installed source is {tree}; {_native.rebuild_hint()}")
    return library


def load() -> Library:
    """The process's fmstruct library (loaded and checked once)."""
    global _LOADED
    if _LOADED is None:
        with _LOCK:
            if _LOADED is None:
                _LOADED = open_library()
    return _LOADED


if __name__ == "__main__":
    print(load().info())
