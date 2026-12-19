"""Profiling mode of esm-codes Stage 2 (plan section 8 P7, profiling gate): where the time of
:func:`~foldmatch.search.code_alignment.align_candidates_esm_codes` goes, in the parent and in the workers.

Off by default. ``FOLDMATCH_STAGE2_PROFILE=1`` (anything but empty, ``0``, ``false``, ``no`` or ``off``) turns it on
for the next Stage-2 call. Profiling only reads clocks, sizes
and the peak RSS: the hits are the same, bit for bit, with it on or off; when it is off the aligner and the kernel
wrapper only test ``is not None`` once per batch, query, task or block.

When it is on, the call logs one ``esm-codes Stage 2 profile`` INFO line and, given a ``stats`` dict, stores the
breakdown in ``stats["profile"]`` (:meth:`Stage2Profile.summary`):

``parent``  seconds per parent phase: ``setup``, ``collect`` (query checks), per batch ``lookup`` (SQLite lookup of
            the candidates' codes), ``plan_r1`` / ``plan_r2`` (task lists), ``round1`` / ``round2`` (wall time from the
            first submit to the last result of each batch's round; the
            rounds of a batch, and of consecutive batches, overlap: the aligner runs Stage 2 as a dataflow, so the
            phases add up to more than ``total``), ``consume_r1`` /
            ``consume_r2`` (the parent's work on each result), ``statistics`` (S, Q90, ln E, bits, survivors),
            ``fetch`` (survivor sequences), ``hits_assemble`` / ``hits_metrics`` (vectorised S12 metrics) /
            ``hits_objects`` (one ``Hit`` per kept survivor, CIGAR and strings) / ``hits_sort``, ``finish``,
            ``total``.
``workers`` per task kind (``panel`` and ``candidates`` in round 1, ``round2``): tasks, pairs, similarity cells,
            worker seconds and their split: ``prep`` (S5 query prep and the S6 table), ``sim`` (the S6 fill), ``kernel``
            (one native call per block: rowcol z + DP, and the traceback in round 2), ``paths`` (round 2: gathering
            the paths), ``distinct`` (round 2: distinct-code counts), ``metrics`` (round 2: the S12 column tallies,
            non-standard counts and requested strings), ``driver`` (the rest of the kernel wrapper:
            block planning, buffers, ctypes) and ``other`` (the rest of the task); ns per cell for ``sim`` and
            ``kernel``.
``schedule`` the workers, the wait from submit to task start (queueing included), the latency from task end to the
            calling thread's receipt, the idle gaps of each worker between tasks, and per round the worker utilisation
            ``busy / (workers x wall)``.
``memory``  the process's peak RSS (:func:`max_rss_bytes`) and the peak round-2 path payload held by
            the parent at any time (bytes, the survivors it belonged to, and bytes per survivor).
``tasks``   the per-task records (kind, worker thread, n, pairs, cells, start / end, components), for the benchmark.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

PROFILE_ENV = "FOLDMATCH_STAGE2_PROFILE"
KINDS = ("panel", "candidates", "round2")
_COMPONENTS = ("prep", "sim", "kernel", "paths", "distinct", "metrics", "driver", "other")


def profiling_enabled() -> bool:
    """Whether ``FOLDMATCH_STAGE2_PROFILE`` asks for the profiling mode."""
    return os.environ.get(PROFILE_ENV, "").strip().lower() not in ("", "0", "false", "no", "off")


def max_rss_bytes() -> int:
    """This process's peak resident set size in bytes: Linux ``VmHWM`` (of the current address space, so a spawn
    worker does not inherit its parent's peak, as ``ru_maxrss`` does across fork + exec), else ``ru_maxrss``
    (bytes on macOS)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        import resource
    except ImportError:  # pragma: no cover (Windows)
        return 0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


class TaskTimer:
    """The phase timers of one task in a worker (or in-process): :meth:`lap` adds the time since the previous lap to
    a component; the kernel wrapper adds ``sim`` / ``kernel`` / ``paths`` / ``blocks`` to :attr:`t` itself."""
    __slots__ = ("t", "start", "last", "start_unix")

    def __init__(self):
        self.start_unix = time.time()
        self.start = self.last = time.perf_counter()
        self.t: Dict[str, float] = {}

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.t[name] = self.t.get(name, 0.0) + (now - self.last)
        self.last = now

    def record(self, kind: str, n: int, pairs: np.ndarray) -> Dict[str, Any]:
        """The task's record (sent back as the last element of its result tuple)."""
        end = time.perf_counter()
        rec = dict(kind=kind, worker=threading.get_ident(), n=int(n), pairs=int(len(pairs)),
                   cells=int(n) * int(np.asarray(pairs)[:, 1].sum()) if len(pairs) else 0,
                   start_unix=self.start_unix, end_unix=time.time(), seconds=end - self.start, t=dict(self.t))
        return rec


def _stats(values) -> Dict[str, float]:
    v = np.asarray(list(values), np.float64)
    if v.size == 0:
        return dict(n=0, sum=0.0, p50=0.0, p95=0.0, max=0.0)
    return dict(n=int(v.size), sum=float(v.sum()), p50=float(np.percentile(v, 50)), p95=float(np.percentile(v, 95)),
                max=float(v.max()))


class Stage2Profile:
    """The parent side of one profiled Stage-2 call (see the module docstring)."""

    def __init__(self):
        self.t0 = time.perf_counter()
        self.parent: Dict[str, float] = {}
        self.tasks: List[Dict[str, Any]] = []
        self.rounds: List[Dict[str, Any]] = []
        self._submit: Dict[int, float] = {}
        self._round: Optional[Dict[str, Any]] = None
        self.r2_parts_peak_bytes = 0
        self.r2_parts_peak_survivors = 0
        self._r2_bytes = self._r2_surv = 0

    # ---------------------------------------------------------------------------------------------------- parent
    def add(self, phase: str, seconds: float) -> None:
        self.parent[phase] = self.parent.get(phase, 0.0) + seconds

    def begin_round(self, name: str, workers: int) -> int:
        """A new round (``round1`` / ``round2`` of one batch); returns its index. Rounds of different batches may
        overlap in time (the aligner runs Stage 2 as a dataflow)."""
        self._round = dict(name=name, workers=int(workers), start_unix=time.time(), first_submit_unix=None,
                           tasks=0, t_start=None)
        self.rounds.append(self._round)
        return len(self.rounds) - 1

    def round_started(self, rnd: int) -> None:
        """The first task of round ``rnd`` is being submitted (or run in-process): its wall time starts here."""
        rd = self.rounds[rnd]
        if rd["t_start"] is None:
            rd["t_start"] = time.perf_counter()
            rd["start_unix"] = time.time()

    def end_round(self, wall: Optional[float], workers: int, rnd: Optional[int] = None) -> float:
        """Round ``rnd`` (default: the latest) is complete; ``wall`` None measures it from :meth:`round_started`.
        Returns the wall time."""
        rd = self.rounds[-1 if rnd is None else rnd] if self.rounds else None
        if rd is None:
            return 0.0
        if wall is None:
            wall = time.perf_counter() - rd["t_start"] if rd["t_start"] is not None else 0.0
        rd.update(wall=wall, end_unix=time.time(), workers=max(int(workers), rd["workers"]))
        if rd is self._round:
            self._round = None
        return wall

    def submitted(self, task, rnd: Optional[int] = None) -> None:
        """Called for each task submitted to the worker threads: its time. ``rnd``: its round (default: the latest)."""
        now = time.time()
        rd = self.rounds[-1 if rnd is None else rnd] if self.rounds else None
        self._submit[int(task[0])] = now
        if rd is not None:
            rd["tasks"] += 1
            if rd["first_submit_unix"] is None:
                rd["first_submit_unix"] = now

    def received(self, result: tuple, rnd: Optional[int] = None) -> tuple:
        """A task result with its trailing record: the record is kept (with the submit and receipt times and its
        round ``rnd``, default the latest) and the plain result returned."""
        rec = result[-1]
        rec["receive_unix"] = time.time()
        rec["submit_unix"] = self._submit.pop(int(result[0]), None)
        rec["round"] = len(self.rounds) - 1 if rnd is None else rnd
        self.tasks.append(rec)
        return result[:-1]

    def round2_payload(self, nbytes: int, survivors: int) -> None:
        """The parent received (positive) or released (negative, once the query's hits are built) round-2 payload
        (ends, paths, offsets, distinct counts) of ``survivors`` survivors; the peak of what it holds is kept."""
        self._r2_bytes += int(nbytes)
        self._r2_surv += int(survivors)
        if self._r2_bytes > self.r2_parts_peak_bytes:
            self.r2_parts_peak_bytes = self._r2_bytes
            self.r2_parts_peak_survivors = self._r2_surv

    # ---------------------------------------------------------------------------------------------------- summary
    def summary(self, workers: int) -> Dict[str, Any]:
        self.parent["total"] = time.perf_counter() - self.t0
        out: Dict[str, Any] = dict(parent={k: float(v) for k, v in self.parent.items()})
        kinds: Dict[str, Dict[str, float]] = {}
        for rec in self.tasks:
            k = kinds.setdefault(rec["kind"], dict(tasks=0, pairs=0, cells=0, seconds=0.0,
                                                   **dict.fromkeys(_COMPONENTS, 0.0)))
            t = rec["t"]
            k["tasks"] += 1
            k["pairs"] += rec["pairs"]
            k["cells"] += rec["cells"]
            k["seconds"] += rec["seconds"]
            swk = t.get("swkern", 0.0)
            for c in ("prep", "sim", "kernel", "paths", "distinct", "metrics"):
                k[c] += t.get(c, 0.0)
            k["driver"] += swk - t.get("sim", 0.0) - t.get("kernel", 0.0) - t.get("paths", 0.0)
            k["other"] += rec["seconds"] - swk - t.get("prep", 0.0) - t.get("distinct", 0.0) - t.get("metrics", 0.0)
        for k in kinds.values():
            cells = max(k["cells"], 1)
            k["sim_ns_per_cell"] = 1e9 * k["sim"] / cells
            k["kernel_ns_per_cell"] = 1e9 * k["kernel"] / cells
        out["workers"] = kinds
        # queueing, return latency, per-worker idle gaps, utilisation per round
        waits = [r["start_unix"] - r["submit_unix"] for r in self.tasks if r.get("submit_unix") is not None]
        returns = [r["receive_unix"] - r["end_unix"] for r in self.tasks]
        rounds = []
        gaps_all: List[float] = []
        for i, rd in enumerate(self.rounds):
            recs = [r for r in self.tasks if r["round"] == i]
            busy = sum(r["seconds"] for r in recs)
            wall = rd.get("wall", 0.0) or 0.0
            w = max(rd.get("workers", 1), 1)
            by_worker: Dict[int, List[Dict[str, Any]]] = {}
            for r in recs:
                by_worker.setdefault(r["worker"], []).append(r)
            gaps, first_start, tail = [], [], []
            for lst in by_worker.values():
                lst.sort(key=lambda r: r["start_unix"])
                gaps += [b["start_unix"] - a["end_unix"] for a, b in zip(lst, lst[1:])]
                if rd.get("first_submit_unix") is not None:
                    first_start.append(lst[0]["start_unix"] - rd["first_submit_unix"])
                if rd.get("end_unix") is not None:
                    tail.append(rd["end_unix"] - lst[-1]["end_unix"])
            gaps_all += gaps
            rounds.append(dict(name=rd["name"], tasks=len(recs), workers=w, threads=len(by_worker), wall=wall,
                               busy=busy, utilisation=busy / (w * wall) if wall > 0 else None,
                               first_task_start=_stats(first_start), idle_between_tasks=_stats(gaps),
                               tail_idle=_stats(tail)))
        out["schedule"] = dict(workers=int(workers), submit_to_start=_stats(waits), end_to_receipt=_stats(returns),
                               idle_between_tasks=_stats(gaps_all), rounds=rounds)
        out["memory"] = dict(rss_max_bytes=max_rss_bytes(),
                             round2_parts_peak_bytes=int(self.r2_parts_peak_bytes),
                             round2_parts_peak_survivors=int(self.r2_parts_peak_survivors),
                             round2_parts_bytes_per_survivor=(self.r2_parts_peak_bytes
                                                              / self.r2_parts_peak_survivors
                                                              if self.r2_parts_peak_survivors else None))
        out["tasks"] = [dict(kind=r["kind"], worker=r["worker"], round=r["round"], n=r["n"], pairs=r["pairs"],
                             cells=r["cells"], start_unix=r["start_unix"], end_unix=r["end_unix"],
                             submit_unix=r.get("submit_unix"), receive_unix=r["receive_unix"], seconds=r["seconds"],
                             **{k: float(v) for k, v in r["t"].items()})
                        for r in self.tasks]
        return out

    @staticmethod
    def log_line(summary: Dict[str, Any]) -> str:
        p, w, mem = summary["parent"], summary["workers"], summary["memory"]
        parts = [f"{k} {v:.3f}" for k, v in p.items()]
        kinds = []
        for name in KINDS:
            k = w.get(name)
            if k:
                kinds.append(f"{name}: {k['tasks']} tasks {k['seconds']:.3f} worker-s (sim {k['sim']:.3f}, kernel "
                             f"{k['kernel']:.3f}, prep {k['prep']:.3f}, driver {k['driver']:.3f}, other "
                             f"{k['other']:.3f})")
        util = ", ".join(f"{r['name']} {r['utilisation']:.2f}" for r in summary["schedule"]["rounds"]
                         if r["utilisation"] is not None)
        return (f"esm-codes Stage 2 profile: parent s: {', '.join(parts)}; workers: {'; '.join(kinds)}; "
                f"utilisation {util or 'n/a'}; peak RSS {mem['rss_max_bytes'] / 2**20:.1f} MiB, round-2 parts peak "
                f"{mem['round2_parts_peak_bytes'] / 2**20:.2f} MiB")
