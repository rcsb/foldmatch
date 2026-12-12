"""Per-pair time limit and failure location of the assembly path (research ``c_engine.align_pair``'s row limit).

A pair's time limit (:func:`pair_time_limit`) is research's row limit by default: 600 s when both sides have at most
:data:`FEW_CHAINS` kept chains, else 3,600 s; a float overrides it (``0`` times out every pair, ``math.inf`` disables
it). The limit is cooperative: the stages call :meth:`Deadline.check` at their boundaries (between kernel calls); the
check only reads the clock, so it changes no computation while it does not fire, and raises :class:`PairTimeout`
when it does. Record construction (Stage A) is outside the limit.

:class:`Where` is one pair's mutable location: the stage running (``"pair start"``, ``"step 1"``,
``"correspondences"``, ``"mapper"``, ``"polish"``, ``"final score"``) and the chain pairs it is working on
(:func:`foldmatch.structural.failures.pair_label` format). The pair driver reads it when a stage raises, so the
stages raise their natural exceptions.

No numpy import.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Optional

#: Research's row limit (c_engine ``row_limit``): seconds with both sides at most :data:`FEW_CHAINS` kept chains ...
LIMIT_FEW = 600.0
#: ... and above.
LIMIT_MANY = 3600.0
FEW_CHAINS = 24


class PairTimeout(Exception):
    """A pair ran past its time limit (internal: the pair driver turns it into the status ``timeout``). ``stage``: the
    stage running when the limit was found passed; ``limit``: the limit in seconds."""

    def __init__(self, stage: Optional[str], limit: float):
        super().__init__(f"time limit {limit:g} s passed in {stage}")
        self.stage = stage
        self.limit = limit


@dataclass
class Where:
    """Where one pair is: ``stage`` (module docstring) and ``chains`` (the chain pairs of the work running, or
    ``None``). Mutable, one per pair."""
    stage: str = "pair start"
    chains: Optional[str] = None


def check_time_limit(time_limit: Optional[float]) -> Optional[float]:
    """``time_limit`` as given (``None``, or a float ``>= 0``; ``math.inf`` disables the limit); negative or NaN is a
    ``ValueError``."""
    if time_limit is None:
        return None
    try:
        value = float(time_limit)
    except (TypeError, ValueError):
        raise ValueError(f"time_limit must be None or a number >= 0, got {time_limit!r}") from None
    if math.isnan(value) or value < 0:
        raise ValueError(f"time_limit must be None or a number >= 0, got {time_limit!r}")
    return value


def pair_time_limit(qn: int, tn: int, time_limit: Optional[float] = None) -> float:
    """A pair's limit in seconds: ``time_limit`` when given, else :data:`LIMIT_FEW` if ``max(qn, tn) <=``
    :data:`FEW_CHAINS` (the KEPT chain counts) else :data:`LIMIT_MANY`."""
    value = check_time_limit(time_limit)
    if value is not None:
        return value
    return LIMIT_FEW if max(int(qn), int(tn)) <= FEW_CHAINS else LIMIT_MANY


class Deadline:
    """A pair's deadline: ``start + limit`` on ``clock`` (``time.perf_counter`` unless a test injects one).
    :meth:`check` raises :class:`PairTimeout` once ``clock() >= start + limit``; it reads the clock and nothing else."""

    __slots__ = ("start", "limit", "end", "_clock")

    def __init__(self, start: float, limit: float, clock: Callable[[], float] = time.perf_counter):
        self.start = float(start)
        self.limit = float(limit)
        self.end = self.start + self.limit
        self._clock = clock

    def check(self, where: Where) -> None:
        if self._clock() >= self.end:
            raise PairTimeout(where.stage, self.limit)

    def expired(self) -> bool:
        """Whether the deadline has passed (no exception)."""
        return self._clock() >= self.end
