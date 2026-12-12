"""What the structural Stage 2 does when scoring one (query, target) pair fails, shared by the chain and assembly paths.

``on_error`` decides it, per call: ``"raise"`` (the default everywhere) raises a
:class:`~foldmatch.errors.PairScoringError` naming the pair, the stage and the chains, with the original exception
as its ``__cause__``; ``"warn"`` logs one WARNING naming the pair (traceback at DEBUG), and the caller scores the pair
0 with status ``error`` and the returned reason. Only ``except Exception`` is ever written around a pair, so
KeyboardInterrupt and SystemExit always propagate; a per-pair time limit is a status of its own (``timeout``), never
a failure handled here.

Chains are named by :func:`chain_label` (the chain id, ``name:copy`` for a copy other than 0) and the chain pairs of
a failure by :func:`pair_label` (``"A vs B,C:1"``, ``"A vs B; C vs D"``), in messages only.

No numpy import (dependency-free apart from :mod:`foldmatch.errors`).
"""
from __future__ import annotations

import logging
from enum import Enum
from typing import Optional, Sequence, Tuple

from foldmatch.errors import PairScoringError

#: The values of ``on_error``.
ON_ERROR = ("raise", "warn")

logger = logging.getLogger("foldmatch.structural")


def check_on_error(on_error) -> str:
    """``on_error`` as one of :data:`ON_ERROR` (a string, or an Enum whose ``value`` is one); anything else is a
    ``ValueError``."""
    value = on_error.value if isinstance(on_error, Enum) else on_error
    if not isinstance(value, str) or value not in ON_ERROR:
        raise ValueError(f"on_error must be one of {', '.join(repr(v) for v in ON_ERROR)}, got {on_error!r}")
    return value


def chain_label(name: str, copy: int) -> str:
    """A chain's name in messages: its id, followed by ``:copy`` for a copy other than 0."""
    return name if copy == 0 else f"{name}:{copy}"


def pair_label(groups: Sequence[Tuple[str, Sequence[str]]]) -> str:
    """The chain pairs of a failure, ``(query chain label, target chain labels)`` per group:
    ``"A vs B,C:1"``, groups joined by ``"; "``."""
    return "; ".join(f"{q} vs {','.join(ts)}" for q, ts in groups)


def pair_failed(exc: Exception, on_error: str, *, query: str, target: str, stage: Optional[str] = None,
                chains: Optional[str] = None) -> str:
    """Handle ``exc``, raised while scoring the pair ``query`` / ``target`` (in ``stage``, on ``chains``), as
    ``on_error`` says (module docstring).

    ``"raise"``: raises :class:`~foldmatch.errors.PairScoringError` from ``exc`` (``exc`` itself, unchanged, when it
    already is one). ``"warn"``: logs the WARNING and returns the reason the caller records on the pair's row
    (``"{exception type}: {exception}"``)."""
    mode = check_on_error(on_error)
    if mode == "raise" and isinstance(exc, PairScoringError):
        raise exc
    reason = f"{type(exc).__name__}: {exc}"
    message = (f"structural Stage 2: pair {query} / {target} failed" + (f" in {stage}" if stage else "")
               + (f" (chains {chains})" if chains else "") + f": {reason}")
    if mode == "raise":
        raise PairScoringError(message, query=query, target=target, stage=stage, chains=chains) from exc
    logger.warning(message + "; scored 0 (status error)")
    logger.debug(f"structural Stage 2: traceback of the failure of pair {query} / {target}", exc_info=exc)
    return reason
