"""Exceptions shared by the command-line tools and the library (plan D20).

The command-line exit codes follow one rule:

* a refused combination of options is a ``typer.BadParameter`` and exits with status 2 (click's usage error);
* a refused run, because the data, the database or the installation cannot serve it, is a :class:`RefusalError`
  and exits with status 1, its message printed after ``Error: `` (``fm-search``'s ``main``).

Dependency-free, so any module (and Stage-2 workers) can import it.
"""

import sys
from typing import Optional


def http_errors() -> tuple:
    """The exception types of a failed HTTP request that are not ``OSError``s: ``(httpx.HTTPError,)``, or ``()`` in a
    process that has not imported httpx (none of its errors can exist there).

    huggingface_hub 1.x raises httpx's errors when a request fails past its retries (a connection that drops during a
    download, a timeout, a proxy that refuses the request); its own ``HfHubHTTPError`` is both kinds. huggingface_hub
    before 1.0 raised requests' errors, which are ``OSError``s. For ``except (OSError, *http_errors())``: an ``except``
    clause evaluates its types only when an exception reaches it, and this imports nothing.
    """
    httpx = sys.modules.get("httpx")
    error = getattr(httpx, "HTTPError", None)
    return (error,) if isinstance(error, type) else ()


def one_line(text) -> str:
    """``text`` (a string or an exception) on one line: its lines stripped, the blank ones dropped, the others joined
    by single spaces. For a Hugging Face Hub error, whose message may span lines (``"Got: ConnectError: ...\\nAn error
    happened ..."``, an HTTP error's server message under its status line), inside a one-line refusal."""
    lines = [line.strip() for line in str(text).splitlines()]
    return " ".join(line for line in lines if line)


def hub_client_closed(exc: BaseException) -> bool:
    """True for the error that ends a Hugging Face Hub download, under huggingface_hub 1.x (1.8.0 to at least
    1.23.0; 2.x fixed it), when the Hub cannot be reached: on a connection error (refused, a failed DNS lookup, TLS)
    its retry loop closes its shared httpx client, then retries on that closed client, which raises httpx's
    ``RuntimeError("Cannot send a request, as the client has been closed.")`` instead of what the Hub means
    (``LocalEntryNotFoundError`` for a file that is not cached). The other threads of a ``snapshot_download`` that
    share the client can end in it too."""
    return isinstance(exc, RuntimeError) and "client has been closed" in str(exc)


def refusal_message(exc: BaseException) -> str:
    """The text of the one-line refusal of ``exc``: its message, except for an httpx error that is not an ``OSError``
    (:func:`http_errors`), whose own message is often the operating system's alone (``[Errno 8] nodename nor servname
    provided, or not known``): then its type, its message and the request it failed on. The message of an exception
    of huggingface_hub or httpx is put on one line (:func:`one_line`); FoldMatch's own messages are kept as they are
    (a launch check's advice puts its command on a line of its own)."""
    if isinstance(exc, OSError) or not isinstance(exc, http_errors()):
        text = str(exc)
    else:
        try:
            request = f" ({exc.request.method} {exc.request.url})"
        except RuntimeError:  # raised without its request (httpx's .request then raises)
            request = ""
        text = f"{type(exc).__name__}: {exc}{request}"
    return one_line(text) if type(exc).__module__.partition(".")[0] in ("huggingface_hub", "httpx") else text


class RefusalError(ValueError):
    """A read-only check refused the run: the input, the database or the installation cannot serve the request.

    The message says what was found and what to do about it. Refusals come before any expensive or irreversible
    step where possible (before ESM3, before an existing file is replaced). A ``ValueError``, so callers and the
    command-line tools that already report ``ValueError`` as an ``Error: ...`` (exit status 1) handle it unchanged;
    the refused check's own exception, when there is one, is its ``__cause__``.
    """


class MissingResidueCodesError(RefusalError):
    """A pass with residue codes in files of their own (``fm-embedding from-sequences residue|chain
    --output-codes-folder``) ended with sequences whose codes could not be computed (ESM3 gave rows that do not match
    the sequence's length, or the encoding failed). Raised at the end, after every file is written: those sequences'
    codes are empty ``[0, 8]`` tables, their embeddings and every other output as in a complete run. A
    :class:`RefusalError` (exit status 1: the data cannot serve the run), raised after the pass rather than before it,
    so that a caller can tell it from a pre-flight refusal, after which nothing is written. With several ranks, rank 0
    raises it for the whole run, once every rank has ended its pass; the other ranks log their count and return.

    ``count`` is the number of such sequences in the run, ``ids`` the first of their ids (up to 10, by rank),
    ``rank_counts`` the count of each rank, ``rank`` and ``world_size`` the process's rank and the number of ranks,
    ``predictions`` what ``predict`` would have returned on this rank (None unless the caller asked for predictions):
    ``(embeddings, ids, codes, seq_sha1s)`` per batch, ``codes`` one CPU ``uint8`` tensor ``[L, 8]`` per id, as its
    ``.pt`` code file holds (``[0, 8]`` for those sequences).
    """

    def __init__(self, message: str, *, count: int = 0, ids=(), rank: int = 0, world_size: int = 1,
                 rank_counts=(), predictions=None):
        super().__init__(message)
        self.count = count
        self.ids = tuple(ids)
        self.rank = rank
        self.world_size = world_size
        self.rank_counts = tuple(rank_counts)
        self.predictions = predictions


class InternalError(RuntimeError):
    """An internal consistency check failed: a FoldMatch bug, not a problem with the input or the database.

    Raised instead of ``assert`` (which ``python -O`` removes) where a result would otherwise be wrong without notice,
    e.g. when the esm-codes Stage-2 traceback score differs from the round-1 score behind the reported E-value (P6.4).
    Not a ``ValueError``: the command-line tools do not report it as a one-line refusal.
    """


class PairScoringError(InternalError):
    """Scoring one (query, target) pair of the structural Stage 2 failed (an exception the scorer did not expect).

    Raised by the structural reranks and scorers with ``on_error="raise"`` (the default), naming the pair:
    ``query`` and ``target`` (the ids), ``stage`` (where it failed: ``"target record"``, ``"step 1"``,
    ``"code alignment"``, ...) and ``chains`` (the chain pair(s) being scored, e.g. ``"A vs B,C:1"``), each None when
    unknown. The original exception is its ``__cause__``. An :class:`InternalError`, not a ``ValueError``: the
    command-line tools end with its traceback (exit status 1) instead of a one-line refusal, and ``query structures``
    does not skip the file on it. With ``on_error="warn"`` the pair is scored 0 (status ``error``) and a warning
    names it instead.
    """

    def __init__(self, message: str, *, query: Optional[str] = None, target: Optional[str] = None,
                 stage: Optional[str] = None, chains: Optional[str] = None):
        super().__init__(message)
        self.query = query
        self.target = target
        self.stage = stage
        self.chains = chains
