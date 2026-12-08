"""Which aggregator made a set of chain vectors (FoldMatch 0.16.0).

Chain and assembly vectors from different aggregator weights are not comparable: a database built with one cannot be
searched with vectors from another. FoldMatch knows one aggregator, the pinned one
(:data:`foldmatch.utils.model_pins.AGGREGATOR_SHA256`, the sha256 of its weights file), and records it wherever it stores
vectors:

* a FAISS database's ``.metadata`` (:data:`DB_KEY`), written by every build and copied by a subset;
* the schema metadata of the Parquet files of chain vectors that FoldMatch writes (:data:`META_AGGREGATOR`):
  ``fm-embedding``'s Parquet output and the embedding shards of a split build.

The commands that compare vectors refuse a database or shard that records another aggregator, or none (everything
built by FoldMatch 0.15.0 or earlier): :func:`check`. Pre-computed ``.pt`` and ``.csv`` files, and Parquet files
written by FoldMatch 0.15.0 or earlier, record nothing; they are read as the pinned aggregator's, with a warning
(:func:`foldmatch.utils.data.check_embedding_aggregators`).

Dependency-free apart from :mod:`foldmatch.errors` and :mod:`foldmatch.utils.model_pins`.
"""
from typing import Optional

from foldmatch.errors import RefusalError

#: The key of a FAISS database's ``.metadata`` (a pickled dict) that names its aggregator.
DB_KEY = "aggregator_sha256"
#: The Parquet schema-metadata key that names the aggregator of a file of chain vectors.
META_AGGREGATOR = b"foldmatch.aggregator_sha256"


class AggregatorMismatchError(RefusalError):
    """Vectors recorded as another aggregator's, or as nobody's, met this FoldMatch's (exit status 1)."""


def current() -> str:
    """The sha256 of the pinned aggregator weights."""
    from foldmatch.utils.model_pins import AGGREGATOR_SHA256
    return AGGREGATOR_SHA256


def short(sha: Optional[str]) -> str:
    return "none" if sha is None else f"{sha[:12]}…"


def parquet_metadata() -> dict:
    """The schema metadata that records the pinned aggregator in a Parquet file of chain vectors."""
    return {META_AGGREGATOR: current().encode("ascii")}


def from_parquet_metadata(metadata: Optional[dict]) -> Optional[str]:
    """The aggregator a Parquet schema's metadata records, or None."""
    value = (metadata or {}).get(META_AGGREGATOR)
    return None if value is None else value.decode("ascii", "replace")


def check(recorded: Optional[str], what: str, remedy: str = "rebuild it with this FoldMatch") -> None:
    """Refuse (:class:`AggregatorMismatchError`) unless ``recorded`` is the pinned aggregator. ``what`` names the
    database or files (``"the database ./db/x"``), ``remedy`` what to do."""
    pinned = current()
    if recorded == pinned:
        return
    found = ("records no aggregator: it was built by FoldMatch 0.15.0 or earlier" if recorded is None
             else f"was built with aggregator {short(recorded)}")
    raise AggregatorMismatchError(
        f"{what} {found}, and this FoldMatch uses aggregator {short(pinned)} (sha256 of its weights). Vectors of "
        f"different aggregators cannot be compared: {remedy} (see the CHANGELOG, 0.16.0)."
    )
