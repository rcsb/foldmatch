import logging
import os
import sys
import warnings
from pathlib import Path

from foldmatch.types.api_types import LogLevel


def arg_devices(devices):
    if len(devices) == 1:
        return devices[0] if devices[0] == "auto" else int(devices[0])
    return [int(x) for x in devices]


class RankFilter(logging.Filter):
    """Sets ``record.rank``: the rank of torch.distributed's process group when one is initialised, else the
    launcher's ``RANK``, ``GLOBAL_RANK``, ``SLURM_PROCID`` or ``LOCAL_RANK``, else 0. torch.distributed is asked only
    when it is already imported: without it there is no process group, and importing it here would import torch at a
    command's first log record."""

    def filter(self, record):
        dist = sys.modules.get("torch.distributed")
        try:
            if dist is not None and dist.is_available() and dist.is_initialized():
                record.rank = str(dist.get_rank())
                return True
        except Exception:
            pass
        record.rank = (
            os.environ.get("RANK")
            or os.environ.get("GLOBAL_RANK")
            or os.environ.get("SLURM_PROCID")
            or os.environ.get("LOCAL_RANK")
            or "0"
        )
        return True


#: What ``set_log_level`` leaves for :func:`import_lightning` while Lightning is not imported: ``"root"``, the root
#: logger's ``(level, has handlers)`` before the first ``set_log_level`` call (the state in which Lightning's import
#: sets up its loggers, as when ``set_log_level`` imported it first); ``"level"``, the :class:`LogLevel` of the last
#: call; ``"handler"``, the root handler that call installed. Cleared by :func:`import_lightning`.
_LIGHTNING_PENDING = {}


def _import_lightning(before):
    """Import Lightning as if the root logger were still in ``before``, ``(level, has handlers)``, the state
    ``set_log_level`` found (``None``: a plain import).

    Lightning sets up its loggers when it is imported, from the state of the root logger: when it has no handler,
    'lightning.pytorch' and 'lightning.fabric' get handlers of their own and stop propagating, and other libraries it
    imports log as the root logger then allows (matplotlib's DEBUG records, say). The import runs with the root logger's
    handlers and level as ``set_log_level`` found them, so that it sets up the same loggers as when it came before
    ``set_log_level``; when Lightning was imported meanwhile with the handler ``set_log_level`` added, those two loggers
    get the handlers it would have given them."""
    if "lightning" in sys.modules:
        if before is not None and not before[1]:
            for name in ("lightning.fabric", "lightning.pytorch"):
                logger = logging.getLogger(name)
                if not logger.handlers and logger.propagate:
                    logger.addHandler(logging.StreamHandler())
                    logger.propagate = False
        return
    if before is None:
        import lightning  # noqa: F401
        return
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    try:
        if not before[1]:
            for handler in handlers:
                root.removeHandler(handler)
        root.setLevel(before[0])
        import lightning  # noqa: F401
    finally:
        for handler in [h for h in root.handlers if h not in handlers]:  # as basicConfig(force=True) after it
            root.removeHandler(handler)
            handler.close()
        for handler in handlers:
            if handler not in root.handlers:
                root.addHandler(handler)
        root.setLevel(level)


def import_lightning():
    """Import Lightning for a command's Lightning pass (a ``Trainer``), with the log output of ``set_log_level``.

    The command-line tools call it just before the first module that imports Lightning is imported for a pass (an
    inference module, a LightningModule, a prediction writer); commands that run no pass never call it, and never
    import Lightning (P12 C7: the import takes 1.9 s on a Mac, minutes from a cold file system on a compute node).
    After a ``set_log_level(level)`` it imports Lightning in the root logger's state that call found
    (:func:`_import_lightning`), then sets up logging at ``level`` again, so that the levels of Lightning's loggers,
    and at ``info`` the filter that ignores every warning and the disabled Hugging Face progress bars, come after what
    its import set: the output and the logging state of a command are those it had when ``set_log_level`` imported
    Lightning first. Its import brings torch before any FAISS import of the pass.

    Idempotent: once Lightning is imported, a call does nothing more than ``set_log_level`` left to do. Without an
    earlier ``set_log_level``, or when the logging was set up anew since (its root handler is gone), it only imports
    Lightning, as importing an inference module does: users of the API keep Lightning's own logging."""
    pending = dict(_LIGHTNING_PENDING)
    _LIGHTNING_PENDING.clear()
    if pending and pending["handler"] not in logging.getLogger().handlers:
        pending = {}
    _import_lightning(pending.get("root"))
    if pending:
        _set_up_logging(pending["level"], hub_bars=True)


def _set_up_logging(level: LogLevel, *, hub_bars: bool) -> logging.Handler:
    """The root logger at ``level`` with one handler, in the format of ``level``, which this returns. At ``info`` the
    Lightning loggers go to ERROR, every warning is ignored and, with ``hub_bars``, the Hugging Face progress bars are
    disabled (which imports huggingface_hub)."""
    handler = logging.StreamHandler()
    handler.addFilter(RankFilter())
    if level is LogLevel.info:
        warnings.filterwarnings("ignore")
        logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
        logging.getLogger("lightning.fabric.utilities.distributed").setLevel(logging.ERROR)
        handler.setFormatter(logging.Formatter('[proc-%(rank)s] %(message)s'))
        logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
        if hub_bars:
            set_hub_progress_bars(level)
    elif level is LogLevel.warn:
        handler.setFormatter(logging.Formatter(
            '> %(asctime)s - [proc-%(rank)s] - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
        ))
        logging.basicConfig(level=logging.WARN, handlers=[handler], force=True)
    else:
        handler.setFormatter(logging.Formatter(
            '> %(asctime)s - [proc-%(rank)s] - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
        ))
        logging.basicConfig(level=logging.DEBUG, handlers=[handler], force=True)
    return handler


def set_hub_progress_bars(level: LogLevel) -> None:
    """The Hugging Face progress bars at ``level``: disabled at ``info`` (which imports huggingface_hub), left as they
    are otherwise, as ``set_log_level`` set them while it imported Lightning, and with it huggingface_hub. Called by a
    command that downloads from the Hub without a Lightning pass (``query structure(s)``: ESM3, the aggregator, the
    structure-code bundle) before its first download; a pass command gets it from :func:`import_lightning`."""
    if LogLevel(level) is LogLevel.info:
        from huggingface_hub.utils import disable_progress_bars
        disable_progress_bars()


def set_log_level(level: LogLevel):
    """Set up logging for a command at ``level`` (``--log-level``): ``info``, ``warn`` or ``debug``, the values of
    :class:`LogLevel`. Any other value is refused with ``ValueError``.

    Imports neither Lightning nor anything that imports torch (P12 C7; before it, every command but ``build
    sequences-index`` and ``build sequences-seal`` imported Lightning here), so that a command's refusals come within
    seconds of its launch and a command that runs no Lightning pass never imports it. A command that runs one calls
    :func:`import_lightning` before the pass, which sets logging up again after Lightning's import. On macOS
    ``import foldmatch`` sets ``KMP_DUPLICATE_LIB_OK``, which a process that loads both torch and FAISS needs (each
    brings its own libomp; before C7 scikit-learn set it through Lightning's import).
    The Hugging Face progress bars are disabled at ``info`` when huggingface_hub is already imported; otherwise
    :func:`import_lightning` disables them, or :func:`set_hub_progress_bars` for a command that runs no pass."""
    try:
        level = LogLevel(level)
    except ValueError:
        raise ValueError(f"unknown log level {level!r}: one of {', '.join(m.value for m in LogLevel)}") from None
    root = logging.getLogger()
    # An earlier call's record holds while the logging is still the one it set up: its root state is the one to keep.
    pending = dict(_LIGHTNING_PENDING) if _LIGHTNING_PENDING.get("handler") in root.handlers else {}
    before = pending.get("root", (root.level, root.hasHandlers()))
    handler = _set_up_logging(level, hub_bars="huggingface_hub" in sys.modules)
    _LIGHTNING_PENDING.clear()
    if "lightning" not in sys.modules or pending:  # imported since an earlier call: import_lightning still sets it up
        _LIGHTNING_PENDING.update(root=before, level=level, handler=handler)


DOWNLOAD_MODELS_HELP = (
    "Download ESM3, the aggregator model and the esm-codes scoring bundles from Hugging Face into its cache and "
    "verify their sha256, so that later runs work offline (HF_HUB_OFFLINE=1). Download only: no model is loaded and "
    "no GPU is used.")

DOWNLOAD_MODELS_SYSTEM_HELP = (
    "Fetch only this residue-code system's bundle (repeatable; an esm-codes scoring system such as esm-codes-v1 or "
    "a structure-code system such as esm-codes-s8). Default: the bundles of every registered system. ESM3 and the "
    "aggregator are always fetched.")


def download_models_command(systems=None):
    """The ``download-models`` command of ``fm-search``, ``fm-embedding`` and ``inference``: ESM3 (the pinned
    snapshot), the aggregator and the esm-codes bundles of every registered system (or of ``systems``), into the
    Hugging Face cache, sha256-verified, so later runs work with ``HF_HUB_OFFLINE=1``. Download only: no model is
    built, torch is not imported and no GPU is touched (a GPU login node is safe). Unknown system names are refused
    before anything is downloaded."""
    import typer
    from foldmatch.search import scoring_system
    from foldmatch.structural import system as structure_system
    from foldmatch.utils import model
    from foldmatch.utils.esm import loaders
    known_v = scoring_system.known_names()
    known_s = structure_system.known_names()
    known = known_v + known_s
    names = list(dict.fromkeys(systems)) if systems else list(known)
    for name in names:
        if name not in known:
            raise typer.BadParameter(f"unknown residue-code system {name!r}; this FoldMatch knows: "
                                     f"{', '.join(known) or 'none'}", param_hint="--system")
    snapshot = loaders.download_esm3_snapshot()
    typer.echo(f"ESM3: {loaders.ESM_REPO_ID}@{loaders.ESM_REVISION}, weights sha256 verified, in {snapshot}")
    aggregator = model.download_aggregator_weights()
    typer.echo(f"aggregator: {model.REPO_ID}@{model.REVISION}, sha256 verified, in {aggregator.parent}")
    v_names = [n for n in names if n in known_v]
    if v_names:
        for name, files in model.download_esm_codes_bundles(v_names).items():
            s = scoring_system.get(name)
            folder = Path(files[scoring_system.BUNDLE_JSON]).parent
            typer.echo(f"esm-codes bundle {name}: {s.bundle_repo}@{s.bundle_revision}, {len(files)} files, sha256 "
                       f"verified, in {folder}")
    s_names = [n for n in names if n in known_s]
    if s_names:
        for name, files in structure_system.download_bundles(s_names).items():
            s = structure_system.get(name)
            folder = Path(files[s.bundle_json]).parent
            typer.echo(f"structure-code bundle {name}: {s.bundle_repo}@{s.bundle_revision}, {len(files)} files, "
                       f"sha256 verified, in {folder}")
