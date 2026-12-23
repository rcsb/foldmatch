"""ESM3: the pinned snapshot, its weights check, the model builder and the per-residue embedding.

torch and esm are imported only by the functions that build or run the model, so the pins, the weights check and
:func:`download_esm3_snapshot` (``download-models``) work in processes without torch, and importing this module
never touches a GPU.
"""
from __future__ import annotations

import functools
import hashlib
import os
import re
import threading
import weakref
from contextlib import contextmanager
from pathlib import Path

import httpx
from huggingface_hub import hf_hub_download, snapshot_download, try_to_load_from_cache
from huggingface_hub.errors import LocalEntryNotFoundError

from foldmatch.errors import hub_client_closed, one_line

ESM_REPO_ID = "rcsb/rcsb-esm"
# Pinned: the aggregator and everything calibrated downstream read these weights as frozen
# features, so a new upload to the repo must not change them silently.
ESM_REVISION = "636acb420daf674df37ab0220f56061a5de2f169"
ESM_WEIGHTS_FILE = "data/weights/esm3_sm_open_v1.pth"
# The same blob is served by rcsb/rcsb-esm@636acb42 and the EvolutionaryScale/esm3-sm-open-v1 snapshots.
ESM_WEIGHTS_SHA256 = "5ead5a135c658068db6a4f1b933e72d6110992c4668822e1c0e2dcc53e38acd9"

_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
# Files fully hashed by this process, keyed by identity, so one process never hashes the
# same file twice. Nothing is written to disk: the Hugging Face cache may be shared or read-only.
_hashed = {}


class EsmWeightsMismatchError(ValueError):
    """The ESM3 weights file is not the pinned release (``ESM_WEIGHTS_SHA256``).

    A ``ValueError``, so the command-line tools report it as a one-line
    ``Error: ...`` with its remedy instead of a traceback.
    """


class DataRoot:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            instance = super().__new__(cls)
            instance.path = _esm_snapshot()
            cls._instance = instance
        return cls._instance

    def get(self):
        return self.path


def data_root():
    return DataRoot().get()


def _esm_snapshot():
    # A file that was not in the cache before this call is hashed once after its download;
    # a cached one is checked by its blob name only (see verify_esm_weights).
    cached = isinstance(
        try_to_load_from_cache(ESM_REPO_ID, ESM_WEIGHTS_FILE, revision=ESM_REVISION), str
    )
    path = _snapshot()
    verify_esm_weights(path / ESM_WEIGHTS_FILE, full_hash=not cached)
    return path


def _snapshot(*, cache_dir=None) -> Path:
    """The pinned ESM3 snapshot folder (``ESM_REPO_ID`` at ``ESM_REVISION``) through ``snapshot_download``: the cached
    one, else a download. Neither (offline, or the Hub unreachable) is a ``FileNotFoundError``."""
    try:
        return Path(snapshot_download(repo_id=ESM_REPO_ID, revision=ESM_REVISION, cache_dir=cache_dir))
    except (LocalEntryNotFoundError, RuntimeError) as e:   # offline or Hub unreachable, and not cached
        if isinstance(e, RuntimeError) and not hub_client_closed(e):
            raise
        reason = "the Hugging Face Hub is unreachable" if isinstance(e, RuntimeError) else one_line(e)
        raise FileNotFoundError(f"ESM3 snapshot {ESM_REPO_ID}@{ESM_REVISION} is not in the Hugging Face cache and "
                                f"could not be downloaded ({reason})") from e


def verify_esm_weights(weights_path, full_hash=False):
    """Check that ``weights_path`` holds the pinned ESM3 weights (``ESM_WEIGHTS_SHA256``).

    In the Hugging Face cache layout the file is a symlink to ``blobs/<sha256>``, so the
    blob name already is the content hash and the check costs nothing. When the layout
    hides it (``local_dir`` downloads, copied snapshots, filesystems without symlinks), or
    when ``full_hash`` is set, the file is hashed, once per process.
    Returns ``"blob-name"`` or ``"sha256"``, the way the file was verified.
    """
    weights_path = Path(weights_path)
    resolved = Path(os.path.realpath(weights_path))
    if not full_hash and resolved.parent.name == "blobs" and _SHA256_HEX.fullmatch(resolved.name):
        _check_esm_sha256(weights_path, resolved.name)
        return "blob-name"
    _check_esm_sha256(weights_path, _sha256_once(resolved))
    return "sha256"


def _sha256_once(resolved):
    """The sha256 of the file ``resolved``, hashed at most once per process for one file identity."""
    stat = resolved.stat()
    key = (str(resolved), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if key not in _hashed:
        _hashed[key] = _file_sha256(resolved)
    return _hashed[key]


def _check_esm_sha256(weights_path, sha256):
    if sha256 != ESM_WEIGHTS_SHA256:
        raise EsmWeightsMismatchError(
            f"ESM3 weights {weights_path} have sha256 {sha256}, expected {ESM_WEIGHTS_SHA256} "
            f"({ESM_REPO_ID}@{ESM_REVISION}). The file is corrupt or not the pinned release: "
            f"remove it and run download-models again."
        )


def _file_sha256(path, chunk_size=1 << 24):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_esm3_snapshot(*, cache_dir=None) -> Path:
    """``download-models``: fetch the pinned ESM3 snapshot (``ESM_REPO_ID`` at ``ESM_REVISION``, the snapshot
    :func:`data_root` serves) into the Hugging Face cache (``cache_dir``, else ``HF_HUB_CACHE`` / ``HF_HOME``) and
    verify the weights against ``ESM_WEIGHTS_SHA256`` by a full sha256 (once per process). Returns the snapshot folder.

    Download only: no torch, no model, no device. A cached snapshot is not downloaded again (with ``HF_HUB_OFFLINE=1``
    nothing touches the network). A cached weights file whose content differs from the pin (a truncated or corrupted
    blob, whose name alone would pass) is downloaded once more (``force_download``); it is refused
    (:class:`EsmWeightsMismatchError`) if that fails or the fresh file still differs.
    """
    snapshot = _snapshot(cache_dir=cache_dir)
    weights = snapshot / ESM_WEIGHTS_FILE
    if not weights.is_file():
        raise FileNotFoundError(
            f"ESM3 weights {ESM_WEIGHTS_FILE} are missing from the cached snapshot {snapshot} "
            f"({ESM_REPO_ID}@{ESM_REVISION}); run download-models with the Hugging Face Hub reachable "
            "(HF_HUB_OFFLINE unset)")
    try:
        verify_esm_weights(weights, full_hash=True)
        return snapshot
    except EsmWeightsMismatchError as mismatch:
        corrupt = mismatch
    try:
        hf_hub_download(repo_id=ESM_REPO_ID, filename=ESM_WEIGHTS_FILE, revision=ESM_REVISION, cache_dir=cache_dir,
                        force_download=True)
    except (OSError, ValueError, httpx.HTTPError) as e:  # offline, Hub unreachable or a dropped download, a full disk
        raise EsmWeightsMismatchError(f"{corrupt} Downloading it again failed ({type(e).__name__}: "
                                      f"{one_line(e)}).") from e
    got = _sha256_once(Path(os.path.realpath(weights)))
    if got != ESM_WEIGHTS_SHA256:
        raise EsmWeightsMismatchError(
            f"ESM3 weights {ESM_WEIGHTS_FILE} ({ESM_REPO_ID}@{ESM_REVISION}) have sha256 {got} after a fresh "
            f"download, expected {ESM_WEIGHTS_SHA256}: the file at the pinned revision is not the pinned release")
    return snapshot


def structure_encoder(device: torch.device | str = "cpu", max_unsplit: int | None = None):
    """ESM3's VQ-VAE structure encoder with its weights (``esm3_structure_encoder_v0.pth``, float32) on ``device``, with
    the chunked k-NN graph installed on it (:func:`foldmatch.utils.esm.chunked.install_chunked_knn`: chains over
    ``max_unsplit`` residues, 2,000 by default, are split; at or below that esm's own k-NN runs). ESM3 calls this (its
    ``structure_encoder_fn``) the first time it encodes coordinates, and again after :func:`esm_to_device`
    dropped the encoder."""
    import torch
    from esm.models.vqvae import StructureTokenEncoder

    from foldmatch.utils.esm.chunked import install_chunked_knn
    with torch.device(device):
        model = StructureTokenEncoder(
            d_model=1024, n_heads=1, v_heads=128, n_layers=2, d_out=128, n_codes=4096
        ).eval()
    state_dict = torch.load(
        data_root() / "data/weights/esm3_structure_encoder_v0.pth", map_location=device, weights_only=True
    )
    model.load_state_dict(state_dict)
    return install_chunked_knn(model, max_unsplit)



def get_model_tokenizers():
    from esm.tokenization import TokenizerCollection, EsmSequenceTokenizer, StructureTokenizer, \
        SecondaryStructureTokenizer, SASADiscretizingTokenizer, InterProQuantizedTokenizer, ResidueAnnotationsTokenizer

    class CustomAnnotationsTokenizer(ResidueAnnotationsTokenizer):
        def __init__(self, csv_path: str | None = None, max_annotations: int = 16):
            from esm.utils.constants import esm3 as C
            super().__init__("none", max_annotations)
            if csv_path is None:
                csv_path = str(data_root() / C.RESID_CSV)
            self.csv_path = csv_path

    return TokenizerCollection(
        sequence=EsmSequenceTokenizer(),
        structure=StructureTokenizer(),
        secondary_structure=SecondaryStructureTokenizer(kind="ss8"),
        sasa=SASADiscretizingTokenizer(),
        function=InterProQuantizedTokenizer(),
        residue_annotations=CustomAnnotationsTokenizer(),
    )


def check_max_unsplit(max_unsplit):
    """``max_unsplit``, the most residues of a chain ESM3 does not split into blocks
    (:mod:`foldmatch.utils.esm.chunked`), if it is ``None`` (the default, 2,000) or an int of at least 1; else a
    ``ValueError``."""
    if max_unsplit is not None and (isinstance(max_unsplit, bool) or not isinstance(max_unsplit, int)
                                    or max_unsplit < 1):
        raise ValueError(f"the most residues of a chain that ESM3 does not split must be an integer of at least 1, or "
                         f"None for the default; got {max_unsplit!r}")
    return max_unsplit


def esm_open(device: torch.device | str = "cpu", max_unsplit: int | None = None):
    """ESM3 with the pinned weights (``ESM_WEIGHTS_FILE``) on ``device``, in :func:`esm_to_device`'s state.

    Lean load: ESM3 is built on the meta device without initialising it (:func:`_meta_build`), and the tensors of the
    weights file (bfloat16, as stored) become the model's parameters (:func:`_assign_weights`: read onto the GPU on
    CUDA, memory-mapped elsewhere; ``load_state_dict(..., assign=True)``, strict); a tensor still on the meta device
    after that is refused (:func:`_refuse_meta_tensors`). Off CUDA the weights are then cast to float32 once, on
    ``device``, whatever torch's default dtype (the eager build followed ``torch.get_default_dtype()``); on CUDA they
    stay bfloat16, so the GPU never holds the float32 copy (5.2 GiB) the eager build made next to them. Then
    :func:`esm_to_device`, as for the eager build. No random number is drawn (the eager build's initialisation drew
    them from torch's generator).

    With torch's default dtype float32 (torch's own default), the state is the eager build's (a randomly initialised
    float32 ESM3 on ``device``, the weights copied into it, then :func:`esm_to_device`), bit for bit: every parameter
    comes from the file, whose tensors are all bfloat16, and a bfloat16 value is exact in float32 (and is itself after
    the CUDA cast back to bfloat16); the only buffers the file does not hold, the rotary frequencies, are recomputed
    by :func:`esm_to_device` in both; no other buffer holds a tensor (each rotary ``scale`` is ``None``).

    The trunk's geometric attention (block 0) gets the query-chunked forward
    (:func:`foldmatch.utils.esm.chunked.install_chunked_geometric_attention`), and the structure encoder ESM3 builds
    from :func:`structure_encoder` the chunked k-NN graph: for chains over ``max_unsplit`` residues (``None``:
    2,000) both run in blocks of rows, without their L x L tensors; at or below that esm's own code runs, so their rows
    are unchanged (above it they can differ in their last bits). The limit belongs to this model: an
    encoder it rebuilds after :func:`esm_to_device` has it too, other models do not.
    """
    import torch
    from esm.models.esm3 import ESM3

    from foldmatch.utils.esm.chunked import install_chunked_geometric_attention
    check_max_unsplit(max_unsplit)  # before the load
    device = torch.device(device)
    weights = data_root() / ESM_WEIGHTS_FILE
    with _meta_build():
        model = ESM3(
            d_model=1536,
            n_heads=24,
            v_heads=256,
            n_layers=48,
            structure_encoder_fn=structure_encoder if max_unsplit is None else
            functools.partial(structure_encoder, max_unsplit=max_unsplit),
            structure_decoder_fn=lambda x: x,
            function_decoder_fn=lambda x: x,
            tokenizers=get_model_tokenizers(),
        ).eval()
    _assign_weights(model, weights, device)
    install_chunked_geometric_attention(model, max_unsplit)  # per instance; esm_to_device and later moves keep it
    if device.type != "cuda":  # CPU and MPS run ESM3 in float32 (esm_to_device)
        model.to(device=device, dtype=torch.float32)
    return esm_to_device(model, device)


# In-place initialisers skipped on meta tensors by _meta_build: torch.nn.init's (those that dispatch through
# __torch_function__ arrive whole) and Tensor's in-place fills and random draws (the other nn.init functions and the
# modules' own resets call these). Each only writes values, which a meta tensor does not have.
_META_INIT_SKIPPED = frozenset({
    "uniform_", "normal_", "trunc_normal_", "constant_", "ones_", "zeros_", "eye_", "dirac_", "xavier_uniform_",
    "xavier_normal_", "kaiming_uniform_", "kaiming_normal_", "orthogonal_", "sparse_",
    "fill_", "zero_", "random_", "exponential_", "bernoulli_", "log_normal_", "cauchy_", "geometric_",
})


@contextmanager
def _meta_build():
    """Build modules on the meta device (``torch.device("meta")``) without initialising them, in this thread only.

    Every parameter is then an empty meta tensor, to be replaced by :func:`_assign_weights`. Initialising one would
    write no value: in-place initialisers (``_META_INIT_SKIPPED``) on a meta tensor return it unchanged. Without
    this, initialising meta tensors (``normal_`` for the embeddings) and computing the rotary frequencies on the meta
    device run PyTorch's Python meta kernels (``torch._refs``), whose first call imports ``torch._dynamo``,
    ``torch._inductor`` and sympy (seconds; 6.9 s for sympy alone on a NERSC node), none of which a query imports
    otherwise (checked for ``fm-search query structure``). For the same reason, and so that the rotary frequencies are
    real tensors when :func:`_refuse_meta_tensors` checks for meta tensors (without it every load is refused),
    ``torch.arange`` without a device runs on the CPU: in ESM3 it computes the rotary frequencies (``inv_freq``),
    non-persistent buffers the weights file does not hold, which are then CPU tensors with the values of an eager CPU
    build, and which :func:`esm_to_device` recomputes for the model's device.

    A ``TorchFunctionMode``, like ``torch.device`` itself: it acts in the thread that entered it, so modules built
    meanwhile in other threads are initialised as usual.
    """
    import torch
    from torch.overrides import TorchFunctionMode

    class _SkipInit(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if getattr(func, "__name__", None) in _META_INIT_SKIPPED:
                target = args[0] if args else kwargs.get("tensor")
                if isinstance(target, torch.Tensor) and target.is_meta:
                    return target
            elif func is torch.arange and kwargs.get("device") is None:
                kwargs = {**kwargs, "device": "cpu"}
            return func(*args, **kwargs)

    with torch.device("meta"), _SkipInit():
        yield


def _assign_weights(model, weights, device):
    """Make the tensors of the weights file ``weights`` the parameters and persistent buffers of ``model`` (built
    by :func:`_meta_build`), assigned as they are (``load_state_dict(..., assign=True)``, strict: the file holds
    exactly the model's parameters and persistent buffers, with their shapes). Refuses a model with a tensor left on
    the meta device. How the file is read depends on ``device``, the device ESM3 will run on:

    * CUDA: read onto ``device`` (``torch.load(..., map_location=device)``, as before the lean load), each tensor
      through a host buffer of its own size. The tensors have to be copied to the GPU anyway, so a memory map would
      save nothing there, and every page of the file read through it would count in the process's resident memory
      until the copy ends.
    * Elsewhere (CPU, MPS): memory-mapped (``torch.load(..., mmap=True)``: no copy in memory); the caller casts the
      tensors to float32 once.

    A file that is missing or damaged fails as it did before the lean load (``torch.load`` without ``mmap``). On
    CUDA the file is read that way, so ``torch.load``'s own error stands; a missing CUDA or device index fails first
    with torch's own error, as when the eager build created its first tensor there (``torch.load``'s device check
    would instead advise passing another ``map_location``). Elsewhere a file that is not a zip archive (empty, or
    overwritten) is read again without ``mmap``, for ``torch.load``'s own error (``EOFError``, ``UnpicklingError``)
    rather than its ``mmap`` advice to save the file again in the zip format.
    """
    import torch
    if device.type == "cuda":
        _touch_cuda(device)
        state_dict = torch.load(weights, map_location=device, weights_only=True)
    else:
        try:
            state_dict = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)
        except RuntimeError:
            with open(weights, "rb") as f:
                if f.read(4) == b"PK\x03\x04":  # a zip archive (torch.save's format): torch.load's error stands
                    raise
            state_dict = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, assign=True)
    del state_dict
    _refuse_meta_tensors(model, weights)


def _touch_cuda(device):
    """Create an empty tensor on the CUDA ``device``: without CUDA, or for a device index that does not exist, this
    raises torch's own error, as the eager build's first tensor there did."""
    import torch
    torch.empty(0, device=device)


def _refuse_meta_tensors(model, weights):
    """A :class:`~foldmatch.errors.RefusalError` if a parameter, buffer or tensor attribute of a module of ``model`` is
    still on the meta device after loading ``weights``: one the file does not hold and nothing computed. If the
    installed esm is not the one FoldMatch requires (:func:`_required_esm`), the message says to reinstall it;
    otherwise it names the esm and torch the lean load does not support."""
    import torch
    left = []
    for prefix, module in model.named_modules():
        tensors = {**module._parameters, **module._buffers,
                   **{k: v for k, v in vars(module).items() if isinstance(v, torch.Tensor)}}
        left += [f"{prefix}.{name}".lstrip(".") for name, t in tensors.items()
                 if isinstance(t, torch.Tensor) and t.is_meta]
    if left:
        from importlib.metadata import version

        from foldmatch.errors import RefusalError
        found = (f"{type(model).__name__} has {len(left)} tensor(s) on the meta device after loading {weights} "
                 f"({', '.join(left[:3])}{', ...' if len(left) > 3 else ''}): neither the weights file nor FoldMatch "
                 f"provides them")
        installed, required = version("esm"), _required_esm()
        if required is not None and installed != required:
            raise RefusalError(f"{found}; esm {installed} is installed but FoldMatch requires esm {required}: "
                               f"reinstall FoldMatch's pinned esm")
        raise RefusalError(f"{found}; FoldMatch's lean ESM3 load does not support esm {installed} with torch "
                           f"{torch.__version__}")


def _required_esm():
    """The esm version FoldMatch's installed metadata pins (``esm==X``), or ``None`` if it cannot be read."""
    from importlib.metadata import PackageNotFoundError, requires
    try:
        requirements = requires("foldmatch") or []
    except PackageNotFoundError:
        return None
    for requirement in requirements:
        pinned = re.fullmatch(r"esm\s*==\s*([^\s;,]+)\s*(;.*)?", requirement.strip())
        if pinned:
            return pinned.group(1)
    return None


def esm_to_device(model, device):
    """Put ESM3 on ``device`` in the state esm 3.2.3's ``ESM3.from_pretrained`` left it in: the state of the rows
    FoldMatch's aggregator and residue-code heads were trained on (``curated-esm3``; S8's store). esm 3.5.1's
    ``from_pretrained`` (which FoldMatch does not call) builds the model otherwise: its parameters on the meta device
    and its buffers on the CPU, then moved, so on CUDA its rotary frequencies are the CPU's.

    * The rotary frequencies (``inv_freq``, a buffer the weights file does not hold) are recomputed: on CUDA on the
      device itself, as esm 3.2.3's ``from_pretrained`` built the model there; elsewhere (CPU, MPS) on the CPU, then
      moved. torch computes them differently on CPU and CUDA (and MPS), and a model keeps the values it was built
      with: :func:`esm_open`'s lean build computes them on the CPU for every device (:func:`_meta_build`), for the
      ``FoldMatch`` class and the Lightning commands alike, so without this ESM3 on CUDA would keep the CPU's values,
      while esm 3.2.3 built it on CUDA with CUDA's. On MPS the CPU values keep the rows closest to the CPU's.
    * On CUDA, the weights are cast to bfloat16, as ``from_pretrained`` does there; ESM3's own forward also runs
      under bfloat16 autocast on CUDA. On the CPU and on MPS the model stays float32: ``from_pretrained`` casts on MPS
      too, but ESM3's forward enables autocast only on CUDA, so float32 inputs then reach bfloat16 layers and the MPS
      backend aborts the process.
    * The structure encoder is built lazily on the model's device the first time coordinates are encoded
      (:func:`structure_encoder`, from its float32 weights, with the chunked k-NN graph), after the cast, so it stays
      float32, as in ``from_pretrained``. One already built is dropped, so the cast never reaches it.
    * The chunked geometric attention :func:`esm_open` installed on the trunk stays: it is an attribute of the
      module, which moves and casts keep.

    Called by :func:`esm_open` and, for the Lightning commands (which build ESM3 on the CPU and let Lightning move it),
    by each module's ``on_predict_start``. Anything that is not a ``torch.nn.Module`` (a test stand-in) is returned
    unchanged. Returns the model.
    """
    import torch
    if not isinstance(model, torch.nn.Module):
        return model
    from esm.layers.rotary import RotaryEmbedding
    device = torch.device(device)
    model.to(device)
    if getattr(model, "_structure_encoder", None) is not None:
        model._structure_encoder = None
    for module in model.modules():
        if isinstance(module, RotaryEmbedding):
            module.device = device
            module.inv_freq = module._compute_inv_freq(device if device.type == "cuda" else "cpu").to(device)
            module._seq_len_cached = 0
            module._cos_cached = module._sin_cached = module._cos_k_cached = module._sin_k_cached = None
    if device.type == "cuda":
        model.to(torch.bfloat16)
    return model


# One re-entrant lock per ESM3 model. geometric_attention_off flips a flag on the model itself,
# so a forward on the same model in another thread must not run while the flag is off.
_MODEL_LOCKS = weakref.WeakKeyDictionary()
_MODEL_LOCKS_GUARD = threading.Lock()
_SHARED_LOCK = threading.RLock()  # for objects that cannot be weakly referenced


def _model_lock(model):
    with _MODEL_LOCKS_GUARD:
        try:
            lock = _MODEL_LOCKS.get(model)
            if lock is None:
                lock = _MODEL_LOCKS[model] = threading.RLock()
        except TypeError:
            lock = _SHARED_LOCK
        return lock


@contextmanager
def geometric_attention_off(model, off=True):
    """Switch off ESM3's geometric attention (block 0) for the duration of the block, then restore it.

    Without coordinates every frame is masked, so geometric attention adds exactly zero to the
    residue stream, but it still computes O(L^2) terms per head. esm's own code also holds them in
    memory (ESM3 ran out of memory at 2,750 aa on a 40 GB A100, and fits 16,000 aa in about 10 GiB
    with it off); on a model from :func:`esm_open`, chains over its limit (2,000 residues by default) compute them in
    blocks of rows (:mod:`foldmatch.utils.esm.chunked`), and switching off still saves that
    compute. The embeddings are bit-identical (checked on GPU for 300-2,000 aa and on CPU for
    300-1,000 aa).

    The flag belongs to the model, which other threads may share, so the block holds the model's
    lock (also with ``off=False``): a forward on the same model in another thread that goes
    through :func:`per_residue_embedding` waits, instead of running without geometric attention.
    """
    with _model_lock(model):
        blocks = [block for block in model.transformer.blocks if block.use_geom_attn] if off else []
        for block in blocks:
            block.use_geom_attn = False
        try:
            yield
        finally:
            for block in blocks:
                block.use_geom_attn = True


def per_residue_embedding(model, esm_prot):
    """ESM3 per-residue embedding of one protein, float32 (L + 2, 1536) with BOS and EOS: the residue stream after
    the last transformer block, before the final norm (the ``per_residue_embedding`` of esm's
    ``forward_and_sample``, bit for bit).

    ``model.encode`` and the forward run under ``torch.inference_mode()``, and the forward stops after the last block
    (:func:`_forward_rows`: no final norm, no output heads, no list of every block's hidden states, no sampling).
    The rows returned are a copy made after leaving inference mode, so outside it they are a normal tensor: it can be
    changed in place or used in computations autograd records (inside an enclosing inference mode, as in a
    Lightning pass, the copy is an inference tensor). One (L + 2, 1536) float32 copy.

    Every FoldMatch encode runs here, so in inference mode. ESM3 builds its structure encoder lazily, the first time
    it encodes coordinates, and keeps it: built inside inference mode, its weights are inference tensors, and an
    encode of coordinates by the same model with autograd recording (outside inference mode and ``no_grad``) then
    fails ("Inference tensors cannot be saved for backward").

    Sequence-only proteins (no coordinates) run without geometric attention; proteins with coordinates take ESM3's
    path, with, on a model from :func:`esm_open`, the geometric attention and the structure encoder's k-NN graph
    computed in blocks of rows for proteins over its limit, 2,000 residues by default
    (:mod:`foldmatch.utils.esm.chunked`; at or below that, esm's code). Every call holds the model's lock, so calls on
    one model from several threads run one at a time (calls on different models do not wait).
    """
    import torch
    with geometric_attention_off(model, off=esm_prot.coordinates is None):
        with torch.inference_mode():
            rows = _forward_rows(model, model.encode(esm_prot))
    # The copy, after inference mode; float32 as esm's logits return it (on CUDA the forward's bfloat16 stream is
    # cast, which is the copy; on the CPU and MPS the stream is float32 and is copied)
    return rows.to(torch.float32, copy=True)


def _forward_rows(model, protein_tensor):
    """The rows of one encoded protein (an ``ESMProteinTensor``), ``(L + 2, d_model)`` in the forward's dtype
    (bfloat16 on CUDA, float32 elsewhere): esm 3.5.1's ``ESM3.forward_and_sample`` -> ``ESM3.logits`` ->
    ``ESM3.forward`` with the same input tracks, stopped after the last transformer block (esm/models/esm3.py).

    * ``forward_and_sample``: the missing tracks filled with ``ESMProteinTensor.empty``'s defaults, a batch of one on
      the model's device.
    * ``logits``: per-residue pLDDT 1 where one of a residue's atoms has finite coordinates, else 0 (none without
      coordinates), average pLDDT 1, no chain or sequence ids, bfloat16 autocast on CUDA only.
    * ``forward``: :func:`_forward_to_last_block`.
    """
    import contextlib

    import attr
    import torch
    from esm.sdk.api import ESMProteinTensor
    from esm.utils.sampling import _BatchedESMProteinTensor

    # forward_and_sample
    filled = attr.evolve(protein_tensor)
    defaults = ESMProteinTensor.empty(len(protein_tensor) - 2, tokenizers=model.tokenizers,
                                      device=protein_tensor.device)
    for track in attr.fields(ESMProteinTensor):
        if getattr(filled, track.name, None) is None:
            setattr(filled, track.name, getattr(defaults, track.name, None))
    if len(filled) <= 0:
        raise ValueError("No input data provided")
    batch = _BatchedESMProteinTensor.from_protein_tensor(filled)
    batch.to(next(model.parameters()).device)

    # logits
    device = torch.device(batch.device)
    if batch.coordinates is None:
        per_res_plddt = None
    else:
        per_res_plddt = batch.coordinates.isfinite().all(dim=-1).any(dim=-1).float()
    with (torch.autocast(enabled=True, device_type=device.type, dtype=torch.bfloat16) if device.type == "cuda"
          else contextlib.nullcontext()):
        x = _forward_to_last_block(
            model,
            sequence_tokens=batch.sequence,
            structure_tokens=batch.structure,
            ss8_tokens=batch.secondary_structure,
            sasa_tokens=batch.sasa,
            function_tokens=batch.function,
            residue_annotation_tokens=batch.residue_annotations,
            average_plddt=torch.tensor(1.0, device=batch.device),
            per_res_plddt=per_res_plddt,
            structure_coords=batch.coordinates,
            chain_id=None,
            sequence_id=None,
        )
    return x.to(device)[0]


def _forward_to_last_block(model, *, sequence_tokens=None, structure_tokens=None, ss8_tokens=None, sasa_tokens=None,
                           function_tokens=None, residue_annotation_tokens=None, average_plddt=None,
                           per_res_plddt=None, structure_coords=None, chain_id=None, sequence_id=None):
    """esm 3.5.1's ``ESM3.forward`` up to its transformer stack, verbatim (the input tracks and their defaults, the
    backbone frames, the structure tokens at special positions, the input encoder), then the stack's blocks one
    after the other as ``TransformerStack.forward`` runs them, returning the residue stream after the last block:
    the stack's ``embedding`` output, which ``forward_and_sample`` returns as ``per_residue_embedding``. Not run: the
    final norm, the output heads, the tuple of every block's hidden states, attention weights. A block returns
    ``(x, attention weights)`` in esm 3.5.1 (``x`` alone in esm 3.2.3); both are taken. Each block applies its own
    geometric-attention flag (:func:`geometric_attention_off`)."""
    import torch
    from esm.utils.constants import esm3 as C
    from esm.utils.structure.affine3d import build_affine3d_from_coordinates

    try:
        L, device = next(
            (x.shape[1], x.device)
            for x in [sequence_tokens, structure_tokens, ss8_tokens, sasa_tokens, structure_coords,
                      function_tokens, residue_annotation_tokens]
            if x is not None
        )
    except StopIteration:
        raise ValueError("At least one of the inputs must be non-None")

    t = model.tokenizers
    defaults = lambda x, tok: (  # noqa: E731  (as in esm)
        torch.full((1, L), tok, dtype=torch.long, device=device) if x is None else x
    )
    sequence_tokens = defaults(sequence_tokens, t.sequence.mask_token_id)
    ss8_tokens = defaults(ss8_tokens, C.SS8_PAD_TOKEN)
    sasa_tokens = defaults(sasa_tokens, C.SASA_PAD_TOKEN)
    average_plddt = defaults(average_plddt, 1).float()
    per_res_plddt = defaults(per_res_plddt, 0).float()
    chain_id = defaults(chain_id, 0)

    if residue_annotation_tokens is None:
        residue_annotation_tokens = torch.full((1, L, 16), C.RESIDUE_PAD_TOKEN, dtype=torch.long, device=device)

    if function_tokens is None:
        function_tokens = torch.full((1, L, 8), C.INTERPRO_PAD_TOKEN, dtype=torch.long, device=device)

    if structure_coords is None:
        structure_coords = torch.full((1, L, 3, 3), float("nan"), dtype=torch.float, device=device)

    structure_coords = structure_coords[..., :3, :]  # In case we pass in an atom14 or atom37 repr
    affine, affine_mask = build_affine3d_from_coordinates(structure_coords)

    structure_tokens = defaults(structure_tokens, C.STRUCTURE_MASK_TOKEN)
    assert structure_tokens is not None
    structure_tokens = (
        structure_tokens.masked_fill(structure_tokens == -1, C.STRUCTURE_MASK_TOKEN)
        .masked_fill(sequence_tokens == C.SEQUENCE_BOS_TOKEN, C.STRUCTURE_BOS_TOKEN)
        .masked_fill(sequence_tokens == C.SEQUENCE_PAD_TOKEN, C.STRUCTURE_PAD_TOKEN)
        .masked_fill(sequence_tokens == C.SEQUENCE_EOS_TOKEN, C.STRUCTURE_EOS_TOKEN)
        .masked_fill(sequence_tokens == C.SEQUENCE_CHAINBREAK_TOKEN, C.STRUCTURE_CHAINBREAK_TOKEN)
    )

    x = model.encoder(
        sequence_tokens,
        structure_tokens,
        average_plddt,
        per_res_plddt,
        ss8_tokens,
        sasa_tokens,
        function_tokens,
        residue_annotation_tokens,
    )

    # TransformerStack.forward (esm/layers/transformer_stack.py), without the hidden states and the final norm
    if chain_id is None:
        chain_id = torch.ones(size=x.shape[:-1], dtype=torch.int64, device=x.device)
    for block in model.transformer.blocks:
        x = block(x, sequence_id, affine, affine_mask, chain_id)
        if isinstance(x, tuple):
            x = x[0]
    return x
