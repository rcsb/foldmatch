"""ESM3: the pinned snapshot, its weights check, the model builder and the per-residue embedding.

torch and esm are imported only by the functions that build or run the model, so the pins, the weights check and
:func:`download_esm3_snapshot` (``download-models``) work in processes without torch, and importing this module
never touches a GPU.
"""
from __future__ import annotations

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


def structure_encoder(device: torch.device | str = "cpu"):
    import torch
    from esm.models.vqvae import StructureTokenEncoder
    with torch.device(device):
        model = StructureTokenEncoder(
            d_model=1024, n_heads=1, v_heads=128, n_layers=2, d_out=128, n_codes=4096
        ).eval()
    state_dict = torch.load(
        data_root() / "data/weights/esm3_structure_encoder_v0.pth", map_location=device, weights_only=True
    )
    model.load_state_dict(state_dict)
    return model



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


def esm_open(device: torch.device | str = "cpu"):
    import torch
    from esm.models.esm3 import ESM3
    with torch.device(device):
        model = ESM3(
            d_model=1536,
            n_heads=24,
            v_heads=256,
            n_layers=48,
            structure_encoder_fn=structure_encoder,
            structure_decoder_fn=lambda x: x,
            function_decoder_fn=lambda x: x,
            tokenizers=get_model_tokenizers(),
        ).eval()
    state_dict = torch.load(
        data_root() / ESM_WEIGHTS_FILE, map_location=device, weights_only=True
    )
    model.load_state_dict(state_dict)
    return esm_to_device(model, device)


def esm_to_device(model, device):
    """Put ESM3 on ``device`` in the state esm 3.2.3's ``ESM3.from_pretrained`` left it in: the state of the rows
    FoldMatch's aggregator and residue-code heads were trained on (``curated-esm3``; S8's store). esm 3.5.1's
    ``from_pretrained`` (which FoldMatch does not call) builds the model otherwise: its parameters on the meta device
    and its buffers on the CPU, then moved, so on CUDA its rotary frequencies are the CPU's.

    * The rotary frequencies (``inv_freq``, a buffer the weights file does not hold) are recomputed: on CUDA on the
      device itself, as esm 3.2.3's ``from_pretrained`` built the model there; elsewhere (CPU, MPS) on the CPU, then
      moved. torch computes them differently on CPU and CUDA (and MPS), and a model keeps the values of the device it
      was built on, so without this the Lightning commands (ESM3 built on the CPU, moved by Lightning) and the
      ``FoldMatch`` class (built on the device) would differ. On MPS the CPU values keep the rows closest to the CPU's.
    * On CUDA, the weights are cast to bfloat16, as ``from_pretrained`` does there; ESM3's own forward also runs
      under bfloat16 autocast on CUDA. On the CPU and on MPS the model stays float32: ``from_pretrained`` casts on MPS
      too, but ESM3's forward enables autocast only on CUDA, so float32 inputs then reach bfloat16 layers and the MPS
      backend aborts the process.
    * The structure encoder is built lazily on the model's device the first time coordinates are encoded
      (:func:`structure_encoder`, from its float32 weights), after the cast, so it stays float32, as in
      ``from_pretrained``. One already built is dropped, so the cast never reaches it.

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
    residue stream, but it still allocates an O(L^2) tensor per head: ESM3 ran out of memory at
    2,750 aa on a 40 GB A100, and fits 16,000 aa in about 10 GiB with it off. The embeddings are
    bit-identical (checked on GPU for 300-2,000 aa and on CPU for 300-1,000 aa).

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

    Sequence-only proteins (no coordinates) run without geometric attention; proteins with
    coordinates take ESM3's path unchanged. Every call holds the model's lock, so calls on one
    model from several threads run one at a time (calls on different models do not wait).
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
