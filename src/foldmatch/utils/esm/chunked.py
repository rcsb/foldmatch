"""Long chains (over 2,000 residues by default) through ESM3 without its L x L tensors: query-chunked geometric
attention in the trunk and a chunked k-NN graph in the VQ-VAE structure encoder, installed on the model instances
FoldMatch builds.

Both of esm 3.5.1's steps hold an L x L (or larger) tensor:

* ``GeometricReasoningOriginalImpl.forward`` (esm/layers/geom_attention.py:52-149, block 0 of ESM3's trunk, the only
  trunk block with geometric attention) builds a (B, 256, L, L, 3) float32 difference tensor for its distance term
  (3 KiB per pair of positions) and (B, 256, L, L) terms: a structure input of 1,421 aa takes about 12 GiB per call
  on the Mac CPU; 20 GiB at 2,000 aa and out of memory by 4,000 aa on an 80 GB A100 (esm 3.2.3, same code).
* ``misc.knn_graph`` (esm/utils/misc.py:135-177; ``StructureTokenEncoder.find_knn_edges`` calls it through the module
  global ``esm.models.vqvae.knn_graph``) builds (B, L, L) distances, masks and a full sort, about 50 bytes per pair.

Each attention row (query) and each k-NN row is independent of the others: its logits need that query and every key,
its softmax and its sort run over keys only. :func:`_geom_attention_chunked` and :func:`_knn_graph_chunked` run esm's
operations, in esm's order and with esm's dtypes, on blocks of at most ``_PAIR_BUDGET`` query rows x keys (2^18), and
concatenate the blocks. One block holding every row gives esm's bits. Split, only the row count of two batched
matmuls changes (rotation term, inner size 3; attention x values, inner size L), and a BLAS can round a matmul
differently for another row count. With the threshold lowered, on the Mac CPU 3 of 9 real chains of 295-1,598 aa
(MPS: 2 of 3) got rows that differ from esm's at the last float32 bits (at most 2.75e-6 relative L2 per row), the
others esm's bits; structure tokens and k-NN edges and masks were esm's for all (P12 C5 evidence).

Only chains of more than ``_MAX_UNSPLIT_RESIDUES`` (2,000) residues are split, on every device (D4 (a)), unless the
model was built with a limit of its own (``max_unsplit`` of the two installers, from ``loaders.esm_open`` and
``FoldMatch(max_unsplit_res=...)``: less memory for shorter chains, whose rows can then differ in the last bits as
above). At or below the limit the hook calls esm's own function (``GeometricReasoningOriginalImpl.forward``;
``StructureTokenEncoder.find_knn_edges``, hence esm's ``knn_graph``), so rows and structure tokens are
bit-identical to esm's by construction, on any device and BLAS.

Residues, the same count in both hooks: the residues N of the protein ESM3 encodes (``len(ESMProtein)``, the rows
of its coordinates). The VQ-VAE's k-NN sees N positions (``coords`` (B, N, 3, 3)). The trunk sees N + 2 positions,
because ``ESM3.encode`` adds BOS and EOS to every protein, so the trunk hook counts its sequence positions minus 2
(``_TRUNK_SPECIAL_TOKENS``). With a batch the count is the padded length, shared by the batch (FoldMatch always runs
one protein, B = 1); the pair budget counts query rows x keys per protein, so a block of a batch of B holds B times
as many pairs. A chain is split, by both hooks, if and only if N is over the model's limit.

Installed per instance, never by rebinding an esm class attribute or module global for the whole process:

* :func:`install_chunked_geometric_attention`: on each trunk module whose forward is esm's
  ``GeometricReasoningOriginalImpl.forward`` (block 0's ``geom_attn``), an instance attribute ``forward`` (what
  ``nn.Module.__call__`` calls); called by ``loaders.esm_open``, so the ``FoldMatch`` class, the queries and the
  Lightning build commands get it. It survives ``esm_to_device`` and Lightning's moves (``Module.to`` keeps instance
  attributes). The VQ-VAE's own geometric blocks attend over 16 neighbours and are not touched.
* :func:`install_chunked_knn`: on a ``StructureTokenEncoder``, an instance attribute ``find_knn_edges`` (the
  staticmethod ``encode_local_structure`` calls as ``self.find_knn_edges``); called by ``loaders.structure_encoder``,
  which ESM3 calls to build its encoder lazily (``structure_encoder_fn``), so an encoder rebuilt after
  ``esm_to_device`` drops one gets it too.

ESM3s and encoders built otherwise (esm's ``from_pretrained``, a test's own builder) keep esm's code. Not in this
module: the query-only VQ-VAE (P12 D5) and every other speed change.
"""
from __future__ import annotations

import functools
from math import sqrt

import torch
from einops import rearrange
from esm.layers.geom_attention import GeometricReasoningOriginalImpl
from esm.models.vqvae import StructureTokenEncoder
from esm.utils.misc import MAX_SUPPORTED_DISTANCE
from torch.nn import functional as F

# Chains of more residues than this are split, unless the model has its own limit; at or below it esm's own code runs
# (P12 D4 (a)).
_MAX_UNSPLIT_RESIDUES = 2000
# Query rows x keys per block of a split chain.
_PAIR_BUDGET = 1 << 18
# BOS and EOS, which ESM3.encode adds to every protein: the trunk sees residues + 2 positions.
_TRUNK_SPECIAL_TOKENS = 2


def _split(n_residues, max_unsplit=None):
    """Whether a chain of ``n_residues`` residues is split (both hooks): over ``max_unsplit``, or
    ``_MAX_UNSPLIT_RESIDUES`` without it."""
    return n_residues > (_MAX_UNSPLIT_RESIDUES if max_unsplit is None else max_unsplit)


def _rows_per_block(n_keys):
    """Query rows per block for ``n_keys`` keys: at most ``_PAIR_BUDGET`` query rows x keys, at least one row."""
    return max(1, min(n_keys, _PAIR_BUDGET // max(n_keys, 1)))


def install_chunked_geometric_attention(model, max_unsplit=None):
    """Install the query-chunked geometric attention on ``model`` (an ESM3) itself: on each module of its trunk
    (``model.transformer``) whose forward is esm's ``GeometricReasoningOriginalImpl.forward``, set the instance
    attribute ``forward`` to :func:`_geom_attention_forward` bound to that module, which splits chains of more than
    ``max_unsplit`` residues (``None``: ``_MAX_UNSPLIT_RESIDUES``). Installing again replaces the limit.
    Anything that is not a ``torch.nn.Module`` (a test stand-in) is returned unchanged. Returns ``model``."""
    limit = {} if max_unsplit is None else {"max_unsplit": max_unsplit}
    if not isinstance(model, torch.nn.Module):
        return model
    for module in model.transformer.modules():
        if isinstance(module, GeometricReasoningOriginalImpl) and \
                type(module).forward is GeometricReasoningOriginalImpl.forward:
            # a partial rather than a bound method: a module pickled with it unpickles with it (a bound method
            # pickles as getattr(module, name), which the half-built module cannot answer)
            module.forward = functools.partial(_geom_attention_forward, module, **limit)
    return model


def install_chunked_knn(encoder, max_unsplit=None):
    """Install the chunked k-NN graph on ``encoder`` (a ``StructureTokenEncoder``) itself: its instance attribute
    ``find_knn_edges`` becomes :func:`_find_knn_edges`, which splits chains of more than ``max_unsplit`` residues
    (``None``: ``_MAX_UNSPLIT_RESIDUES``). Installing again replaces the limit. Anything else is returned unchanged.
    Returns ``encoder``."""
    if isinstance(encoder, StructureTokenEncoder):
        encoder.find_knn_edges = _find_knn_edges if max_unsplit is None else \
            functools.partial(_find_knn_edges, max_unsplit=max_unsplit)
    return encoder


def _geom_attention_forward(self, s, affine, affine_mask, sequence_id, chain_id, *, max_unsplit=None):
    """The installed forward of a trunk ``GeometricReasoningOriginalImpl`` (``self``): esm's own forward for a chain
    of at most ``max_unsplit`` (:func:`_split`) residues (sequence positions minus BOS and EOS), else
    :func:`_geom_attention_chunked` with ``_PAIR_BUDGET`` pairs per block."""
    n_positions = s.shape[-2]
    if not _split(n_positions - _TRUNK_SPECIAL_TOKENS, max_unsplit):
        return GeometricReasoningOriginalImpl.forward(self, s, affine, affine_mask, sequence_id, chain_id)
    return _geom_attention_chunked(self, s, affine, affine_mask, sequence_id, chain_id,
                                   rows_per_block=_rows_per_block(n_positions))


def _geom_attention_chunked(self, s, affine, affine_mask, sequence_id, chain_id, *, rows_per_block):
    """esm 3.5.1's ``GeometricReasoningOriginalImpl.forward`` (esm/layers/geom_attention.py:52-149), operation for
    operation, with the attention bias (lines 55-63) and the attention (lines 103-130) computed for blocks of
    ``rows_per_block`` query rows against every key, the blocks' outputs concatenated along the query axis. Under an
    autocast the same operations meet the same input dtypes, so they run in the same dtypes. Bit-identical to esm's
    forward when one block holds every row; otherwise the two matmuls can round differently (module docstring)."""
    if sequence_id is None:
        sequence_id = torch.zeros_like(s[..., 0], dtype=torch.int64)

    ns = self.s_norm(s)
    vec_rot, vec_dist = self.proj(ns).split(
        [
            self.v_heads * 2 * 3 + self.v_heads * 3 * self.num_vector_messages,
            self.v_heads * 2 * 3,
        ],
        dim=-1,
    )
    query_rot, key_rot, value = (
        affine.rot[..., None]
        .apply(rearrange(vec_rot, "... (h c) -> ... h c", c=3))
        .split(
            [self.v_heads, self.v_heads, self.v_heads * self.num_vector_messages],
            dim=-2,
        )
    )
    query_dist, key_dist = (
        affine[..., None]
        .apply(rearrange(vec_dist, "... (h c) -> ... h c", c=3))
        .chunk(2, dim=-2)
    )
    query_dist = rearrange(query_dist, "b s h d -> b h s 1 d")
    key_dist = rearrange(key_dist, "b s h d -> b h 1 s d")
    query_rot = rearrange(query_rot, "b s h d -> b h s d")
    key_rot = rearrange(key_rot, "b s h d -> b h d s")
    value = rearrange(
        value, "b s (h m) d -> b h s (m d)", m=self.num_vector_messages
    )
    distance_term_weight = rearrange(
        F.softplus(self.distance_scale_per_head), "h -> h 1 1"
    )
    rotation_term_weight = rearrange(
        F.softplus(self.rotation_scale_per_head), "h -> h 1 1"
    )

    n = s.shape[-2]
    blocks = []
    for i0 in range(0, n, rows_per_block):
        i1 = min(n, i0 + rows_per_block)
        # the bias rows i0:i1 (lines 55-63; [i, j] as there: the same comparisons, operands in the same order)
        attn_bias = sequence_id[..., i0:i1].unsqueeze(-1) == sequence_id.unsqueeze(-2)
        attn_bias = attn_bias.unsqueeze(1).float()
        attn_bias = attn_bias.masked_fill(
            ~affine_mask[:, None, None, :], torch.finfo(attn_bias.dtype).min
        )
        chain_id_mask = chain_id.unsqueeze(1) != chain_id[..., i0:i1].unsqueeze(2)
        attn_bias = attn_bias.masked_fill(
            chain_id_mask.unsqueeze(1), torch.finfo(s.dtype).min
        )
        # the attention rows i0:i1 (lines 103-130)
        distance_term = (query_dist[:, :, i0:i1] - key_dist).norm(dim=-1) / sqrt(3)
        rotation_term = query_rot[:, :, i0:i1].matmul(key_rot) / sqrt(3)
        attn_weight = (
            rotation_term * rotation_term_weight - distance_term * distance_term_weight
        )
        s_q = attn_weight.size(2)
        s_k = attn_weight.size(3)
        _s_q = max(0, attn_bias.size(2) - s_q)
        _s_k = max(0, attn_bias.size(3) - s_k)
        attn_bias = attn_bias[:, :, _s_q:, _s_k:]
        attn_weight = attn_weight + attn_bias
        attn_weight = torch.softmax(attn_weight, dim=-1)
        blocks.append(attn_weight.matmul(value))
        del attn_bias, chain_id_mask, distance_term, rotation_term, attn_weight
    attn_out = torch.cat(blocks, dim=2)
    del blocks

    attn_out = (
        affine.rot[..., None]
        .invert()
        .apply(
            rearrange(
                attn_out, "b h s (m d) -> b s (h m) d", m=self.num_vector_messages
            )
        )
    )
    attn_out = rearrange(
        attn_out, "b s (h m) d -> b s (h m d)", m=self.num_vector_messages
    )
    if self.mask_and_zero_frameless:
        attn_out = attn_out.masked_fill(~affine_mask[..., None], 0.0)
    s = self.out_proj(attn_out)

    return s


def _find_knn_edges(coords, padding_mask, coord_mask, sequence_id=None, knn=None, *, max_unsplit=None):
    """The installed ``find_knn_edges`` of a ``StructureTokenEncoder`` (its arguments; ``coords`` (B, N, 3, 3), N
    residues): esm's own ``StructureTokenEncoder.find_knn_edges`` for at most ``max_unsplit`` residues
    (:func:`_split`), else its body (esm/models/vqvae.py:265-289) with :func:`_knn_graph_chunked` in place of
    ``knn_graph``."""
    if not _split(coords.shape[-3], max_unsplit):
        return StructureTokenEncoder.find_knn_edges(coords, padding_mask, coord_mask, sequence_id, knn)
    assert knn is not None, "Must specify a non-null knn to find_knn_edges"
    # Coords are N, CA, C
    coords = coords.clone()
    coords[~coord_mask] = 0

    if sequence_id is None:
        sequence_id = torch.zeros(
            (coords.shape[0], coords.shape[1]), device=coords.device
        ).long()

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        ca = coords[..., 1, :]
        edges, edge_mask = _knn_graph_chunked(
            ca, coord_mask, padding_mask, sequence_id, no_knn=knn, rows_per_block=_rows_per_block(ca.shape[-2])
        )

    return edges, edge_mask


def _knn_graph_chunked(coords, coord_mask, padding_mask, sequence_id, *, no_knn, rows_per_block):
    """esm 3.5.1's ``esm.utils.misc.knn_graph`` (esm/utils/misc.py:135-177), operation for operation, on blocks of
    ``rows_per_block`` rows against every column, the blocks' edges and masks concatenated along the row axis. Each
    row's distances, masks and sort are esm's, so the edges and the mask are esm's. Raises esm's ``ValueError``, with
    its message, when a pair of residues that both have coordinates is ``MAX_SUPPORTED_DISTANCE`` or more apart (or
    their distance is not a number): the same pairs are checked, block by block."""
    L = coords.shape[-2]
    num_by_dist = min(no_knn, L)
    device = coords.device

    coords = coords.nan_to_num()
    arange = torch.arange(L, device=device)
    max_dist = MAX_SUPPORTED_DISTANCE
    edges_out, mask_out = [], []
    for i0 in range(0, L, rows_per_block):
        i1 = min(L, i0 + rows_per_block)
        # rows i0:i1 of each L x L tensor ([i, j] as there: the same operations, operands in the same order)
        block_coord_mask = ~(coord_mask[..., None, :] & coord_mask[..., i0:i1, None])
        padding_pairwise_mask = padding_mask[..., None, :] | padding_mask[..., i0:i1, None]
        if sequence_id is not None:
            padding_pairwise_mask |= torch.unsqueeze(sequence_id, 1) != torch.unsqueeze(
                sequence_id[..., i0:i1], 2
            )
        dists = (coords[..., i0:i1, :].unsqueeze(-2) - coords.unsqueeze(-3)).norm(dim=-1)
        seq_dists = (arange[i0:i1].unsqueeze(-1) - arange.unsqueeze(-2)).abs()
        if not (dists[~block_coord_mask] < max_dist).all():
            raise ValueError(
                f"Coordinate pairwise distances exceed max supported distance ({max_dist}). "
            )
        struct_then_seq_dist = (
            seq_dists.to(dists.dtype)
            .mul(1e2)
            .add(max_dist)
            .where(block_coord_mask, dists)
            .masked_fill(padding_pairwise_mask, torch.inf)
        )
        dists, edges = struct_then_seq_dist.sort(dim=-1, descending=False)
        # a copy: a slice would keep the block's whole (B, rows, L) int64 sort index alive until the cat
        edges_out.append(edges[..., :num_by_dist].clone())
        mask_out.append(dists[..., :num_by_dist].isfinite())
        del block_coord_mask, padding_pairwise_mask, seq_dists, struct_then_seq_dist, dists, edges
    return torch.cat(edges_out, dim=-2), torch.cat(mask_out, dim=-2)
