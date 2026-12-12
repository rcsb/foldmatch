"""Fake ESM3 rows and a fake aggregator for the structural Stage 2 tests: builds and queries run without loading a model.

* :func:`fake_rows`: a sequence's ESM3 rows, ``L + 2`` (BOS, the ``L`` residues, EOS) float32 rows of
  :data:`ROW_DIM`, random but a function of the sequence alone (equal on the build and the query side);
  :func:`fake_residue_embedding` stands in for ``per_residue_embedding(model, protein)``.
* :class:`MaskedMeanAggregator`: the mean of an item's rows, BOS and EOS included, padding excluded. It takes the
  query side's unbatched call ``aggregator(rows)`` (``[n, D]`` -> ``[D]``) and the builds' batched call
  ``aggregator(x, x_mask)`` (``[B, n, D]``, mask ``True`` = padding, as ``collate_seq_embeddings`` makes it ->
  ``[B, D]``). Each item is reduced over its own rows alone, so an item's vector is bit-equal whatever the call
  shape, the batch it is in and its padding: a build vector equals the query vector of the same rows.
* The patch lists (``unittest.mock.patch`` objects, not started; each call makes fresh ones):
  :func:`chain_build_patches` (``fm-embedding from-structures chain``, the chain builds),
  :func:`assembly_build_patches` (``fm-embedding from-structures assembly``, the assembly builds),
  :func:`query_patches` (:class:`foldmatch.foldmatch.FoldMatch`, the queries) and :func:`fake_models` (all three).
"""
import hashlib
from unittest.mock import Mock, patch

import torch

#: Width of the fake ESM3 rows (ESM3's).
ROW_DIM = 1536


def fake_rows(sequence: str) -> torch.Tensor:
    """``[len(sequence) + 2, ROW_DIM]`` float32 rows seeded by the sequence."""
    seed = int.from_bytes(hashlib.sha256(sequence.encode()).digest()[:4], "little")
    return torch.randn(len(sequence) + 2, ROW_DIM, generator=torch.Generator().manual_seed(seed))


def fake_residue_embedding(_model, protein) -> torch.Tensor:
    """``per_residue_embedding``'s stand-in: :func:`fake_rows` of the protein's sequence."""
    return fake_rows(protein.sequence)


class MaskedMeanAggregator:
    """The aggregator's stand-in (module docstring); ``to``, ``eval`` and ``requires_grad_`` return it unchanged."""

    def to(self, device):
        return self

    def eval(self):
        return self

    def requires_grad_(self, requires_grad=True):
        return self

    def __call__(self, x: torch.Tensor, x_mask: torch.Tensor = None) -> torch.Tensor:
        if x.dim() == 2:
            if x_mask is not None:
                raise ValueError("an unbatched call takes no mask")
            return x.mean(0)
        if x_mask is None:
            return torch.stack([item.mean(0) for item in x])
        return torch.stack([item[~mask].mean(0) for item, mask in zip(x, x_mask)])


def _model_patches(inference: str, module: str):
    return [patch(f"{inference}.get_residue_model", Mock()),
            patch(f"{inference}.get_aggregator_model", Mock(return_value=MaskedMeanAggregator())),
            patch(f"{module}.per_residue_embedding", side_effect=fake_residue_embedding)]


def chain_build_patches():
    """The chain builds (``chain_complete_inference`` and ``ChainCompleteModule``) on fake rows and the fake
    aggregator."""
    return _model_patches("foldmatch.inference.chain_complete_inference", "foldmatch.modules.chain_complete_module")


def assembly_build_patches():
    """The assembly builds (``assembly_complete_inference`` and ``AssemblyCompleteModule``) on fake rows and the
    fake aggregator."""
    return _model_patches("foldmatch.inference.assembly_complete_inference",
                          "foldmatch.modules.assembly_complete_module")


def query_patches():
    """:class:`foldmatch.foldmatch.FoldMatch` (the structure queries) on fake rows and the fake aggregator."""
    return _model_patches("foldmatch.foldmatch", "foldmatch.foldmatch")


def fake_models():
    """Every build and query on fake rows and the fake aggregator (:func:`chain_build_patches`,
    :func:`assembly_build_patches`, :func:`query_patches`)."""
    return chain_build_patches() + assembly_build_patches() + query_patches()
