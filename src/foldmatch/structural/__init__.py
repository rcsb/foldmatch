"""Structural Stage 2: structure-conditioned residue codes (``esm-codes-s8``) and TM-scores from CA coordinates.

FoldMatch's embedding search returns each structure query's top candidates; this package re-scores them by a
Smith-Waterman alignment of structure-conditioned ESM3 residue codes followed by a TM-score from CA coordinates
(chains), or by the multi-chain algorithm built on the same pieces (assemblies), and re-sorts them by that score.

Modules: :mod:`.system` (the versioned code systems and their Hugging Face bundles).
"""
