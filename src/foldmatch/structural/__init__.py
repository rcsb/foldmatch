"""Structural Stage 2: structure-conditioned residue codes (``esm-codes-s8``) and TM-scores from CA coordinates.

FoldMatch's embedding search returns each structure query's top candidates; this package re-scores them by a
Smith-Waterman alignment of structure-conditioned ESM3 residue codes followed by a TM-score from CA coordinates
(chains), or by the multi-chain algorithm built on the same pieces (assemblies, research "algorithm C"), and re-sorts
them by that score.

This file imports nothing: import the module you need (``from foldmatch.structural import assembly``). Importing
any of them leaves the environment, the thread pools, ``sys.path`` and the signal handlers as they were; scoring
(:func:`~foldmatch.structural.chain.score_chains`, :func:`~foldmatch.structural.assembly.score_assemblies` and the
reranks) limits BLAS to one thread process-wide while it runs and restores the counts after it.

Modules and their public entry points:

* :mod:`.system`: the versioned code systems and their Hugging Face bundles (``get``, ``DEFAULT_STRUCTURE_CODES``,
  ``load_head``, ``download_bundles``).
* :mod:`.records`: per-chain structure records and their shard payloads (``ChainRecord``, ``ChainGeometry``,
  ``AssemblyChainInfo``, ``assembly_chains``, ``chain_geometry``, ``pack`` / ``unpack``, ``pack_assembly`` /
  ``unpack_assembly``, ``code_table`` / ``assembly_code_table``, ``StructureRecordError``).
* :mod:`.store`: the structure store next to a FAISS database, chain or assembly granularity (``StructureStore``,
  ``iter_structure_records``, ``StructureStoreError``, ``IncompatibleStructureStoreError``).
* :mod:`.failures`: what a failing (query, target) pair does, shared by both paths (``ON_ERROR`` = ``"raise"`` |
  ``"warn"``, ``check_on_error``, ``pair_failed``, ``chain_label``, ``pair_label``; the error raised is
  :class:`foldmatch.errors.PairScoringError`).
* :mod:`.chain`: the chain path (``ChainQuery``, ``ChainTarget``, ``ChainSide``, ``query_encodings``,
  ``score_chains`` -> ``ChainScores`` with per-target ``status`` ``"ok"`` | ``"skipped"`` | ``"error"``,
  ``align_chains`` -> ``ChainAlignment``, ``query_from_rows``, ``targets_from_store``).
* :mod:`.assembly`: the assembly path (``AssemblyChain``, ``AssemblyRecord`` (Stage A built by the constructor),
  ``score_assemblies`` and, for entries of a store, ``score_stored`` -> ``AssemblyPairScore`` per target with ``status``
  ``"ok"`` | ``"empty"`` | ``"timeout"`` | ``"error"``, ``align_assemblies`` -> ``AssemblyAlignment``, ``KAPPA``,
  ``StageCounts``, ``StageTimes``).
* :mod:`.search`: Stage 2 of a structure query (``rerank_chains`` -> ``StructureHit``, ``rerank_assemblies`` ->
  ``AssemblyStructureHit``, ``StructureQueryComputer`` with ``chain_queries`` and ``assembly_queries``).
* :mod:`.assembly_kernel`: an assembly pair in one call of the C library, which is how the assembly path scores
  (``AssemblyKernel``).
* Stages of the assembly path in Python, the reference of that call and what scores a pair it leaves (internal; their
  names are fixed so tests can patch them): :mod:`.outcome` (the per-pair time limit: ``pair_time_limit``, ``Deadline``,
  ``PairTimeout``, ``Where``), :mod:`.stepone` (step 1: ``step_one``, ``sw_many``, ``entity_tiers``,
  ``chain_pair_codes``), :mod:`.cells` (the correspondences: ``identity_map``, ``mapper_input``, ``correspondences``),
  :mod:`.mapper` (Stage A and the chain mapper: ``MapperSide.build``, ``map_chains``), :mod:`.polish` (K3 polish and the
  final score: ``chain_bounds``, ``refine_and_score``).
* :mod:`.tmscore`: the TM-score kernels' wrappers (``tm_score_bounded``, ``apply_min_pairs_rule``,
  ``bounded_search``, ``params_final``, ``params_search``, ``tmc_short``).
* :mod:`.native`: the structural kernel library ``_fmstruct`` (``load``, ``open_library``, ``Library``,
  ``FmstructError``).
"""
