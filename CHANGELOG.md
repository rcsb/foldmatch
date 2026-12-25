# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While the major version is `0`, breaking changes are released in a minor bump.

## [Unreleased]

## [0.24.0] - 2026-12-24

`--max-res-n`, which limits how much of a large assembly is embedded, now works
in `fm-search` and together with `--output-codes-folder`. Nothing needs to be
changed to upgrade from 0.23.0: without the option every result is the same,
databases, structure stores and embedding files stay valid, and a source
checkout keeps its native libraries.

### Added

- **`fm-search build structures`, `query structure` and `query structures` take
  `--max-res-n`** with `--granularity assembly`, the option of `fm-embedding
  from-structures assembly`: an assembly's chains stop being added once their
  number of residues is greater than the value. ESM3 runs on no chain after
  the one that passes it, and the embedding, the structure store and the
  structural Stage 2 leave those chains out. Use the same value, and the same
  `--min-res`, for a database and its queries: the structure store's manifest
  records them (`build.max_res_n`, `build.min_res_n`), and `--scoring
  structure` warns when a query's differ.
  Without the option nothing changes. It is refused with `--granularity chain`.
- `max_res_n` in `FoldMatch.residue_embedding_by_assembly` and
  `residue_embedding_by_assembly_with_geometry`, and in
  `StructureQueryComputer.assembly_queries`. `max_res` then counts the chains
  kept.

### Changed

- **`fm-embedding from-structures assembly` accepts `--max-res-n` with
  `--output-codes-folder`**, which it refused: an assembly's table holds the
  codes of its chains up to the last one of the assembly embedding, chains
  under `--min-res-n` that come before it included. The embeddings are those
  of the same run without codes, and the Parquet metadata names the limit.

## [0.23.0] - 2026-12-23

Embedding an assembly no longer builds it first, so large assemblies take far
less memory, and those over `max_res` are refused in seconds. Nothing needs to
be changed to upgrade from 0.22.0: every embedding, structure record and search
result is the same, bit for bit, databases, structure stores and embedding
files stay valid, and a source checkout keeps its native libraries. Two cases
that failed before end differently (see *Changed*).

### Changed

- **Assemblies are read one chain copy at a time** in `fm-search` (`query
  structure` with `--assembly-id`, and `build structures`, with `--granularity
  assembly`), in `fm-embedding from-structures assembly` and in `FoldMatch`'s
  methods with `assembly_id`. The chains and their sizes are listed from the
  file's own atoms, and the atoms of each copy are made when its turn comes.
  (`inference assembly-embedding` and `complete-embedding` have not built
  assemblies since 0.19.1.) On a Perlmutter node, beyond the memory of the
  loaded program:

  | Assembly 1 of | Chain copies | Work | 0.22.0 | Now |
  | --- | --- | --- | --- | --- |
  | 5J7V | 8,280 | refused by `max_res=2000` | 388 s, 15.7 GiB | 0.7 s, 0.14 GiB |
  | 6CGR | 3,060 | ESM3 inputs of all chains | 33 s, 5.5 GiB | 17 s, 0.9 GiB |
  | 6NCL | 6,900 | ESM3 inputs of all chains | 55 s, 7.7 GiB | 26 s, 1.1 GiB |

  The memory of ESM3 itself is the same. PDB-format files, and mmCIF files
  with irregular assembly records, are still built whole.
  - `fm-embedding from-structures assembly --max-res-n` makes no copy after
    the one that reaches the limit. A chain past that point whose atoms ESM3
    cannot take no longer stops the pass.
  - `residue_embedding_by_assembly_with_geometry` (structural assembly
    queries) tests `max_res` before it reads the chains' atoms: an assembly
    that is too long and also has a chain ESM3 cannot take is now refused for
    its length.
- **Files that list thousands of symmetry operations are read faster**, by
  `inference assembly-embedding` and `complete-embedding` too: listing an
  assembly's chains in a file of 2,000 operations takes 0.07 s instead of
  7.4 s on a Mac.

### Added

- `foldmatch.utils.structure_parser.get_protein_chains_from_src` returns the
  protein chains of a file or of one of its assemblies (`ProteinChains`): their
  names and sizes at once, and their atoms one copy at a time.

## [0.22.0] - 2026-12-23

Embedding structures of about 500 to 2,000 residues can take much less memory,
with a new option of `FoldMatch`. Nothing needs to be changed to upgrade from
0.21.0: without the option every result is the same, the commands are the same,
databases, structure stores and embedding files stay valid, and a source
checkout keeps its native libraries.

### Added

- **`FoldMatch(max_unsplit_res=...)` lowers the memory of structure inputs of
  2,000 residues or fewer.** ESM3's geometric attention and its structure
  encoder's k-NN graph run in blocks for chains over `max_unsplit_res`
  residues; the default (`None`) keeps 2,000, so results do not change unless
  it is set. With 500, on a 32-core Linux CPU, embedding a 1,948-residue chain
  (5DCA chain A) took 2.1 GiB beyond the loaded models instead of 18.1 GiB,
  and a 972-residue one (6VXX chain A) 1.3 instead of 4.5 GiB, in about the
  same time. The rows of both chains were the same, bit for bit, but on the
  CPU and Apple GPUs a split chain's rows can differ in their last float32
  bits. Values below 510 save no more: a chain of up to 510 residues fits in
  one block. On A100s, 43 chains of 503-1,964 residues had the same rows and
  structure vectors either way, in the same time to within 10%, and the
  longest took 2.4 GiB beyond the loaded models instead of 16.7 GiB.
  The limit is also an argument of `loaders.esm_open` and
  `get_residue_model` (`max_unsplit`). The command-line tools keep the
  default.

## [0.21.0] - 2026-12-22

The in-memory esm-codes alignment can use several threads. Nothing needs to be
changed to upgrade from 0.20.0: the default is still one thread, the commands
and every result are the same, databases, structure stores and embedding files
stay valid, and a source checkout keeps its native libraries.

### Added

- **The in-memory esm-codes alignment can use several threads**:
  `align_query_codes` and `panel_q90` take `num_workers` (default 1: the
  calling thread, as before; `None`: one thread per physical core). The panel
  pass, the targets and the tracebacks all run on them, so a query against few
  targets gets faster too: its time is mostly the panel pass. Hits, paths, Q90
  and their order are the same, bit for bit, for every number. A 300-residue
  query takes 44 ms instead of 245 ms against 40 targets and 0.43 s instead of
  2.4 s against 4,096, with 8 threads on an Apple M3 Pro and every target
  traced.
  - More threads are not always faster: on a node with 64 cores, queries of up
    to 300 residues were fastest with 16 to 32, and longer queries or more
    targets gained from more. Each thread needs about 5 bytes per residue pair
    of the longest pair it aligns, up to 1.3 GiB (2^28 residue pairs).
  - Calls from several threads of a process still run one after the other.
  - With more than one thread the CPU affinity mask is widened first, as for
    `fm-search`.

## [0.20.0] - 2026-12-21

Searches use the CPU's cores better: the alignments of sequence searches run
on threads instead of worker processes, structure searches score a query's
candidates on several threads, and assembly pairs are scored in C. Hits,
values and their order are the same. Databases, structure stores and embedding
files of 0.19.1 stay valid: nothing needs to be built again. The commands need
no change, but `--scoring structure` now uses up to 8 cores for chains and 16
for assemblies; `--align-workers 1` keeps it on one, as in 0.19.1. Some Python
names changed (*Changed*, marked breaking). A source checkout must rebuild the
native libraries: `python -m foldmatch._native.build`.

### Added

- **Structure searches score a query's candidates on several threads**, chains
  and assemblies (`query structure` and `query structures` with
  `--scoring structure`). Their new option `--align-workers` sets how many
  (default: one per physical core, at most 8 for chains and 16 for assemblies,
  widening any scheduler `--cpu-bind` pinning; 0 or 1: one thread, with the
  pinning kept). From Python, `num_workers` does in `rerank_chains`,
  `score_chains`, `rerank_assemblies` and `score_assemblies` (default 1).
  Hits, values and their order are the same. Reading and scoring a query's
  500 assembly candidates takes 0.18 s at the median and 0.46 s at the 99th
  percentile on 16 threads and 0.25 s and 0.8 s on 8, against 1.3 s and 5.2 s
  on one (64 PDB queries, AMD EPYC 7763 cores). A query's 500 chain candidates
  take 43 ms at the median with the default threads, against 159 ms in 0.19.1
  (100 queries).
  - **Upgrading:** 0.19.1 scored these queries on one thread and kept the
    pinning. Where several searches share a node, give each its number of
    `--align-workers`. Each thread needs about 5 bytes per residue pair of the
    chain pair it aligns: 20 MB for two chains of 2,000 residues, and up to
    1.3 GiB for the longest pairs aligned (2^28 residue pairs).
  - Assembly targets start largest first, so that one large pair does not
    finish alone at the end. A pair's time limit is wall-clock time: with more
    threads than cores it comes sooner.
  - Ctrl-C ends every running assembly pair at its next kernel call and
    drops the others. A thread that scores after the main thread has ended
    scores alone (Python's thread pools take no new work then).
- `foldmatch.structural.assembly.score_stored` scores entries of an assembly
  structure store without building an `AssemblyRecord` of each. It takes the
  same options as `score_assemblies`, `num_workers` among them.

### Changed

- **Stage 2 aligns on threads instead of worker processes** (BLOSUM62 and
  esm-codes; `align_candidates`, `align_candidates_esm_codes`, and so
  `fm-search query`). The native kernels run without Python's global lock, so
  the threads align in parallel. Hits, values and their order are the same.
  Small searches no longer wait for processes to start, and a script that
  aligns no longer needs an `if __name__ == "__main__":` guard.
  `--align-workers` and `num_workers` are now numbers of threads. With 8 of
  them (AMD EPYC 7763), one query against 1,000 targets takes 0.10 s instead of
  0.78 s under esm-codes, and against 10,000 targets 0.06 s instead of 0.14 s
  under BLOSUM62.
  - **Breaking (API):** `CodeAlignmentPool` takes only `num_workers`.
    `start_method`, `min_worker_cells` (and the constant `MIN_WORKER_CELLS`),
    `requested_workers()`, `plan_workers()`, `run()`, `session()`,
    `processes`, `starts` and the `terminate` argument of `close()` are gone.
    Its `workers` is now a method (`workers()`, the number of threads a call
    uses). `WorkerPoolError` is gone too, and importing it fails: there is no
    worker process to lose.
  - If the process runs out of memory, the system now ends the whole process
    instead of one worker.
  - Under esm-codes the default is up to one thread per physical core whatever
    the size of the search; 0.19.1 started at most one worker per 2^23
    similarity cells. `stats["workers"]` is the most threads the call could use
    (0: the calling thread aligned), not the number of processes started.
  - The BLOSUM62 Stage 2 applies the identity, coverage and E-value limits
    before it builds the hits, so a search in which most candidates fail them
    does less work. A search that keeps every hit of very many short pairs can
    take longer than in 0.19.1.
  - The esm-codes kernel aligns all pairs of a task in one call.
  - After an error or Ctrl-C the alignments that are running finish first
    (normally well under a second); the others are dropped.
  - `stats["profile"]` (`FOLDMATCH_STAGE2_PROFILE=1`) has `schedule` in place
    of `ipc` and `pool`, and no sizes of pickled tasks and results. Its
    `memory` has one `rss_max_bytes`, that of the process; a task has `worker`
    (a thread id) instead of `pid`, and a round `threads` instead of
    `processes`.
- **Assembly pairs are scored in C** (`fm-search query structure` and
  `structures` with assemblies; `rerank_assemblies`, `score_assemblies`,
  `align_assemblies`). One call of the structural kernel library does the
  whole pair, where Python called a kernel for each step of it. Reading and
  scoring a query's 500 candidates on one core takes 1.3 s at the median and
  5.2 s at the 99th percentile, instead of 3.0 s and 9.8 s (0.19.1 timed again
  on the same node). Scores, alignments, statuses, counters and their order are
  the same, bit for bit; only a pair that reaches its time limit differs
  (below).
  - The Python stages are still there: the tests compare the kernel with them,
    and they score a pair that fails, so error messages name the same stage
    and chains as before.
  - A pair that reaches its time limit while chains are aligned names the one
    chain pair it was on, not all those of the batch, and its counters are
    those reached by then. The limit is checked before every alignment.
  - `StageTimes.cpu_total` is now the CPU time of the thread that scored the
    pair, not that of the whole process.
- **The native libraries must be rebuilt in a source checkout**: `python -m
  foldmatch._native.build`. Both `_fmsw` (every Stage 2) and `_fmstruct`
  (structural scoring) go from ABI 2 to 3, and a library built from older
  source is refused, with that command. The platform wheels include both, and
  an install from the sdist builds them.
- The residue keys of a target chain (`ChainSide.keys` of
  `ChainSide.from_records`) are made when they are first read: the scores do
  not need them. **Breaking (API):** `ChainSide` is no longer a dataclass, so
  `dataclasses.replace`, `fields` and `asdict` refuse it. Its constructor takes
  the same arguments.

### Fixed

- **Stage 2 no longer waits for ever for a killed worker.** When a worker
  process was killed, for lack of memory for example, the BLOSUM62 Stage 2
  never returned, and the esm-codes Stage 2 did not if the worker was sending
  its answer. The workers of a killed process could also stay behind. There
  are no worker processes any more.
- **Several threads can align at once, each with its own options and
  database** (`align_candidates`, `align_candidates_esm_codes`). What a call
  needs was kept in module globals, so a call in another thread could replace
  it in the middle: wrong scores without an error, or a `TypeError`,
  `ValueError` or `InternalError`. Calls from one thread were not affected.
  `align_query_codes` was not affected. One exception remains:
  `significance_mode="sampled"` of `align_candidates` draws from numpy's global
  random generator, so a call that overlaps another one, or other use of
  `numpy.random`, can get other E-values and bit scores. The default mode and
  esm-codes do not use it.
- **A process forked while another thread aligns can align too**
  (`align_candidates`, `align_query_codes`, `panel_q90` and the in-process
  esm-codes Stage 2 of `foldmatch.search.code_alignment`, and the structural
  scoring). It inherited the locks that the other thread held, or the one held
  while a kernel library is loaded, and waited for them for ever.
- **An empty `.pt` embedding file, or one that is not a `torch.save` file, is
  refused with the right cause on every torch version** (`fm-search build
  embeddings` and `query embedding`). torch 2.16 refuses any such file with
  an error that the refusal read as a file of pickled objects other than
  tensors; torch 2.15 gave `EOFError` or `KeyError: 101`. The refusal now says
  that the file is empty, or that it is not in the zip format that
  `torch.save` writes. A file in `torch.save`'s legacy format
  (`_use_new_zipfile_serialization=False`) still loads with torch 2.15; torch
  2.16 refuses it with that cause.

## [0.19.1] - 2026-12-16

An entry with many chains is kept in memory by far fewer DataLoader workers,
the assembly stage no longer builds large assemblies, and lists of structures
are split evenly among GPUs and workers. Nothing needs to be changed to
upgrade from 0.19.0. Embeddings are the same, but for the last digits of some
vectors at batch sizes over 1, and the order of the rows can change (*Fixed*).
Existing databases stay valid; one built from a structure folder by ranks that
listed it in different orders can lack structures, and needs to be built again.

### Changed

- **The assembly stage no longer builds assemblies to list their chains**
  (`fm-embedding inference assembly-embedding` and `complete-embedding`, mmCIF
  and BinaryCIF). It reads the file's own atoms and repeats the chain IDs as
  the assembly's records say, instead of building every symmetry copy. The
  chains and their order are the same, so embeddings do not change: checked on
  7,667 assemblies of 6,759 PDB entries, all those with several generator rows
  or product operators in a set of 37,737 entries among them. Large assemblies
  gain most, on an M1 Max with `.cif.gz` files: 6NCL (60 operators, 6,900 chain
  copies) takes 2.8 s and 0.6 GiB instead of 25 s and 8.5 GiB, and 60
  assemblies of 10 or more operators 14 s instead of 104 s. Most assemblies
  of one operator take as long as before. For PDB files the assembly is still
  built.

### Fixed

- **An entry with many chains no longer fills the host memory of the passes on
  a chain list**: `inference residue-embedding`, and so `inference
  complete-embedding`, and `inference structure-embedding`. The DataLoader
  dealt the batches of the list, sorted by entry, to its workers in turn, so
  every worker of every GPU read and kept its own copy of such an entry: with
  4 GPUs and 16 workers each, 36ZA (2,888 chains, 11.2 million atoms) was read
  by 64 workers, and the run was killed for lack of memory. Each worker now
  gets one contiguous block of its rank's batches: on the same list of 49,082
  chains, 8 workers read 36ZA (2 of each GPU's 16), and no entry is read by
  more than 8.
  - The chains, batches and embeddings are the same, and so is the split of
    the list among the GPUs. With 2 or more workers, the order changes in
    which a rank embeds its batches: that of the rows in its Parquet or JSON
    file, and of the predictions that `esm_inference.predict` and
    `structure_inference.predict` return.
  - The chain and assembly stages of `inference complete-embedding` deal their
    lists to the workers as before.
- **Structure lists are split evenly among GPUs and workers**
  (`fm-embedding from-structures residue`, `chain` and `assembly`, `fm-search
  build structures`). Each rank, and each DataLoader worker of a
  rank, got the rounded-down share and the last one also the whole remainder:
  255 structures on 4 GPUs with 16 workers each gave the last worker of three
  of the GPUs 18 structures and the others 3. The shares now differ by one
  structure at most. At `--batch-size 1`, the default, embeddings are the same.
  A larger batch can group other chains together, which can change the last
  digits of their vectors. With 0 or 1 worker per rank (0 is the default) the
  ranks' rows, one rank after the other, are in the order of the list, as
  before; with more workers the order can change.
- **Multi-rank runs with workers that are not forked** (macOS; Linux from
  Python 3.14) embedded the whole list on every rank, so each chain or
  assembly was written once per rank. Each structure is now read by one rank.
- **`fm-search build structures` reads the structure folder in file name
  order.** Each rank listed the folder itself, in the file system's order, and
  took its share by position, so ranks that saw different orders (copies of the
  folder on several nodes, for example) skipped some structures and embedded
  others twice, without an error. Rows of a new database therefore follow the
  file names, not the order of an older build. All ranks must still see the same
  files.

## [0.19.0] - 2026-12-14

ESM3 moves to esm 3.5.1. Structure queries and the `FoldMatch` class run it in
less GPU memory, queries take less time, it loads faster on the CPU, and
structure inputs over 2,000 residues need far less memory; GPU database builds
are not faster. On one torch build, every chain that both 0.18.0 and 0.19.0
embed gets bit-identical rows (ESM3's per-residue embeddings), residue codes,
structure codes and vectors, except on the CPU and Apple GPUs for chains over
2,000 residues, whose rows can differ in their last bits (*Fixed*), and on
Apple GPUs for `FoldMatch.aggregator_embedding`; so existing databases stay
valid (*Databases and results*, below). The torch that an upgrade installs can
change esm-codes and structural-search scores in their last printed digits
(*Across torch builds*).

This release's changes were made on 0.17.0 and measured against it, before
0.18.0 was released: the comparisons below are with 0.17.0. 0.18.0 changed
only Stage 2, the alignment and scoring of candidates (*[0.18.0]*); its ESM3
code, model loading, structure parsing, database builds and pinned packages
are 0.17.0's, so the comparisons hold against 0.18.0 too, except for query
outputs and times that include a Stage 2 aligning codes (`--scoring structure`
and `--scoring esm-codes`). There 0.19.0 gives 0.18.0's results (*Databases
and results*), and the query times below were measured with 0.17.0's slower
Stage 2.

### Changed

- **esm 3.5.1** (breaking for installs). The pins move to `esm==3.5.1` and
  `huggingface-hub==1.8.0`, with two new ones: `transformers==5.17.0` and
  `requests==2.32.5` (FoldMatch imports `requests` itself, and biotite is now
  the only other package that installs it). esm 3.5.1 needs torch 2.11 or
  later, which FoldMatch does not pin; `uv.lock` moves from torch 2.10.0 to
  2.15.0, the version of the A100 checks below (the Mac checks used torch
  2.11.0).
  - On Linux, x86_64 and aarch64, torch 2.15.0 from PyPI comes with CUDA 13
    libraries (the 0.17.0 and 0.18.0 locks: CUDA 12.8 on x86_64 and a CPU-only
    torch on aarch64). A GPU host needs an NVIDIA driver for CUDA 13, release
    580 or later (NERSC Perlmutter's 580.196.11 runs it). With an older driver
    torch finds no GPU and only warns: `--accelerator auto` (the default) and
    `FoldMatch.load_models()` then run ESM3 on the CPU, and `--accelerator
    gpu` fails. Check `torch.cuda.is_available()` after upgrading.
  - On macOS, Apple silicon with macOS 14 or later, as for 0.17.0 and 0.18.0:
    its `faiss-cpu` 1.15.1 has no wheel for earlier macOS, and neither has
    torch 2.15.0.
  - torchvision and torchtext are no longer installed; accelerate, psutil,
    rdkit (never imported by FoldMatch) and, on Linux, cuda-toolkit are. esm
    3.2.3 required torchtext, and torchtext 0.18.0, the version FoldMatch's
    0.17.0 and 0.18.0 locks pinned, has no sdist and wheels for Python 3.12
    only, not for Linux aarch64, so those locks installed neither on Linux
    aarch64 nor on Python 3.13 or later. 0.19.0's lock has wheels for both
    (not tested: the checks ran Python 3.12 on Linux x86_64 and on Apple
    silicon).
  - huggingface-hub 1.x raises httpx's errors, which are not `OSError`s, when
    a request fails past its retries (a download that drops, a timeout, a
    proxy that refuses it): the commands report them in one line naming the
    error and its request (`Error: ConnectError: ... (GET https://...)`). When
    the Hub cannot be reached, hub 1.8.0 ends in a `RuntimeError` (a retry on
    the client it has just closed): FoldMatch turns it into the one-line
    refusal `... is not in the Hugging Face cache and could not be downloaded
    (...)`, which loading ESM3 or the aggregator now also gives for a file
    that is neither cached nor downloadable (0.17.0 and 0.18.0 gave the Hub's
    own message there). Multi-line hub messages are put on one line; the hub
    still logs its own retry warnings above it. Breaking (API): that refusal
    is a plain `FileNotFoundError` (still an `OSError`), raised by
    `FoldMatch.load_models()` and the `FoldMatch` methods that load the models
    on first use, by `get_aggregator_model` and by `esm_open`; 0.17.0 and
    0.18.0 let the Hub's `LocalEntryNotFoundError` through, which with hub
    0.36 was also a `ValueError`, so `except LocalEntryNotFoundError` and
    `except ValueError` no longer catch it.
- **Databases and results** are unchanged for every chain both versions embed
  on one torch build (on the CPU and Apple GPUs, chains over 2,000 residues
  aside: *Fixed*). On an A100 (bfloat16; both versions on torch 2.15.0 with
  CUDA 13.2), this release's changes, made on 0.17.0 (with its Stage 2),
  matched it bit for bit on 300 sequences, 100 single chains, 45 assemblies
  with copies off the 0.001 Å grid (121 copies), the 18 copies of 3HQV's
  assembly 1 that both versions embed, 376 CA-only chains and 14 chains of
  2,004-3,303 residues: rows (930 of 930), structure tokens and k-NN graphs
  (630), esm-codes-v1 target and query codes (930), esm-codes-s8 target and
  query codes (630), chain vectors (930) and assembly vectors (45). Databases
  built by both versions from the same inputs (sequences with
  `--residue-codes`; chains and assemblies with `--structure-store`) are
  byte-identical except for the versions they record (`foldmatch_version`,
  `build.esm`) and the build's time and run id. 39 query outputs were
  byte-identical, 19 of them queries of 0.17.0 databases (`query structure(s)`
  of chains and assemblies with either scoring, `query sequences` with
  BLOSUM62 and with esm-codes). On a Mac's CPU (torch 2.11.0), the rows and
  vectors of 30 sequences and 20 chains and two structure queries were
  identical too. These checks did not compare databases built on the CPU or an
  Apple GPU, or IVF and IVF-PQ indexes (they built flat ones). Merged with
  0.18.0, 0.19.0's `--scoring structure` and esm-codes outputs are 0.18.0's,
  which can differ from 0.17.0's (Smith-Waterman scores at rounding level,
  alignments at near-ties: *[0.18.0]*). On a Mac's CPU (torch 2.11.0; 0.18.0
  with its esm 3.2.3), 0.19.0 and 0.18.0 built byte-identical databases from 4
  entries (chains and assemblies with `--structure-store`, 7 sequences with
  `--residue-codes`), apart from the recorded versions, time and run id, and
  gave byte-identical outputs on 0.18.0's databases for a chain and an
  assembly query with `--scoring structure` and 3 sequences queried with
  esm-codes and with BLOSUM62 (flat indexes).
- **Across torch builds.** The checks above compare the two versions on one
  torch build. On 164 chains (structures of up to 980 residues, sequences of
  up to 1,203), torch 2.11.0 (CUDA 13.0) and 2.15.0 (CUDA 13.2) gave the same
  rows, structure tokens, target codes and chain vectors. The float16 query
  encodings differ in their last bits (esm-codes-v1: 615 of 2,793,728 values;
  esm-codes-s8: 261 of 870,016; at most 12 units in the last place, from the
  exact-GELU kernel), so esm-codes and structural-search scores can change in
  their last printed digits. Query outputs across torch builds were not
  compared, and the torch 2.10.0 (CUDA 12.8) that 0.17.0 and 0.18.0 lock was
  not tested.
- **FoldMatch parses protein chains for ESM3 itself**
  (`foldmatch.utils.esm.chain_parser.parse_chain`, in every command and in the
  `FoldMatch` class). esm 3.2.3's `ProteinChain.from_atomarray` wrote a chain
  as PDB text and read it back; FoldMatch now builds esm's `ProteinChain` and
  `ESMProtein` from the chain's atoms, with coordinates rounded to 0.001 Å
  exactly as that round trip rounded them. Every chain 0.17.0 parsed gets the
  same ESM3 input, field for field (64 goldens frozen from esm 3.2.3, and the
  8,136 chains esm 3.2.3 parsed in a fixed set, 8,000 of them sampled at
  random from the PDB).
  - Faster: 40 → 1.6 ms for chain A of 1ACB and 32.2 → 0.045 s for a
    13,212-residue chain (Mac); 952 chain copies of 284 entries and
    assemblies, files read included, 128.1 → 22.2 s (NERSC login node).
  - Now embedded (0.17.0 and 0.18.0 refused them, and a refused chain stopped
    a build): coordinates within ±1e5 Å that do not fit the PDB columns (-1000
    Å or less, or 10000 Å or more, after rounding), such as assembly copies
    built far from the origin by their operators; atoms with a NaN coordinate,
    read as absent atoms (a residue whose atoms are all NaN is dropped, like
    an unmodelled one); residue numbers of -1000 or less. The 27 CA-only
    copies of 3HQV's assembly 1 (28,206 residues): 0.17.0 refused 9 copies,
    and so the assembly; 0.19.0 embeds them all, and the 18 copies both
    versions embed are bit-identical.
  - Residue numbers of 10,000 or more keep their value (the round trip wrapped
    them past 9,999): structure codes and stores, which key residues by
    number, take such chains, which 0.17.0 and 0.18.0 refused, and the round
    trip's warnings about them are gone.
  - Still refused, with `ChainParseError` (a `RefusalError`, so a
    `ValueError`, naming the chain and the reason): a coordinate at or beyond
    ±1e5 Å (±inf included), a chain with no finite atom, an atom name over 4
    characters, an insertion code over 1 character, and non-ASCII text or line
    breaks in atom names, residue names or insertion codes. Where residues are
    keyed by number, a chain whose numbers span more than 1,000,000 is refused
    too (`StructureRecordError`, a `ValueError`). `query structures` skips
    such a file with a warning, `query structure` refuses it in one line, and
    a build stops at it.
  - Breaking (API): for these chains the `FoldMatch` class raised biotite's
    `BadStructureError` or `InvalidFileError` in 0.17.0 and 0.18.0, which are
    not `ValueError`s. `foldmatch.structural.records.chain_geometry` takes
    `(protein_chain, name)` instead of `(atom_array, protein_chain, name)`:
    the residue keys come from `parse_chain`'s `ProteinChain`.
- **ESM3 loads in less GPU memory on CUDA and faster on the CPU** (`esm_open`:
  `query structure(s)`, the `FoldMatch` class, and the CPU load of every
  Lightning pass). ESM3 is built on PyTorch's meta device, without
  initialising its weights, and the bfloat16 tensors of the weights file
  become its parameters: on the CPU and Apple GPUs (MPS) the file is
  memory-mapped and cast once to float32; on CUDA it is read onto the GPU and
  stays bfloat16, so the GPU never holds a float32 copy. The model's state is
  identical (all 587 tensors on an A100; CPU and MPS on a Mac).
  - CUDA (`query structure(s)` and the `FoldMatch` class): while ESM3 loads,
    the peak of GPU memory allocated drops from 7.92 to 2.63 GiB (A100;
    reserved 8.14 → 2.82 GiB). The load time is unchanged (4.19 → 3.85 s, one
    process at a time).
  - CPU: the load takes 3.2 s instead of 11.6 s (medians) on a NERSC node (AMD
    EPYC 7763, 64 threads, weights on a network file system) and 0.47 s
    instead of 4.4 s on a Mac M1 Max. On the NERSC node, memory resident after
    the load is 7.31 → 5.78 GiB, with the same peak. The memory map reads the
    file through the node's page cache: on NERSC's CFS, which plain reads
    reach without that cache, a load on a node whose cache did not hold the
    file was slower than 0.17.0's in 2 of 4 cold build passes (24.1 and 30.7 s
    against 9.2 and 14.3 s).
  - Lightning passes (`fm-search build structures`, `build sequences` and
    `build sequences-embed`, `query sequences`, `fm-embedding` and
    `inference`): their ranks still build ESM3 on the CPU and cast it on their
    GPU, so a rank's GPU and host memory are unchanged (6.47 GiB and 8.6 GiB).
    On a warm node each rank loads ESM3 faster (12.8 → 5.8 s with the Hugging
    Face cache on a network file system, 6.2 → 1.4 s on Lustre), but a whole
    build pass is not faster.
  - ESM3 on the CPU and MPS is float32 whatever `torch.set_default_dtype` says
    (the earlier build followed the default dtype). Loading it no longer draws
    from torch's global random number generator (the structure encoder, built
    at the first structure input, still does).
  - A weights tensor left on the meta device after loading (with an esm other
    than the pinned one, say) is refused in one line naming the tensors.
    Errors for a missing, empty, damaged or truncated weights file, or a
    missing, unexpected or wrongly shaped key, are unchanged.
- **ESM3's forward pass stops at the rows and runs under
  `torch.inference_mode`** (`per_residue_embedding`: every command and the
  `FoldMatch` class): it ends after the last transformer block, with no final
  norm, output heads, hidden-state list or sampling. Rows are bit-identical.
  Through the `FoldMatch` class (`query structure(s)`), on an A100-40GB, a
  call's peak GPU memory drops for structure input from 3.82 to 3.05 GiB at
  240 residues, 5.01 to 3.87 GiB at 503 and 6.29 to 5.45 GiB at 786 (no change
  at 1,380-1,962 residues), and for sequence input from 4.41 to 3.09 GiB at
  10,000 residues and 9.81 to 4.44 GiB at 40,000; its GPU time is unchanged,
  except for sequences of 100-1,004 residues, 12-20% faster. Lightning passes
  already ran ESM3 under inference mode: on a GPU their memory and time are
  unchanged where measured. On the CPU (NERSC, AMD EPYC 7763, 64 threads),
  structure input takes 9.2 → 5.2 ms a residue at 240 residues and 4.9 → 3.8
  ms at 786 through the `FoldMatch` class, and 11.1 → 5.7 ms and 5.6 → 3.5 ms
  in Lightning passes; sequence input is unchanged.
  - Breaking (API): `per_residue_embedding` no longer calls
    `ESM3.forward_and_sample`, `ESM3.logits`, ESM3 itself (`ESM3.forward`) or
    its transformer stack: it runs the input encoder and the blocks directly.
    Code that patched those, or registered forward hooks on the ESM3 module,
    its stack, final norm or output heads, no longer reaches FoldMatch's
    forward. It still returns float32 rows with no autograd history, now a
    copy made on leaving inference mode (inside an enclosing inference mode,
    as in a Lightning pass, an inference tensor).
  - Breaking (API): ESM3's structure encoder, which esm builds at the first
    structure input, is built under inference mode. Once FoldMatch has
    embedded a structure, encoding coordinates with the same ESM3 instance
    while autograd records fails; under `torch.no_grad` or
    `torch.inference_mode` it works.
- **The aggregator runs without autograd** (breaking for code that trains it).
  The aggregator of `foldmatch.utils.model.get_aggregator_model` and of the
  `FoldMatch` class no longer requires grad: call `requires_grad_(True)` to
  train it. `FoldMatch.aggregator_embedding` and `FoldMatch.chain_vector` run
  it under inference mode and return a copy with no autograd history
  (`chain_vector` returned an inference tensor). Vectors are unchanged on the
  CPU and on CUDA (930 of 930 on an A100), with two exceptions, in the last
  bits: `aggregator_embedding` on Apple GPUs (MPS), about 1e-6 relative (MPS's
  attention kernel differs with and without autograd); and batched `[B, n, D]`
  calls of the aggregator module made outside inference mode, which now take
  PyTorch's TransformerEncoder fast path (on an A100, 15 of 116 such calls
  changed, by at most 1.68e-4 at values up to 540; `requires_grad_(True)`
  gives 0.17.0's and 0.18.0's values). FoldMatch's commands and builds are
  unchanged.
- **Commands that run no Lightning pass no longer import Lightning**, nor
  torchmetrics or scikit-learn: `stats`, `query embedding`, `query db`, `query
  structure(s)`, `cluster`, `similarity-graph`, `build embeddings`, `build
  residue-codes` and `build sequences-index`. On a NERSC GPU node, warm:
  `stats` 8.11 → 2.15 s (max RSS 762 → 470 MiB), `query embedding` 7.61 → 2.68
  s, `query db` 7.72 → 2.00 s; cold, `stats` 24.6 → 11.9 s. On a Mac they
  start 3.4-4.1 s sooner, in 221-282 MiB less memory. Commands that run a pass
  import Lightning just before it and log as before.
  - Those commands reach Lightning's `Trainer.predict` 2.1 s later (7.36 →
    9.49 s on a NERSC GPU node), from esm 3.5.1's dependencies (transformers
    5.17, imported through torchmetrics). With the faster ESM3 load above, a
    one-GPU build on a warm node still reached its first batch sooner (25.1 →
    20.2 s with the Hugging Face cache on a network file system, 17.1 → 14.8 s
    on Lustre); on cold nodes it came later on 3 of 4 (for example 37.0 → 54.8
    s).
  - Breaking (API): `foldmatch.cli.args_utils.set_log_level` has no
    `defer_lightning` parameter (every command now defers);
    `args_utils.import_lightning()` imports Lightning and sets its logging up,
    and `args_utils.set_hub_progress_bars(level)` sets the Hub's progress bars
    for a log level.
  - Logs: at `--log-level debug`, commands that import matplotlib print 4-6 of
    its DEBUG lines; `build sequences-index` lists 2 OpenMP thread pools
    instead of 3 (scikit-learn's libomp is no longer loaded).
- **Queries take less time and GPU memory**, from the changes above together.
  On an A100-80GB node, warm, a whole query process takes a median 0.60 of
  0.17.0's time for 12 chain queries and 0.67 for 7 assembly queries (a
  2,185-residue chain: 37.5 → 17.0 s; an assembly: 26.4 → 17.6 s), and
  0.61-0.93 for 3 sequence queries. A structure query's GPU peak drops from
  7.9 to 3.5-4.7 GiB for chains and assemblies of up to 1,000 residues;
  sequence queries, a Lightning pass, stay at 5.9 GiB. On a Mac's CPU, the
  lean ESM3 load alone takes a structure query from 10.4 to 6.5 s.
- **To move to 0.19.0**: upgrading needs torch 2.11 or later. `uv sync`
  installs the locked 2.15.0 (with CUDA 13 on Linux; see above); pip keeps an
  installed torch 2.11 or later and otherwise installs the newest. Databases,
  structure stores and embedding files of 0.17.0 and 0.18.0 need no rebuild
  (*Databases and results*; for other torch versions, *Across torch builds*).
  From 0.17.0, see also *[0.18.0]*: a source checkout must rebuild the native
  libraries (`python -m foldmatch._native.build`). Chains that 0.17.0 and
  0.18.0 refused (above) enter a database only when it is rebuilt: FoldMatch
  has no build that adds entries to an existing database, and, as before, a
  rebuild with other entries or ranks can move the other entries' vectors in
  their last bits.

### Removed

- Breaking (API): `foldmatch.utils.structure_parser.rename_atom_attr`
  (replaced by the parser above).
- The `__main__` block of `foldmatch/dataset/esm_prot_from_chain.py`: it
  loaded ESM3 with `ESM3.from_pretrained`, which under esm 3.5.1 downloads an
  unpinned repository.

### Fixed

- **Structure inputs over 2,000 residues no longer need memory that grows with
  the square of their length** in ESM3's geometric attention (its first
  transformer block) and in the k-NN graph of its structure encoder. Both run
  in blocks of query rows, 2^18 (262,144) query-key pairs a block, on CUDA,
  the CPU and Apple GPUs. Chains of 2,000 residues or fewer run esm's own
  code, whose memory still grows with the square of the length: on an
  A100-40GB, a call took 19.4 GiB (the model included) for a 1,962-residue
  chain, and 5.2 GiB for a 2,004-residue one, which took 20.1 GiB with 0.17.0.
  On an A100-80GB, a call's peak GPU memory beyond the model's own 2.6 GiB
  (real chains): 2,004 residues 17.36 → 2.45 GiB, 2,642 residues 30.13 →
  3.23-3.35 GiB, 3,303 residues 47.05 → 4.04-4.16 GiB (0.17.0 allocated 50.5
  GiB in all, more than an A100-40GB holds); the call time is unchanged. With
  chains made by repeating 3OG2 chain A, on an A100-80GB, 0.17.0 ran out of
  memory at 4,000 residues; 0.19.0's whole call (the model included) takes 7.7
  GiB and 0.97 s at 4,000, 12.6 GiB and 3.1 s at 8,000 and 17.5 GiB and 6.4 s
  at 12,000 residues, where the structure encoder sets the peak (the ESM3
  forward stays at 4.0-4.4 GiB). On a Mac's CPU, a 3,000-residue chain takes
  7.4 GiB a call.
  - On an A100 the blocks change nothing: 12 full-atom chains of 2,004-2,642
    residues and 2 CA-only chains of 3,303 gave the same rows, structure
    tokens, k-NN graphs, codes and vectors split and unsplit, and as with
    0.17.0, bit for bit. On the CPU and Apple GPUs a split chain's rows can
    differ in their last float32 bits (with a lowered threshold, on chains of
    295-1,598 residues: per-row relative difference at most 2.75e-6,
    chain-vector cosine at least 0.9999999994; structure tokens and k-NN
    graphs identical). A database built with 0.17.0 or 0.18.0 may hold such
    chains embedded unsplit, and 0.19.0 computes them split: where it was
    built on the CPU or an Apple GPU, 0.19.0's rows of them can differ in
    their last bits; on GPUs, split and unsplit were compared on the A100
    only.
  - The blocks are installed on the ESM3 instance that `esm_open` returns and
    on the structure encoder of `loaders.structure_encoder` (new module
    `foldmatch.utils.esm.chunked`). esm's classes and module globals are
    untouched, so an ESM3 built outside FoldMatch's loaders runs esm's code.
    An out-of-range k-NN distance raises esm's `ValueError`, and a CUDA
    process stays usable after it.
- **macOS: a program that imports FoldMatch, torch and FAISS no longer
  aborts** with OpenMP's "OMP Error #15" (torch's and FAISS's wheels each
  bring a `libomp.dylib`). `import foldmatch` now sets
  `KMP_DUPLICATE_LIB_OK=True` and `KMP_INIT_AT_FORK=FALSE` on macOS unless
  they are already set, next to its `OMP_NUM_THREADS=1` default. The
  command-line tools got both values from scikit-learn, imported through
  Lightning; the commands that no longer import Lightning (above) rely on this
  default.

## [0.18.0] - 2026-12-14

### Added

- **A query's similarity table, `foldmatch.search.swkern.query_table(qp)`**
  (a `QueryTable`): build it once per query and pass it as `table=` to
  `score_fwd_rev`, `align` and `similarity` (without it, each call builds
  one). The table keeps a read-only copy of `qp`, `table.qp`, and a call
  refuses a table built for another `qp` (`ValueError`). Pass `table.qp` as
  the calls' query: the check is then an identity test, while another array
  is compared with it bit for bit on every call, a cost that shows in many
  small calls. `similarity` also takes `kernel=`.

### Changed

- **Chain structural search is about 1.3x faster** from three changes that,
  alone, keep every result bit-identical to 0.17.0 (the similarity change
  below does not). On 7,897 chains searched all against all on one 64-core
  node, CPU time drops from 11.4 to 8.7 core-hours: 1.38x for chains of
  150-250 residues, 1.17x for chains over 1,000. With these three changes
  alone, every score and alignment of the 62.35 million pairs (7,897 x 7,896)
  is unchanged, bit for bit. The three changes:
  - On x86 (SSE2 and AVX2 builds), the Smith-Waterman kernel packs each
    step's traceback flags with vector instructions and writes them in one
    16-byte store (GCC had compiled the packing to scalar code); the flags
    themselves are unchanged.
  - Its AVX2 build computes the similarity normalisation and the strip layout
    8 columns per instruction, in the same order of operations as before.
  - After the alignment, the residue pairs, their CA coordinates and the
    bounded TM-score of every hit in a chunk come from one call into the
    `_fmstruct` library (`fmstruct_chain_pairs`) instead of a Python loop.
    Pairs it cannot score go through 0.17.0's code.

  esm-codes and assembly scoring use the same kernel and gain from the first
  two changes: esm-codes Stage 2 is 1.07x faster; assembly search, whose time
  is mostly outside the alignment, is 1.03x faster.
- **The Stage-2 similarity is a fixed-order table sum.** Every Stage 2 that
  aligns residue codes (chain structural search, assembly scoring and
  esm-codes) used one BLAS matrix product per pair for the code similarity.
  The kernel now builds a small table per query and sums 16 table entries per
  cell, in a fixed order. Each benchmark's versions measured on the same
  nodes:
  - Chain structural search (7,897 chains all against all, one 64-core
    node): 1.34x faster than with the changes above and 1.76x faster than
    0.17.0, from 11.4 to 6.5 core-hours (1.85x for chains of 150-250
    residues, 1.62x for chains over 1,000).
  - esm-codes Stage 2 (the 7,897 chains' sequences all against all, 64
    workers): 1.22x faster than with the changes above and 1.31x faster than
    0.17.0.
  - Assembly search (4,516 assemblies all against all, timed on one 64-core
    node from a weighted sample of 112 queries): 1.10x faster than with the
    changes above and 1.13x faster than 0.17.0, from 43.8 to 38.9
    core-hours. Code alignment is about 40% of its time in 0.17.0;
    superposition and refinement, most of the rest, are unchanged. Reading
    and scoring a query's 500 candidates (the default `--top-k`, one core,
    64 sampled queries) takes 3.2 s at the median instead of 3.5 s, and
    9.0 s at the 99th percentile instead of 10.9 s (0.17.0 timed again in
    the same runs; its README gave 3.4 s and 10.8 s, from an earlier run).

  Smith-Waterman scores change at rounding level (at most 2.6e-6 relative in
  the chain benchmark), and alignments can change at near-ties. In the chain
  benchmark, the TM-score of 174 of 62.35 million pairs moves by more than
  0.01 (5 by more than 0.1, at most 0.184). In the assembly benchmark, 21 of
  20.39 million hits move by more than 0.01 (4 by more than 0.1, at most
  0.181). In the esm-codes benchmark, scores move by at most one unit of
  their last printed digit, 174 of 62.36 million alignments change, and every
  query's top 10 keeps its order (further down, hits can swap places at
  near-ties: 15 queries' top 100 change order, none its set). AUC1 is
  unchanged in all three.
  The similarity, and so the Smith-Waterman scores and alignments, no longer
  depend on the BLAS library, the CPU or thread counts. Databases need no
  rebuild.
- **`foldmatch.search.swkern`'s similarity calls** (breaking for their
  callers): `similarity()` no longer takes `decoded=` (`TypeError`) and now
  computes the table sum, equal to `sim_ref()` bit for bit; `sim_ref()` (the
  test reference, `fmsw_sim_ref`) evaluates the same definition, so its bits
  differ from 0.17.0's; `Workspace.decoded()` is gone. The self-test
  (`python -m foldmatch.search.swkern`) now requires the production scores
  and paths to equal the reference's bit for bit, and reports
  `production_identical` (the number of golden pairs checked) instead of
  `s16_max_score_ratio`, `blas_path_differences` and `blas_path_near_ties`;
  its `dp_golden_sha256` is `9c05db2c...` (`6b7974aa...` in 0.17.0).
- **The native libraries must be rebuilt.** `_fmstruct`'s ABI goes from 1 to 2
  (new: `fmstruct_chain_pairs`), and `_fmsw`'s ABI goes from 1 to 2 (new: the
  similarity table and its fill, `fmsw_sim_table` and `fmsw_sim_fill`;
  `fmsw_sim_ref` now evaluates the table sum's definition). The platform
  wheels include both, and an install from the sdist builds them. In a source
  checkout, rebuild with `python -m foldmatch._native.build`. A library built
  from older source is refused, with that command.

### Fixed

- **An esm-codes hit's `metrics.evalue` is `math.exp(log_evalue)`**, the
  function behind the printed E-value (`inf` beyond the float range, as
  before), in `align_query_codes` and `align_candidates_esm_codes` hits. It
  was numpy's float64 `exp`, which on x86 CPUs with AVX-512 can differ from
  it in the last bit. Printed output is unchanged: it is rendered from ln E.

## [0.17.0] - 2026-12-11

### Added

- **Structural search: `fm-search query structure --scoring structure`.**
  The embedding search's top `--top-k` hits of each query (default 500 under
  this scoring) are re-scored by a structural alignment, read from the
  database's structure store (below), and sorted by its TM-score, `tm` =
  max(`qtm`, `ttm`) (normalised by the query's and by the target's CA
  residues), then by the embedding score, then by target id. `--scoring
  embedding` stays the default, with its 100 hits and `--threshold` 0.8.
  Chains (`--granularity chain`): the query chain's structure codes are
  aligned to each hit's stored codes by Smith-Waterman (offset 0.25, gap open
  5, gap extend 0.5), and the aligned residues with a CA atom on both sides
  are scored by their TM-score (US-align's convention, at most 20
  refinements from the Kabsch superposition; fewer than 3 pairs score 0).
  Assemblies (`--granularity assembly`): every protein chain takes part, on
  the query side those of the whole file or of the assembly given by
  `--assembly-id`, on the target side every protein chain the build stored
  for the entry, whatever `--min-res`. Per pair, chains of identical
  sequence are related directly; of the others, those whose chain vectors
  have a cosine of at least 0.25 are aligned by Smith-Waterman of their
  structure codes, and the TM-score of the aligned CA pairs decides. The
  related chains are then mapped onto each other, superposed together and
  refined, and the final residue pairs are scored by a bounded TM-score. On
  4,516 assemblies searched all against all, the assembly path's AUC1 at
  TM-score thresholds of 0.6 / 0.7 / 0.8 is 0.914 / 0.951 / 0.967 when
  every candidate is scored, and 0.900 / 0.942 / 0.958 with the default
  `--top-k 500`; on 7,897 chains the chain path's is 0.945 / 0.991 / 1.000
  with every candidate scored. The README's *Structural search (TM-score)*
  section has the details.
- **The output of a structural search** has the columns `query target
  embscore tm qtm ttm n_aligned status` for chains and `query target
  embscore tm qtm ttm n_aligned n_chain_pairs status` for assemblies, with
  TM-scores to 4 decimals. `n_aligned` is, for chains, the aligned residue
  pairs with a CA on both sides and, for assemblies, the residue pairs of
  the final superposition; `n_chain_pairs` is the chain pairs of the final
  chain mapping. `status` is `ok`, or for chains `skipped` (query length
  times target length over 2^28, too large for the alignment kernel) or
  `error`, and for assemblies `empty` (no chain pair to align), `timeout` or
  `error`. A row that is not `ok` scores 0 (`tm`, `qtm`, `ttm` `0.0000`,
  the counts 0), except a `skipped` chain pair, whose scores and `n_aligned`
  are empty and which is listed after the scored hits. Within an assembly
  pair, a chain pair too large for the alignment kernel is not aligned and
  is taken as unrelated. The log counts each kind in a summary.
- **New options of `query structure`** (and `query structures`, below):
  `--scoring embedding|structure`; `--min-tm` (0 to 1), which keeps the hits
  with `tm` at least its value (it drops the `skipped` rows and, above 0, the
  rows scored 0; the summaries still count them); and `--on-pair-error
  raise|warn`, what a failure while scoring one query-target pair does.
  `raise` (the default) stops the run with a `PairScoringError` naming the
  query, the target and, when known, the stage and the chains, with its
  traceback (exit status 1, no output file): it is a FoldMatch bug, please
  report it. `warn` scores the pair 0 with status `error`, logs a warning
  naming it, goes on, and ends with a warning counting the failed pairs.
  Refused before anything is read (exit status 2): under `--scoring
  structure`, `--threshold` (structurally similar entries often score far
  below it; filter with `--min-tm`), `--chain-id` with `--granularity
  assembly` and `--assembly-id` with `--granularity chain`; `--min-tm` and
  `--on-pair-error` without it; and `--min-tm` outside 0-1. Refused before
  ESM3 is loaded (exit status 1): a database without a structure store, with
  a store of the other granularity (the message names the `--granularity`
  to use), or with a store of another structure-code system or aggregator.
  A store built for another number of entries than the index is refused
  once the index is loaded ("rebuild the database"). A query that cannot be
  prepared is refused (exit status 1): query encodings that are not finite,
  a chain that cannot be read, and, for an assembly, no protein chain with a
  CA atom.
- **A time limit per assembly pair**: 600 s when both sides have at most 24
  chains with a CA atom, else 3,600 s. A pair past it gets status `timeout`
  and scores 0; a warning names each such pair and a summary counts them.
  It has no command-line option: from Python, `rerank_assemblies`,
  `score_assemblies` and `align_assemblies` take `time_limit` (seconds;
  `math.inf` for none).
- **The structural scoring runs BLAS at one thread, process-wide, while it
  runs** (threadpoolctl): the reranks, `score_chains`, `score_assemblies`,
  `align_chains`, `align_assemblies` and the construction of an
  `AssemblyRecord`. Other threads of the process (torch, FAISS) run BLAS at
  one thread meanwhile, and so does an OpenMP BLAS's runtime; the thread
  counts are restored afterwards. ESM3 and the aggregator run outside it.
  threadpoolctl cannot limit Apple Accelerate (numpy's BLAS on macOS).
- **`fm-search query structures`**: searches with every structure file of
  `--structure-folder` (`--file-extension`) in one run, under either
  scoring, with the models loaded once and one output file. Each protein
  chain of each file is a query named `<file stem>.<chain>`, as the build
  names it; with `--granularity assembly` each file's whole structure is
  one query, `<file stem>-0`. A file that is not a valid structure file,
  has no chain to embed, is longer than `--max-res`, or whose query cannot
  be prepared is skipped with a warning and counted in a summary. A folder
  with no file of that extension, and two files with one stem (they would
  give the same query ids), are refused (exit status 1). Its options are
  those of `query structure` without `--query-structure`, `--chain-id` and
  `--assembly-id`.
- **Structure stores: `fm-search build structures --structure-store`.** In
  the same ESM3 pass as the embeddings, the build writes a structure store
  next to the index (`<db>.structures.bin`, `.idx` and `.json`, the last one
  written last): each chain's structure codes, CA coordinates (float32, as
  parsed), residue numbers, insertion codes and sequence, about 30 B per
  residue. With `--granularity assembly` it keeps every protein chain of
  each entry, with its copy number, its entity and a chain vector for the
  cosine gate (4 B times the embedding dimension); `--min-res` still decides
  only which chains enter the assembly embedding. The store records its
  granularity, structure-code system and aggregator. `build structures` now
  refuses, before ESM3, `.structures.*` files already next to a new
  database, with or without the option.
- **Structure codes from `fm-embedding`.** `from-structures chain` and
  `from-structures assembly` take `--output-codes-folder`,
  `--output-codes-name` and `--include-ca`, and write, in the same ESM3
  pass, the structure codes a structure store holds: per residue its chain
  (`label_asym_id` for mmCIF, the chain id for PDB files), residue number
  (`label_seq_id` for mmCIF, the author number for PDB files), insertion
  code and 8 code bytes, and with `--include-ca` its CA coordinates (float32
  as parsed; missing for a residue without a CA atom), so that codes are
  matched to a structure by residue, never by position. `chain` writes one
  table per chain; `assembly` one per assembly (`<name>-<assembly ID>`, or
  `<name>-0` for a file that lists no assemblies), with a `copy` column
  after `chain` and the rows of every protein chain of the assembly in
  order, whatever `--min-res-n`. Files come in `--output-format`: csv with a
  header, pt as a dict, parquet or json (the README gives the layouts).
  Refused (exit status 2): `--include-ca` or `--output-codes-name` without
  `--output-codes-folder`, an `--output-codes-folder` that is
  `--output-folder`, and, for assemblies, `--max-res-n` with it. A chain
  whose codes cannot be computed gets an empty table (in `assembly`, its
  assembly's table is empty), and the run exits with status 1 once every
  file is written. As for the sequence codes, no `fm-embedding` run
  replaces these files with embeddings or the reverse. `from-structures
  residue` has no codes option.
- **The esm-codes-s8 structure-code system**: 8-byte residue codes computed
  from ESM3 run with the chain's coordinates, used by the structure stores,
  the structural search and the code files above (the sequence-only
  esm-codes-v1 codes are never computed from structures). Its bundle, about
  26 MB, is on Hugging Face (`rcsb/foldmatch-esm-codes`, folder
  `esm-codes-s8`, revision `9983625e`); it is downloaded once and its files'
  sha256 checked. On several nodes, or under srun or torchrun, run
  `download-models` first.
- **A second native library, `_fmstruct`**: the structural kernels (TM-score
  search, bounded TM-score and refinement, chain mapping), built at install
  with the Smith-Waterman kernel by the same C compiler and shipped in the
  wheels. In a source checkout, `python -m foldmatch._native.build` builds
  both (`--no-fmstruct` skips it). If either library fails to compile, the
  install falls back to the pure-Python package, as before, where no Stage 2
  runs; `FOLDMATCH_REQUIRE_NATIVE=1` makes that an error. A missing or stale
  library refuses `--scoring structure` before ESM3 is loaded (exit status 1),
  with the command that rebuilds or reinstalls it. Parts of the kernels are
  ports of US-align code: its notice, references and license ship with them
  (`LICENSE-USalign.txt`).
- **Library API of the structural search**, in `foldmatch.structural` (the
  package imports nothing; import the module you need): `chain`
  (`ChainQuery`, `ChainTarget`, `ChainSide`, `query_encodings`,
  `query_from_rows`, `targets_from_store`, `score_chains` -> `ChainScores`,
  `align_chains` -> `ChainAlignment`, with the aligned residue pairs, their
  residue keys and the superposition), `assembly` (`AssemblyChain`,
  `AssemblyRecord` with `from_records`, `score_assemblies` ->
  `AssemblyPairScore`, `align_assemblies` -> `AssemblyAlignment`, with the
  final chain mapping, the residue pairs of the final score, `within_d8`
  and the superposition; `StageCounts`, `StageTimes`, `KAPPA`), `search`
  (`rerank_chains` -> `StructureHit`, `rerank_assemblies` ->
  `AssemblyStructureHit`, `StructureQueryComputer` with `chain_queries` and
  `assembly_queries`), `store` (`StructureStore`, `iter_structure_records`),
  `records`, `failures` (`ON_ERROR`, `check_on_error`, `pair_failed`,
  `chain_label`, `pair_label`), `system` (`get`, `load_head`,
  `download_bundles`, `DEFAULT_STRUCTURE_CODES`) and `native`. The scorers
  and reranks take `on_error` (`"raise"` or `"warn"`), and their results
  carry a `status` and a `reason`. Elsewhere:
  `foldmatch.errors.PairScoringError` (an `InternalError` with `query`,
  `target`, `stage` and `chains`); `StructureScoring` and `OnPairError` in
  `foldmatch.types.api_types`; in `foldmatch.search.output`,
  `STRUCTURE_OUTPUT_FIELDS`, `ASSEMBLY_STRUCTURE_OUTPUT_FIELDS`,
  `write_structure_results` and `write_assembly_structure_results`;
  `FoldMatch.residue_embedding_by_chain_with_geometry`,
  `residue_embedding_by_assembly_with_geometry` and `chain_vector`;
  `foldmatch.utils.data.chain_vector`; the `predict` functions of
  `foldmatch.inference.chain_complete_inference` (`out_codes_ca`) and
  `assembly_complete_inference` (`residue_output`, `scoring_system`,
  `out_codes_folder`, `out_codes_name`, `out_codes_ca`); and in
  `structure_parser`, `assembly_ids` (`()` for a file that lists no
  assemblies), `EntityInfo`, `entity_seq_id`, `WHOLE_FILE_ASSEMBLY_ID`, and
  `entities=True` on `get_structure_from_src` and
  `StructureProvider.get_structure`, which return the structure and its
  entities from one read.

### Changed

- **Files that list no assemblies are one whole-file assembly entry,
  `<file stem>-0`**, in `fm-embedding from-structures assembly` and `fm-search
  build structures --granularity assembly` (and in the datasets
  `EsmAssemblyFromStructure` and `ResidueAssemblyDatasetFromStructure`): the
  whole structure, read without an assembly, under the id that `query
  structure --granularity assembly` without `--assembly-id` already gave a
  whole file. An mmCIF or BinaryCIF file without `pdbx_struct_assembly`, or
  a PDB file without REMARK 300, was refused by these builds before.
  `structure_parser.get_assemblies` still refuses such a file. An assembly
  list is read as before: a row with assembly `0` still means the assembly
  named `0`.
- **`query structure` refuses `--top-k` below 1** (exit status 2), under
  either scoring.
- **`download-models` also fetches the structure-code bundle**
  (`fm-embedding`, `fm-search` and `inference`): by default, the
  esm-codes-s8 bundle with the esm-codes-v1 one; `--system` takes either
  name, and an unknown name is refused as an unknown residue-code system.
- **`scipy` is a runtime dependency** (`scipy==1.18.1`, pinned exactly like
  the others): the assembly path's chain mapper uses it. `uv.lock` is
  refreshed: it had fallen behind `pyproject.toml` and now also records the
  `networkit` extra (networkit 11.3, tabulate 0.10.0); scipy moves from
  1.17.1 to 1.18.1, and no other locked package changes version.
- **ESM3 runs on CUDA as the training rows were made** (breaking for GPU
  databases: GPU-built chain and assembly embeddings and residue codes change
  slightly; rebuild them). Every command now puts ESM3 in the state of
  `esm`'s own `ESM3.from_pretrained` on the GPU, which made the rows the
  PO43 aggregator and the residue-code heads were trained on: the rotary
  frequencies (a buffer the weights file does not hold) are computed on the
  GPU, and the weights are cast to bfloat16. Before, the Lightning commands
  (`fm-embedding`, `fm-search build`) built ESM3 on the CPU and kept the
  CPU's rotary frequencies and float32 weights, and the `FoldMatch` class
  (`fm-search query structure`) built it on the GPU in float32, so the two
  differed from each other and from the training rows. Both now give the
  training rows bit for bit (checked on 100 CATH domains against the stored
  training embeddings). ESM3 also takes about half the GPU memory.
  `foldmatch.utils.esm.loaders.esm_to_device` does it; `esm_open` and the
  Lightning modules call it.
- **CPU and Apple-GPU (MPS) runs are unchanged** and stay float32: `esm`
  enables bfloat16 autocast only on CUDA, and on the CPU or MPS its forward
  pass does not run with bfloat16 weights. Their rows differ from the GPU's
  a little more than before (largest element difference about 75 for rows
  of norm about 9,000; row cosine above 0.9996). On MPS the rotary
  frequencies are now the CPU's in every command.

### Fixed

- **`fm-search build structures --structure-format binarycif` without
  `--file-extension` reads `.bcif` files.** It looked for `.pdb` files before,
  so a folder of BinaryCIF files was refused (or its `.pdb` files were read as
  BinaryCIF). `query structures` uses the same defaults: `.pdb`, `.cif` or
  `.bcif`.
- **Forked workers no longer crash in FoldMatch's one-thread BLAS limit**
  (Linux with libffi 3.5 or later, such as conda-forge's 3.5.2 and 3.7.0).
  FoldMatch limits BLAS to one thread through threadpoolctl around an
  in-process esm-codes code alignment (since 0.11.0), around every
  `align_query_codes` and `panel_q90` call (since 0.14.0) and now around
  the structural scoring. threadpoolctl lists the loaded libraries with a
  ctypes callback, and with such a libffi a forked child that creates one
  after its parent did crashes (SIGSEGV, SIGBUS or SIGABRT). A process that
  called these functions and then forked workers that call them again lost
  most of its workers (12 to 14 of 16 on NERSC with 0.15.0). These
  functions now list the libraries through one threadpoolctl controller per
  process (`foldmatch.utils.threadpools`): the process that listed them
  lists them again on every call, as before, and a forked child reuses its
  parent's last listing instead. numpy's BLAS is always in that listing; a
  library first loaded after it is not limited in the child. The
  command-line tools were not affected (their code-alignment pool starts
  its workers with spawn). A child whose parent listed the libraries
  through threadpoolctl directly, not through FoldMatch, can still crash:
  start such workers with spawn.

## [0.16.0] - 2026-12-04

### Changed

- **A new aggregator model, PO43** (breaking: every database must be
  rebuilt). FoldMatch now loads `rcsb-embedding-model-po43.pt` from
  `rcsb/rcsb-embedding-model` on Hugging Face (revision `d0a075aa`, sha256
  `213501d4...`) instead of `rcsb-embedding-model.pt`. PO43 has the same
  architecture, with new weights, and `ResidueEmbeddingAggregator` now ends in
  its linear layer: the output ReLU is removed (it has no weights, so the
  state-dict keys are unchanged; the earlier weights no longer load into the
  class as they were used). PO43 finds more structural relatives than the
  earlier model on CATH, SCOPe40 and large sequence-search benchmarks; with
  sequence input it is less accurate on very short chains (peptides under 30
  residues). Its scores are on another scale: chain and assembly embeddings,
  and the scores between them, change for every input.
- **Score thresholds and defaults are unchanged** (`--threshold` 0.8 for the
  queries, `cluster` and `similarity-graph`; `--greedy-threshold` 0.9 and
  `--resolution` 20 for `--method greedy-leiden`). They were measured with
  the earlier model.
- **Databases record their aggregator, and a database of another one is
  refused** (breaking). A database's `.metadata` holds the sha256 of the
  aggregator weights that computed its vectors (`aggregator_sha256`; a
  subset copies its parent's). `query`, `cluster` and `similarity-graph`
  refuse, before the index is read, a database that records another
  aggregator or none (every database built by FoldMatch 0.15.0 or earlier),
  with `Error: ... rebuild it with this FoldMatch` (exit status 1,
  `AggregatorMismatchError`, a `RefusalError`). `stats` still opens such a
  database and shows the aggregator it records.
  `FaissEmbeddingDatabase.load_database` and `EmbeddingDatabase.load` take
  `check_aggregator` (default True).
- **Parquet files of chain and assembly embeddings record their aggregator**
  (`foldmatch.aggregator_sha256` in the schema metadata): the output of
  `fm-embedding` and the shards of the split builds. Their columns and row
  groups are unchanged. The split builds (`build sequences-index`, `build
  residue-codes --from-shards`) refuse shards that do not record this
  FoldMatch's aggregator, so shards embedded by 0.15.0 must be embedded
  again.
- **Pre-computed embedding files** (`build embeddings`, `query embedding`):
  a Parquet file that records another aggregator is refused. `.pt` and
  `.csv` files, whose formats hold no metadata, and Parquet files of
  FoldMatch 0.15.0 or earlier record none: they are read as this FoldMatch's
  aggregator's, with one WARNING naming how many. Embeddings computed with
  0.15.0 must be computed again.
- **To move to 0.16.0**: rebuild every database, index and clustering work
  folder, and recompute stored chain and assembly embeddings. ESM3 residue
  embeddings and residue codes do not depend on the aggregator, so stored
  residue embedding files only need to be aggregated again (`inference
  chain-embedding` or `assembly-embedding`).
- The aggregator's sha256 moves to `foldmatch.utils.model_pins`
  (re-exported as `foldmatch.utils.model.AGGREGATOR_SHA256`), so the checks
  above do not import huggingface_hub.

## [0.15.0] - 2026-11-25

### Changed

- **`structure_parser.get_structure_from_src` and `get_assemblies` refuse a
  structure file that cannot be read, and only such a file** (breaking for
  callers that caught `RuntimeError`). A file that is not a valid structure
  file of its format (malformed, truncated, of another format, wrongly
  compressed or encoded, without the assembly asked for, or without
  assemblies to list) raises `RefusalError` (a `ValueError`) with
  biotite's error as its `__cause__`; the command-line tools print it after
  `Error: ` (exit status 1), on one line when structures are read in the
  main process (`--num-workers 0`, the default), followed by the worker's
  traceback otherwise. This includes a non-ASCII character across a fixed
  column of a PDB file, on which biotite's PDB reader panics (a
  `PanicException`, which no `except Exception` caught). Before, every
  exception was wrapped in a `RuntimeError`. The other errors are no longer
  wrapped, so they are not mistaken for the file's fault: an unknown
  `structure_format` is a `ValueError`; a stream of the wrong mode (text for
  BinaryCIF, binary for mmCIF and PDB), `bytes`, a `str` holding a file's
  content instead of a path, or an `assembly_id` that is not a `str` a
  `TypeError`; a path that cannot be opened its `OSError`
  (`FileNotFoundError`, `PermissionError`, ...); and a failure in
  FoldMatch's own processing (numbering the copies of a PDB assembly) an
  `InternalError`. `MemoryError` and unexpected error types propagate
  unchanged, with their tracebacks, also when biotite wraps them in a
  `DeserializationError` while parsing a category.
- The message keeps its `Error reading structure from ...` (or `Error
  reading assemblies from ...`) prefix but names the source by its path, or
  by a stream's file name, or as `a <type> stream`: no longer by the
  stream's repr (`<_io.StringIO object at 0x...>`), nor, for a `.gz` path,
  by the decompressing stream's.

### Fixed

- A path ending in `.GZ` (or any case of `.gz`) is decompressed, as one
  ending in `.gz` is; it was read as uncompressed text and failed.
- A path read by `get_structure_from_src` or `get_assemblies` is closed
  after the read: a `.gz` path's decompressing stream was left open.
- **A remote BinaryCIF file is read at any URL** (structure lists of the
  `fm-embedding`, `fm-search build` and inference commands with
  `--structure-format binarycif`). `data.stringio_from_url` chose the
  stream by the URL's ending: only a URL ending in `.bcif.gz` gave a
  binary stream, so every other BinaryCIF URL
  (`https://models.rcsb.org/1acb.bcif`, an upper-case suffix, a query
  string) became text and failed. It now takes the structure format
  (`stringio_from_url(url, structure_format=None)`; without it, a URL
  path ending in `.bcif` or `.bcif.gz`, in any case, is BinaryCIF), and
  recognises gzip by its content rather than by a `.gz` suffix, so a
  `.gz` URL whose body the server already decompressed is read too. Text
  is decoded as UTF-8, as a local file is (it was decoded by the
  server's declared or guessed charset), so a text file that is not
  UTF-8 is refused. A refused download is named by its URL, and a
  downloaded gzip file that cannot be decompressed is refused at once
  instead of being downloaded again five times over about 30 minutes.
- **A remote structure file is downloaded once per entry**, not once per
  chain or per assembly (`inference residue-embedding`,
  `structure-embedding`, `assembly-embedding` and `complete-embedding` on
  chain and assembly lists of URLs). The datasets passed the download to
  `StructureProvider.get_structure` as an argument, so it ran before the
  provider looked at the structure it held: `EsmProtFromChain` downloaded
  an entry once per chain (and parsed it once),
  `ResidueAssemblyEmbeddingFromTensorFile` and
  `ResidueAssemblyEmbeddingFromParquet` once per assembly, and
  `ResidueAssemblyDatasetFromStructure` once to list an entry's assemblies
  and again for each of them (it now downloads an entry at most twice: to
  list its assemblies, and to read them). `StructureProvider.get_structure`
  now also takes the source as a callable that returns the path or stream
  to read, called only when the provider does not hold the structure; it
  keeps the last stream so returned, for the other assemblies of the entry,
  and drops what it holds when pickled. Each DataLoader worker (and each
  DDP process) has its own provider: with `--num-workers` above 0, the
  batches are dealt to the workers in turn, so the rows of an entry may go
  to several workers, each of which downloads the entry once.

## [0.14.0] - 2026-11-23

### Added

- **`foldmatch.search.code_alignment.align_query_codes(query, targets, *,
  scoring_system, db_residues, emb_scores=None, q90=None,
  min_seq_identity=0.0, min_coverage=0.0, max_evalue=1e-3,
  output_needs=None)`** (provisional): the esm-codes Stage 2 of `fm-search
  query sequences --scoring esm-codes` on arrays in memory, one query
  against any number of targets, with no database, query-encoding file or
  residue-code store. `query` is a `CodeQuery(sequence, encoding)` (S5
  query encoding, `float16 [n, 64]`), each target a `CodeTarget(sequence,
  codes)` (residue codes, `uint8 [m, 8]`); both take an optional
  `seq_sha1` and `residue_keys`. `predict(..., residue_output=
  "query_encoding" or "residue_codes", out_folder=None)` makes both in
  memory, from FASTA input only (esm-codes-v1 is sequence-only). 0-based
  row `i` of an encoding or of the codes is character `i` of the
  normalised sequence (residue `i + 1`, counting from 1) and 0-based row
  `i + 1` of ESM3's `[L + 2, 1536]` table; ESM3's BOS and EOS rows are
  never rows, and an array of another length is refused. It returns a
  `QueryCodeAlignment`: the hits in fm-search's fields and order
  (`output.format_row` renders them), each hit's path as 0-based
  `(query row, target row)` pairs (-1 for a gap) with the residue keys of
  its rows, the query's Q90, the degenerate flag, the skipped targets and
  the provenance of the bits. `db_residues` (N, the E-value search space)
  has no default: the database's `total_residues` reproduces fm-search's
  E-values; None keeps Q90, the adjusted score and the bit score and
  leaves the E-values empty. `panel_q90(query, *, scoring_system)`
  computes a query's panel quantile once, for `q90=`;
  `load_code_targets(db_path, ids)` reads targets, N and the system from a
  database. With BLAS at one thread the hits are bit for bit those of
  fm-search's Stage 2 (on macOS set `VECLIB_MAXIMUM_THREADS=1` before
  Python starts). Refused before any alignment: wrong dtypes or shapes
  (`TypeError`); sequences that do not normalise or do not match the rows,
  empty or non-finite arrays, and a Q90 of another query or setup
  (`RefusalError`); bad parameters (`ValueError`).

### Changed

- `foldmatch.search.scoring_system.resolve` and `resolve_system`: the
  scoring-system argument of a residue pass, now also used by
  `align_query_codes`; `prepare_scoring_system` behaves as before.

## [0.13.0] - 2026-11-20

### Added

- **`--edge-rule [rescue|lower]`** on `fm-search cluster` (`--method leiden`;
  `greedy-leiden`, below, too) and `fm-search similarity-graph`: which k-NN
  hits become edges. `lower` is the graph of FoldMatch up to 0.12.0: an edge
  (i, j), i < j, is kept only from the search of the lower chain i.
  `rescue`, the new default, keeps the same edges and, for each chain that
  gets none of them (its own hits at or above `--threshold` are all lower
  chains, and no lower chain's search keeps it; such chains sit mostly at
  the end of the database), adds an edge to each of its own hits at or above
  `--threshold`, weighted by its own score.
  It is decided in the same pass over the database: a chain's edges are all
  known once its block is searched, so there is no second search. On
  Swiss-Prot (573,010 chains, `--threshold` 0.8) it removed 4,616 / 1,892 /
  551 / 207 singletons at `--max-neighbors` 30 / 50 / 100 / 300, for +1.59% /
  +0.62% / +0.14% / +0.012% edges: all but one of the singletons that adding
  every reverse edge removes, at +63% / +56% / +43% / +28%. `--edge-rule`
  with `--method greedy`, which builds no graph, is refused (exit status 2,
  before the database is loaded). The log of the graph build gives the
  rescued chains and edges. Library: `foldmatch.types.api_types.EdgeRule`,
  `edge_rule=` on `EmbeddingClusterer.build_similarity_graph` (default
  `rescue`), and **`EmbeddingClusterer.build_similarity_edges`**, which finds
  the edges with no igraph graph and returns a
  `foldmatch.search.clustering.SimilarityEdges` (`n`, the `pair_blocks` and
  `weight_blocks` of the search, `n_edges`, `min_weight`, `n_rescued_chains`,
  `n_rescued_edges`, and `chunks()`), kept as `clusterer.edges` (a graph
  built before is dropped); `cluster_leiden` builds the igraph graph from
  them when there is no graph.
- **`--nprobe`** on `fm-search cluster` (every method) and `fm-search
  similarity-graph`: the IVF cells probed per query of an `ivf_pq` database
  (default: the value stored at build, `--ivf-nprobe` or `--ivf-nlist` //
  64), as the query commands have it. Higher finds more neighbours and is
  slower; above the cell count FAISS probes every cell. Below 1 it is
  refused before the database is loaded, and on a `flat` or `hnsw` database
  after the load (both exit status 2; the query commands ignore it there).
  The log gives the cells probed per query on every `ivf_pq` run. Library:
  `EmbeddingClusterer(db_path=None, use_gpu=False, nprobe=None,
  database=None)`: `nprobe` is set on the CPU index before any move to the
  GPU (`ValueError` below 1, before the load, and for a database that is not
  `ivf_pq`), `clusterer.nprobe` is the value searched at (None on `flat` and
  `hnsw`), and `database` takes a `FaissEmbeddingDatabase` already loaded on
  the CPU instead of `db_path` (exactly one of the two).
- **`FaissEmbeddingDatabase.subset(rows, db_folder, index_name,
  parent_record=None, overwrite=False)`**: writes a database of some of a
  loaded database's chains (`rows`: row numbers, strictly ascending) from
  its stored data, with nothing trained or re-encoded, and returns it loaded
  on the CPU; row r of the parent becomes row `rank(r)` of the subset. On an
  `ivf_pq` database it copies each kept chain's PQ code, list by list, into
  new on-disk lists under the parent's trained OPQ, coarse quantizer and PQ
  (read from its `.index` file without the lists), so a search of the subset
  is the parent's search restricted to the subset's chains (the same codes
  and scores); the subset searches at the parent's current nprobe (as set by
  `set_nprobe`, else the stored one), and its metadata stores that value, so
  a load keeps it. On a `flat` database (or an `auto` one that is flat) it is
  an exact `IndexFlatIP` of the kept stored vectors, held in memory, so for
  small sets. The subset's metadata gains a `parent` block: the parent's
  path, index name, chain count, the sha256 of its `.index` and `.metadata`
  files, the size of its `.invlists` file, and the caller's `parent_record`
  as `settings`. Refused (`ValueError`): rows that are not integers,
  strictly ascending and in range, or no rows; an `hnsw` database (an
  `auto` one that is hnsw included); a database not loaded, or on the GPU
  without its CPU index (`move_to_gpu(clustering=True)`, below, keeps it);
  the parent's own files as the target. A database already at the target is
  refused (`FileExistsError`) unless `overwrite=True`.
- **`fm-search cluster --method greedy-leiden`**: greedy representatives at
  **`--greedy-threshold`** (default 0.9) with **`--greedy-max-neighbors`**
  (default 1000, also the greedy cluster-size cap), then Leiden on the
  representatives' similarity graph at `--threshold` (default 0.8),
  `--max-neighbors` (default **100** under this method), `--edge-rule`,
  `--resolution` (default **20** under this method, below),
  `--leiden-iterations` and `--seed`; every chain takes its
  representative's cluster. For collections whose direct graph does not fit
  in memory. The representatives' database is copied from the parent
  (`FaissEmbeddingDatabase.subset`, above: the parent's PQ codes, or its
  vectors on `flat`) and searched at the same nprobe (`--nprobe` applies to
  both searches); its graph's edges are written to the work folder and read
  back memory-mapped; both FAISS indexes are released before Leiden. The
  output has the four columns of `--method greedy`: `cluster_id` and
  `cluster_size` are the final cluster, `representative` the chain's greedy
  representative (its own id on a representative's row); clusters are
  numbered over the chains by decreasing size, ties by the smallest chain
  index. The statistics give the greedy step (representatives, chains
  searched, saturated representatives over the representatives, greedy
  clusters at the cap), the representatives' graph (nodes, edges, rescued
  chains and edges) and its modularity, "Modularity (representatives'
  graph)". With `--greedy-threshold` above every score every chain is its
  own representative and the file's first three columns are `--method
  leiden`'s at the same settings, byte for byte (checked on `flat` and
  `ivf_pq` databases). An `hnsw` database (an `auto` one that is hnsw
  included) is refused after the load (exit status 2). With
  `--use-gpu-index` (below) both searches run on the GPUs: the
  representatives' database is copied from the parent's CPU index, then
  moved. Library: `EmbeddingClusterer.cluster_greedy_leiden(
  work_folder, greedy_threshold=0.9, greedy_max_neighbors=1000,
  threshold=0.8, max_neighbors=100, edge_rule=rescue, resolution=20.0,
  n_iterations=10, seed=None)`, which sets `clusters`,
  `chain_representatives` (each chain's representative, a chain index),
  `modularity` and `graph_stats`, with `representatives` None.
- **`--work-folder`** on `fm-search cluster`: required by `--method
  greedy-leiden`, optional with `--method greedy`, refused with `--method
  leiden`. It holds `run.json` (the FoldMatch and FAISS versions, the
  parent's path, chain count, the sha256 of its `.index` and `.metadata`
  files and its `.invlists` size, the effective nprobe (the cells probed:
  an `--nprobe` above the cell count is recorded as the cell count), the
  greedy and graph settings as resolved, and each run's steps with FAISS's
  thread count and
  the GPUs searched on),
  `greedy.state.npz` (written every 900 s of greedy and at its end, to a
  temporary name, fsynced, then renamed; each checkpoint logs the rate in
  searched chains a second), the representatives' database with a
  `representatives.done` marker, and the graph's edges (`graph.pairs.i32`,
  `graph.weights.f32`, `graph.json`, `graph.done`). Running the same command
  again resumes greedy from its last state, reuses every step with its
  marker, rebuilds the representatives' database without its marker, and
  restarts the graph from its first block without `graph.done`; Leiden,
  propagation and export always run, so a rerun at another `--resolution`,
  `--leiden-iterations` or `--seed` searches nothing. A work folder of
  `--method greedy` can be continued by `--method greedy-leiden` at the same
  greedy settings (`--greedy-threshold` and `--greedy-max-neighbors` equal
  to its `--threshold` and `--max-neighbors`). Refused (exit status 2): a
  recorded setting or parent file that differs (each named with both
  values; `--nprobe` equal to the stored value is no difference), a folder
  with work files but no `run.json`, or a `run.json` of another layout. A
  moved parent with the same files is accepted; another FAISS thread count,
  FoldMatch or FAISS version, or a change between CPU and GPU search is a
  WARNING. `--output-file` may be inside
  the work folder, but not one of its files (exit status 1). Library:
  `work_folder=` on `EmbeddingClusterer.cluster_greedy` and on
  `EmbeddingClusterer.build_similarity_edges` (the edges appended to the
  files block by block and returned memory-mapped), and
  `SimilarityEdges.from_folder`.

- **`--leiden-backend [igraph|networkit]`** on `fm-search cluster`
  (`--method leiden` and `greedy-leiden`): `igraph` (the default,
  python-igraph's `community_leiden`, one thread, as before) or `networkit`,
  NetworKit's ParallelLeiden (`ParallelLeiden(G, iterations, randomize=True,
  gamma=--resolution)`), multithreaded: 5-25x faster than igraph on large
  graphs at 64 threads on Linux (126 s against 2,111 s on a 10M-chain
  graph), with partitions within igraph's seed band on CATH and Swiss-Prot.
  It needs the new optional extra **`pip install 'foldmatch[networkit]'`**
  (`networkit==11.3`; 11.2 has no `GraphFromCsr`; wheels for Linux x86_64,
  macOS 26 arm64 and Windows, none for Linux aarch64 or macOS before 26);
  without it, or with another version, `--leiden-backend networkit` is
  refused before the database is loaded (exit status 1; read from the
  package metadata, networkit is not imported until the Leiden step). On
  macOS it runs on 1 thread, where a FAISS search, ParallelLeiden and the
  same search again gave the same results in one process with torch
  loaded; more threads crashed that process (NetworKit's own OpenMP
  runtime next to torch's and FAISS's: a segmentation fault in
  ParallelLeiden), so there `--leiden-threads` above 1 is refused.
  **`--leiden-threads`** (networkit only, at least 1; default every OpenMP
  thread, NetworKit's maximum; 1 on macOS) sets NetworKit's threads before
  its graph is built, and NetworKit's and FAISS's thread counts are restored
  afterwards (on Linux they share one OpenMP runtime). With
  `--leiden-threads 1` the
  same `--seed` gives the same clusters, also in another process; on more
  threads it does not, and `--seed` then logs a WARNING. Without `--seed` a
  seed is drawn from `os.urandom`. `--leiden-iterations` is a maximum under
  NetworKit. Under `--method leiden` the graph's edges are kept as arrays
  (`build_similarity_edges`), with no igraph graph; under `greedy-leiden`
  NetworKit reads the memory-mapped edge files of the work folder, and a
  rerun with another backend or thread count reuses the searches (the
  backend and threads are recorded with each run's Leiden settings in
  `run.json`). Refused (exit status 2, before the load): `--leiden-backend`
  or `--leiden-threads` with `--method greedy`, `--leiden-threads` with the
  igraph backend, below 1, or above 1 on macOS, and a `--seed` of 2**64 or
  more with networkit. `fm-search similarity-graph` stays on igraph. Library:
  `foldmatch.types.api_types.LeidenBackend`, and `backend=` (default
  `igraph`) and `threads=` on `EmbeddingClusterer.cluster_leiden` (networkit
  needs `build_similarity_edges` first: "Edges not built. Call
  build_similarity_edges() first.") and `cluster_greedy_leiden` (checked
  before greedy runs).
- **GPU search for `fm-search cluster` (every `--method`) and `fm-search
  similarity-graph`** (`--use-gpu-index`): one replica of the index on every
  visible GPU (FAISS's `index_cpu_to_all_gpus`, not sharded: each search
  call's queries are split between the GPUs), the PQ lookup tables of an
  `ivf_pq` index in float16 (an `ivf_pq` index of 64 sub-quantizers of 8
  bits is refused on an A100 with float32 tables; a `flat` index stays in
  float32), and the CPU index kept in memory: the stored vectors are read
  from it (`reconstruct_n`), and `--method greedy-leiden` copies the
  representatives' database from it, then moves that database to the GPUs
  too. nprobe is set on the CPU index before the move (a GPU index keeps the
  value it was cloned with). On 4 A100s, FAISS searched 28,188-32,607
  queries a second at nlist 16,384, nprobe 256, k = 1000 (30.4M chains),
  against 1,011-1,752 on the node's 64 CPU cores. The float16 tables move
  scores slightly: on a 10M-chain TrEMBL sample, `--method greedy-leiden`
  on the GPUs kept 26 more representatives than on the CPU (1,886,496
  against 1,886,470), its graph had an edge Jaccard of 0.992 with the CPU's,
  and its label AMIs (Pfam clan and family, Gene3D, SUPERFAMILY, UniRef50)
  were within 0.0007 of the CPU's at resolution 10 and 20, with greedy 7.5x
  and the graph 9.9x faster on the GPUs than on the same node's CPU. Refused (exit status 2):
  `--max-neighbors`, `--greedy-max-neighbors` or `--nprobe` above 2048, the
  most FAISS's GPU indexes take (before the load; a stored nprobe above it
  after the load), and an `hnsw` database (an `auto` one that is hnsw
  included; after the load). Library:
  `FaissEmbeddingDatabase.move_to_gpu(gpu_id=0, clustering=False)`, whose
  `clustering=True` is this mode (refused without GPU support, an hnsw
  index refused), `cpu_index`, `n_gpus`, `host_index()` (the CPU index) and
  `release_index()`; `faiss_database.GPU_MAX_K`; and
  `EmbeddingClusterer(use_gpu=True)` in this mode.

### Changed

- **BREAKING — `fm-search cluster` and `fm-search similarity-graph` build the
  rescue graph by default** (`--edge-rule rescue`, above): wherever a chain
  had no edge under the old rule but has hits at or above `--threshold`, the
  graph, the GraphML file and the Leiden partition change. `--edge-rule
  lower` gives the old graph, GraphML and partitions. On Swiss-Prot the two
  rules' partitions agreed at AMI 0.987 at `--max-neighbors` 30 and 0.995 /
  0.994 at 50 / 100, within seed noise at 50 and 100. Under `rescue` the
  order of the edges in the graph (not the edges) depends on the block size
  of the search, which `--max-neighbors` and the chain count fix: each
  block's rescued edges follow its other edges. The same applies to
  `EmbeddingClusterer.build_similarity_graph`, whose `edge_rule` defaults to
  `rescue`.
- **BREAKING — `fm-search cluster`'s refusals of options a method does not
  take are one check with one message**: every such option given
  (`--resolution`, `--leiden-iterations`, `--seed`, `--edge-rule`,
  `--greedy-threshold`,
  `--greedy-max-neighbors`, `--work-folder`) is named with the methods that
  take it, for example
  "--method greedy does not take --resolution (--method leiden or
  greedy-leiden), --seed (--method leiden or greedy-leiden). Remove them, or
  use a method that takes them." (exit status 2, before the database is
  loaded). This replaces the message "... is a Leiden option: --method greedy
  has no resolution or iteration count and is deterministic.". The help of
  `--resolution`, `--leiden-iterations` and `--seed` now ends "Refused with
  --method greedy." instead of "--method leiden only.".
- **BREAKING — `fm-search cluster --use-gpu-index` and `fm-search
  similarity-graph --use-gpu-index` are refused without GPU support** (exit
  status 1, before the database is loaded: FAISS without its CUDA GPU layer,
  no visible GPU, or macOS) instead of searching on the CPU after a message,
  and they search in the GPU mode above (every GPU, float16 tables on
  `ivf_pq`, the CPU index kept) instead of one GPU with default options and
  the CPU index copied back for every pass. `EmbeddingClusterer(use_gpu=
  True)` raises `RefusalError` there.
- `fm-search cluster --max-neighbors` defaults to None, resolved by method:
  1000 under `leiden` and `greedy` (unchanged), 100 under `greedy-leiden`.
- `fm-search cluster --resolution` defaults to None, resolved by method: 1.0
  under `leiden` (unchanged) and **20** under `greedy-leiden`
  (`foldmatch.search.clustering._GREEDY_LEIDEN_RESOLUTION`). On
  `greedy-leiden` over TrEMBL samples of 1M and 10M chains (greedy 0.9,
  `--max-neighbors` 100), 20 left no cluster above 1.745% of the chains at
  10M (at most one at 1M, against 4-7 at resolution 1) and agreed with Pfam
  families better than 10 (+0.008 to +0.014 AMI), at a cost of up to 0.007
  on Gene3D and SUPERFAMILY; a lower value such as 10 keeps more
  superfamilies whole.
  `EmbeddingClusterer.cluster_leiden` keeps 1.0.
- The statistics log of `fm-search cluster` gains, under every method, the
  largest cluster's size and share of the chains, the number of giant
  clusters (more than 1.745% of the chains, compared in integers: size x
  100,000 > 1,745 x chains, the rule of the cascade tables above) and the 10
  largest cluster sizes with their shares, at INFO. Under `--method
  greedy-leiden`, with 1,000,000 chains or more, giants are also a WARNING
  that a higher `--resolution` splits large clusters; under `leiden` there
  is no such warning (on direct graphs every measured run at the default
  had giants, and a higher resolution there cost domain labels).
  `get_cluster_statistics` gains `largest_cluster_share`,
  `n_giant_clusters` and `largest_cluster_sizes`.
- `EmbeddingClusterer.cluster_leiden` stores the partition's modularity
  (`modularity`, python-igraph's or NetworKit's), and
  `get_cluster_statistics` reads it after `cluster_leiden` and
  `cluster_greedy_leiden` instead of computing it on the graph (a partition
  set by the caller still gets its graph's). `fm-search cluster`'s option
  table names `--leiden-backend` and `--leiden-threads` among the options
  `--method greedy` does not take. The help of `--leiden-iterations` adds
  "With --leiden-backend networkit, a maximum.", and that of `--seed` that
  the same seed gives the same clusters with networkit only on one thread.
- The greedy statistics (`get_cluster_statistics`) gain `n_representatives`,
  and the saturated share is printed over it (under `--method greedy` it
  equals the cluster count, so the log is unchanged).

### Fixed

- The `EmbeddingClusterer` constructor's docstring named an `index_name`
  argument that does not exist; it now documents its arguments.
- On macOS, FAISS's Metal backend (in the faiss-cpu wheel) counted as GPU
  support, so a GPU request failed with an `AttributeError` in
  `setTempMemory`. It no longer counts: the commands that fall back to the
  CPU without GPU support (the query commands, the builds) do so on macOS
  too.

## [0.12.0] - 2026-11-16

### Added

- **`--output-codes-folder`** on `fm-embedding from-sequences residue` and
  `fm-embedding from-sequences chain`: the same ESM3 pass also computes each
  sequence's residue codes, the esm-codes-v1 target codes that `fm-search
  build sequences --residue-codes` stores (8 bytes per residue), and writes
  them to that folder, in `--output-format`: `<id>.csv` (L lines of 8
  integers) or `<id>.pt` (a `uint8` tensor `[L, 8]`), as the embeddings are
  `<output-folder>/<id>.csv|pt`, or `<output-codes-name>-<rank>.parquet` (`id
  | residue_codes | seq_sha1`, `residue_codes` a `list<fixed_size_list<uint8,
  8>>`, the scoring system, its digests and the pass record in the schema
  metadata) or `<output-codes-name>-<rank>.json.gz`. Row `i` of a sequence's
  codes is residue `i`, row `i + 1` of its residue embeddings (`[L + 2,
  1536]`, with ESM3's BOS and EOS rows). The folder must exist and must not be
  `--output-folder`, compared as folders on disk (a symbolic link, `.` or a
  case variant on macOS is the same folder): a usage error, exit status 2,
  before anything is loaded. One inside the other is allowed, both ways
  (`fm-search` skips subfolders, below), unless the subfolder is named as a
  file of the other folder's output (refused below). The
  embedding files are byte for byte those of a run without the option (a
  `.json.gz` but for its gzip timestamp, as between any two runs), and the
  output folder holds them only: `fm-search build embeddings` and `query
  embedding` read a chain run's output folder as that of a plain run.
  **`--output-codes-name`** names the parquet and json files (default
  `<output-name>-codes`; like `--output-name`, no csv or pt file); without
  `--output-codes-folder` it is refused (exit status 2). Refused before ESM3,
  exit status 1: a codes name that cannot name the files, ids (csv, pt) that
  the codes folder takes for one file, a `--fasta-file` among the code files,
  one folder inside the other under the name of one of the other's files
  (`out/<id>.csv` as the codes folder of a csv run, or
  `out/inference-0.parquet` of a parquet run; the writer would meet a folder
  after the pass), FASTA records with `<`, `>` or non-ASCII sequences, an
  esm-codes bundle that cannot be fetched (only the process that starts a run
  fetches it; on several nodes, run `fm-embedding download-models` first), and
  a run that would replace an embedding file in the codes folder (an earlier
  run's output folder given as the codes folder, say; each file that the run
  would replace is read as little as tells its kind, and one of no kind,
  empty or cut short, is replaced as before). A
  sequence whose codes cannot be computed (ESM3's rows do not match its
  length) is logged as an ERROR and gets an empty table (an empty file in
  csv); the run writes every file, then ends with exit status 1 and a message
  that names how many sequences got no codes, the first ids and where their
  empty tables are. With several ranks, each rank that ends its pass posts
  its count in the process group's store and waits for the others (at most a
  day), and rank 0 then fails for the whole run while the other ranks log
  their count and end, so that no rank fails while another still writes
  (its launcher would kill it): exit status 1 under Lightning's launcher,
  `srun` and `torchrun` alike. Library: `out_codes_folder=`
  and `out_codes_name=` on `foldmatch.inference.sequence_inference.predict`
  and `foldmatch.inference.chain_complete_inference.predict`, with the same
  checks (an `out_codes_folder` that is `out_folder` raises `ValueError`), and
  a codes folder that is not an existing folder refused before ESM3;
  `scoring_system=` on the former too, as on the latter (default `None`,
  `esm-codes-v1`; used only with `out_codes_folder`). The predictions are then
  `(embeddings, ids, codes, seq_sha1s)`, `codes` one CPU `uint8` tensor `[L,
  8]` per sequence, as its `.pt` code file holds. Missing codes raise
  `foldmatch.errors.MissingResidueCodesError` (a `RefusalError`) at the end,
  on rank 0, with `count` and `ids` of the run, `rank_counts`, `rank`,
  `world_size` and the `predictions`; under a strategy that spawns or forks
  its ranks (`ddp_spawn`, `ddp_fork`, `ddp_notebook`) the calling process
  does not learn the ranks' counts and only logs a WARNING. The code
  Parquet files carry the kind `residue_code_table`, which the shard readers
  of builds and queries refuse; `fm-search build embeddings` and `query
  embedding` refuse code files moved into an embedding folder (a code Parquet
  file and a code `.pt` are named as such). The legacy `inference` CLI has no
  FASTA command, so no equivalent.

### Changed

- **`fm-search build embeddings` and `fm-search query embedding` skip
  folders in `--embedding-folder`.** They read the files of the folder named
  `*.parquet`, `*.pt` or `*.csv`, and listed a folder so named too (the
  dataset folder `x.parquet` that Spark writes, say), which they then refused
  (`... is a folder, not a Parquet file`), so the whole embedding folder was
  refused. Such a folder, or a symbolic link to one, is now skipped, not read,
  with one WARNING that names the skipped folders (the first five, and how
  many more); a symbolic link to a file is read as before. To read the files
  of such a folder, give that folder itself. A folder that then holds no
  embedding file is refused as before (`No embedding files found ...`), its
  message naming the skipped folders. `--help` of both says that subfolders
  are not read.
- **Every `fm-embedding` command (and the legacy `inference` commands, and
  the library functions that write embeddings) refuses to replace a file of
  residue codes in its output folder** (as `--output-codes-folder` writes
  them: a codes folder given as `--output-folder`, say), before ESM3, exit
  status 1; a rerun into the same folder replaces its own embedding files as
  before.

## [0.11.0] - 2026-11-12

### Added

- **`--leiden-iterations`** on `fm-search cluster`: the number of Leiden
  iterations, a fixed count (default 10, at least 1; below 1 it is refused
  with exit status 2 before the database is loaded). Fewer iterations are
  faster, with somewhat noisier partitions: on a 1M-chain graph
  (`--max-neighbors` 50), the Leiden step took 26.9-28.4 s at 2 iterations
  against 77.7-78.5 s at 10 (one thread, NERSC CPU nodes), and two seeds
  agreed at a mean AMI of 0.7548 against 0.7659 (10 pairs of 5 seeds).
  `--method leiden` only: refused under `--method greedy`, with
  `--resolution` and `--seed`, in one message.
- **`--cleanup-embeddings`** on `fm-search build structures` and `fm-search
  build sequences`: deletes the build's intermediate embedding shards from
  `--tmp-embedding-folder` once the database is built. Off by default, so the
  shards are kept as before.
- **ESM3 residue-code scoring: the building blocks.** The parts of the
  opt-in Stage-2 scoring `esm-codes-v1`, an alternative to BLOSUM62: the
  residue-code encoders
  (`foldmatch.model.residue_code_encoder`), which turn ESM3 per-residue
  embeddings into 8-byte residue codes and query encodings with the files of
  the Hugging Face repo `rcsb/foldmatch-esm-codes`; a native C
  Smith-Waterman kernel with its Python wrapper (`foldmatch.search.swkern`);
  and the versioned scoring system (`foldmatch.search.scoring_system`), a
  frozen registry entry `esm-codes-v1` that names every number and
  convention behind the scores, including the bundle's repo, pinned revision
  and file sha256s (about 26 MB), with its E-value statistics
  (`foldmatch.search.code_statistics`). A changed value will always be a new
  system name. The database build (`--residue-codes`) and the query
  (`fm-search query sequences --scoring esm-codes`), both below, use them;
  existing commands, BLOSUM62 scoring and its output are unchanged; and the
  Stage-2 aligner is `foldmatch.search.code_alignment`
  (`align_candidates_esm_codes`). `python -m foldmatch.search.swkern` runs the kernel's
  self-test (reference hash and the BLAS similarity path) and prints a JSON
  report.
- **`fm-search build sequences --residue-codes`** (opt-in, off by default).
  The ESM3 pass that computes the chain embeddings also computes an 8-byte
  ESM3 code per residue with the `esm-codes-v1` encoders, and the build
  stores them next to the database: `<output-db>.rescodes.bin` (8 bytes per
  residue), a SQLite index `<output-db>.rescodes.idx` (about 60 bytes per
  entry) and a manifest `<output-db>.rescodes.json`, written last, that
  records the scoring system, the ESM3 and bundle pins, the entry and
  residue counts, the sha256 of the codes, and how the pass computed them
  (device type and ESM3 precision, number of ranks, software versions;
  the embedding shards record the same). The first such build downloads
  the scoring bundle (about 26 MB; `download-models` fetches it in advance).
  Before ESM3 is loaded, and on every rank alike, the build refuses FASTA
  input the codes cannot be lined up with (duplicate ids, `<` or `>` in a
  sequence, non-ASCII characters), any existing output (`.rescodes.*`
  included) and a bundle that cannot be fetched or verified. After the pass
  the codes are checked against the sequence store, the pre-flight counts
  and the FAISS index; if a check fails, only the code store is removed, so
  the database still serves BLOSUM62 searches, and the embedding shards are
  kept for `build residue-codes`. FASTA (sequence) databases only. Such a
  database is searched with its codes by `query sequences --scoring
  esm-codes` (below), and with BLOSUM62 as before. Without the option the
  build and all its files are unchanged.
- **`fm-search build residue-codes DB_FOLDER INDEX_NAME --from-shards DIR`**
  rebuilds and validates the residue-code store of a database from the
  embedding shards its `build sequences --residue-codes` run kept in
  `--tmp-embedding-folder` (they are kept unless `--cleanup-embeddings`),
  without running ESM3 again; the codes are byte-identical to the original
  build's, and the manifest's `min_res_n` and build information come from
  the shards, so they describe the pass that computed the codes. `--run-id`
  picks the run when `DIR` holds the shards of several. `--force` replaces
  an existing store, but only once the new codes have passed validation: the
  new store is written next to the old one (room for both is needed
  meanwhile), and a refused or interrupted rebuild leaves the old one as it
  was. Shards without codes, of another encoding, or whose entry count
  differs from the database's are refused before anything is changed.
- **A split sequence build for multi-node GPU runs: `fm-search build
  sequences-embed`, `build sequences-index` and `build sequences-seal`.**
  After its ESM3 pass, `build sequences` builds the FAISS index, the sequence
  store and the residue-code store in one process, while the other nodes of
  the job stay allocated: in a build of 30 million sequences on 8 GPU nodes
  this phase took 7.4 of the 20.6 hours. The split build ends the GPU job with
  the pass and builds the database in a job of its own on one CPU node; `build
  sequences` itself is unchanged. Step 1, `build sequences-embed`, takes the
  input and pass options of `build sequences` (`--fasta-file`, `--min-res-n`,
  `--accelerator`, `--devices`, `--num-nodes`, `--strategy`, `--batch-size`,
  `--num-workers`, `--residue-codes`), runs its pre-flight and ESM3 pass on
  every rank and keeps the embedding shards in `--shards-folder` (the
  `--tmp-embedding-folder` of `build sequences`, renamed); rank 0 then checks
  them and writes, last, a run record `emb_<run id>.run.json` beside them,
  which holds the FASTA's size, sha256 and pre-flight counts, each shard's
  rows and size, the pass and `--output-db`, the database step 2 is to build
  (refused if any of its files exists). Step 1 writes no database file and
  logs the command of step 2. Step 2, `build sequences-index`, runs in one
  process, without ESM3, a GPU or a download: it builds from the run in
  `--from-shards` (`--run-id` picks one when the folder holds more than one
  run, unfinished ones included), with the index options of `build sequences`
  (`--index-type`, `--ivf-nlist`, `--ivf-nprobe`, `--load-batch-size`,
  `--use-gpu-index`), into `--output-db`, which may differ from the recorded
  one. Its `--residue-codes` defaults to what the run computed;
  `--no-residue-codes` leaves the code store out (`build residue-codes
  --from-shards --run-id` adds it later), and `--cleanup-embeddings` deletes
  the record, then the shards, once the database is built. Before it writes
  any database file, step 2 checks the record, that the shards are the
  recorded ones with their sizes and rows, their schema (with codes, those of
  the system the record names, with this FoldMatch's digests), the FASTA
  against the record (its size, then its sha256, then its pre-flight counts)
  and the id of every shard row against the FASTA entry the pass gave it. Step
  1 takes a stat of the FASTA on every rank before its pre-flight and after
  its pass, and step 2 around its own reads, so a FASTA that changes during
  either step is refused (step 2 then removes the files it wrote). A rank may
  read a node-local copy of the FASTA, which must be a byte copy of rank 0's:
  only rank 0's copy is hashed. A run embedded by another FoldMatch version is
  built with a warning. A FAISS refusal (an `ivf_pq` setting the data cannot
  take, say) costs no GPU time: rerun step 2 with other options. From the same
  shards, the two steps write the files of `build sequences` byte for byte,
  except `build.created_utc` and `build.run_id` in the residue-code manifest
  (and the copy in its index) and the added `build.split: true`; `hnsw` and
  `ivf_pq` indexes are byte-identical, as between any two builds, only at one
  thread, and an `ivf_pq` index holds the path of its `.invlists`, so only at
  the same `--output-db`. Every refusal of the three commands is an error
  with exit status 1 (2 for a usage error), with or without
  `--residue-codes`. The recipe: run `fm-search download-models` once on a
  login node first (no rank of a multi-node `--residue-codes` run downloads);
  run step 1 in the GPU job as `srun --kill-on-bad-exit=1 ... fm-search build
  sequences-embed ...`, with a generous wall time (step 1 cannot resume) and
  one shards folder per build on storage that every node can write and that
  outlives the job (such as `$SCRATCH`); and run step 2 as its own job on one
  CPU node, submitted with `sbatch -C cpu -N 1 --dependency=afterok:<job 1>
  --kill-on-invalid-dep=yes` and started without srun, with a generous wall
  time too. At 30.4 million sequences with `--residue-codes`, step 2 with the
  `faiss-cpu` 1.15.1 wheel FoldMatch now pins (see *Changed*) took 3 h 33 min
  on one CPU node (128 cores and FAISS threads): 2 h 37 min for the `ivf_pq`
  index, 16 min for the sequence store, 30 min for the residue-code store and
  4 min for the shard id check. On one GPU node (64 cores and threads) it took
  2 h 47 min, 1 h 45 min of it for the index, and with FAISS 1.15.1 built on
  MKL (the official `pytorch` conda channel's build; see the README) 2 h 02
  min, 59 min of it for the index: ask for 6 hours. The `faiss-cpu` 1.13.2
  wheel's single-threaded BLAS made the index take about 7 to 8 hours whatever
  the thread count; the index phase logs a line, a warning except on macOS,
  when FAISS's BLAS is single-threaded. A step 2 killed by its wall time
  cannot resume: it leaves `<output-db>.build.lock`
  and partial database files, which the next step 2 lists and which must be
  deleted before FAISS is rebuilt from scratch. A project with GPU hours only
  may run step 2 on one GPU node, where `ivf_pq` fits (`flat` and `hnsw` may
  not). To keep several builds in one folder, set `FOLDMATCH_RUN_ID` in job 1
  and pass the same value to step 2 as its `--run-id`. Step 2 and the seal
  refuse to run as one of several ranks, or in the batch step of a job of more
  than one node, and warn in a one-task srun step of such a job and in a
  one-node job with GPUs. They refuse before Lightning and torch are
  imported (which can take minutes on a compute node), and so do step 2's
  other refusals up to its index phase (the run record, the residue-code
  options, the build lock, existing database files, the shards and the FASTA
  against the record) and every refusal of the seal, which never imports
  them: within seconds of the launch once the file system has the
  environment's files cached (a first launch on a node can take a minute).
  The refusal in the batch step, like the srun step's warning, ends with the
  command line to run in the one-node CPU job,
  as it was invoked (`fm-search ...` through the console script), after a
  `cd` to the folder it ran in when the line depends on it (a relative path,
  or `python -m`); the refusal as one of several ranks ends with the command
  to launch once. The command is on a line of its own, indented, so that it
  can be copied whole. Step 2 sets FAISS's OpenMP threads to the
  physical cores it may use (and the threads of the BLAS libraries
  threadpoolctl finds, which it logs), unless `OMP_NUM_THREADS` (for BLAS also
  `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` or `VECLIB_MAXIMUM_THREADS`) is
  set; on macOS it leaves them as they are. On Linux, FAISS's own OpenBLAS,
  in the `faiss-cpu` wheel, is one of those libraries: an OpenMP build, it
  runs FAISS's OpenMP threads (at most 128 in the x86_64 wheel), so
  `OMP_NUM_THREADS` sets it and `OPENBLAS_NUM_THREADS` does not (the log line
  says so). With the wheel, the OPQ step of an `ivf_pq` training does not gain
  from more threads, which is most of why the CPU node above took longer than
  the GPU node. With the wheel, run step 2 with `OMP_NUM_THREADS=64` on a node
  of more than 64 physical cores (it sets the threads of the whole step 2; not
  timed at this scale on a 128-core node), and expect the warning that FAISS
  has fewer threads than cores; with the MKL build, leave it unset. It holds
  a lock, `<output-db>.build.lock`, while it builds, so a second step 2 into
  the same database is refused; a lock left by a killed job is reported with
  its content, the database files present and what to delete. `build
  sequences-seal --fasta-file F --from-shards S --run-id X` recovers shards
  that have no record: those of a step 1 whose rank 0 stopped after the pass
  (wall time, out of memory, a full disk; when step 1 itself refuses then, its
  error gives the command), and those a `build sequences` kept when its index
  phase failed. In one process and without ESM3, it checks them against the
  FASTA (the entry count, each rank's rows, the shard schema and the id of
  every row, and with residue codes each row's `seq_sha1` against the sha1 of
  its sequence) and writes their record, marked as sealed (step 2 then warns
  that the shards are bound by these checks, not by the pass, and takes the
  FoldMatch version of the pass from residue-code shards, the only ones that
  record it). A run without residue codes needs the `--min-res-n` it used,
  which its shards do not record. Shards written by FoldMatch 0.8.0 and
  earlier embedded the FASTA's sequences before they were normalised, so a
  database sealed from them matches a fresh build only when the FASTA's
  sequences are uppercase with no whitespace inside their lines; otherwise
  embed them again.
- **`fm-search query sequences --scoring esm-codes`** (opt-in; `--scoring
  blosum62`, the BLOSUM62 Stage 2 as before, stays the default). Stage 2
  aligns each query with its Stage-1 candidates through their ESM3 residue
  codes, on a database built with `build sequences --residue-codes`, using
  the scoring system its residue-code manifest names (`esm-codes-v1`). The
  ESM3 pass that embeds the queries also computes their residue encodings;
  the native kernel scores every candidate, the E-value of a hit is
  calibrated against a fixed panel of 1,000 UniRef50 sequences and computed
  over the database's residue count, and only the hits that pass
  `--max-evalue` are traced back for the alignment columns. Hits are ranked
  by score. One scoring per run. Under esm-codes, `--min-seq-identity` and
  `--min-coverage` default to 0 and `--max-evalue` to `1e-3`, as under
  BLOSUM62 (explicit values are honoured; the help gives both scorings'
  defaults), and the BLOSUM62 options `--gap-open`, `--gap-extend`,
  `--comp-bias-corr`, `--comp-bias-corr-scale`, `--significance-mode`,
  `--significance-sample-size`, as well as `--no-seq-identity`, are refused
  (exit status 2), whatever their value. Before ESM3 is loaded, and on every
  rank alike, the query is refused with a one-line message (exit status 1)
  when its FASTA has duplicate ids, `<` or `>` in a sequence, or non-ASCII
  characters; when the database was built without `--residue-codes`, or
  its codes are a partial build; when the codes were built for a scoring
  system this FoldMatch does not know (a database from a newer FoldMatch)
  or do not match the system or the database's sequence store; when the
  native kernel cannot be loaded (the message gives the command that builds
  it); and when the scoring bundle cannot be fetched or verified (only the
  process that starts a run downloads it). Once the index is loaded, codes
  whose entry count differs from the FAISS index are refused. A hit is
  inside the calibrated domain of the E-values (`ecal=1`) when the query
  has 21 to 966 residues, the target at most 3,000, both at most 1%
  non-standard residues and the target at least 2 distinct codes; other
  hits are still reported, with `ecal=0`, and one warning per run gives the
  counts. A query of one residue, or whose encoding rows are all identical,
  reports no hits. Stage 2 runs in a pool of worker processes that load
  neither torch nor ESM3, after ESM3 and the aggregator have been freed:
  `--align-workers N` uses N workers; by default the pool has up to one
  worker per physical core (SMT siblings count once) and starts only as many
  as the work needs, so a small query does not start a worker on every CPU
  (a later batch of queries with more work grows the pool). Its output does
  not depend on the number of workers. A worker needs about 5 bytes per
  residue pair of the pair it aligns (up to 1.3 GiB for the longest pairs it
  aligns, 2^28 residue pairs; longer ones are skipped and counted) and keeps
  at most 128 MiB of it between tasks; a worker that is killed (for example
  by the out-of-memory killer) stops the run with an error. The query
  encodings are written next to the query's embedding shards in
  `--tmp-embedding-folder` and deleted with them at the end of the run, also
  when it fails (a process whose ESM3 pass fails deletes the shard it wrote).
- **New `--format-output` fields `rawrev`, `q90`, `rawadj` and `ecal`**, filled
  by `query sequences --scoring esm-codes`: the score of the reversed query,
  the query's 0.9 quantile over the scoring panel, the adjusted score behind
  `evalue` and `bits` (`raw - rawrev - q90`), and whether the hit is inside
  the calibrated domain (`1`/`0`). Under esm-codes `raw` is the forward score
  with three decimals, `evalue` is computed in log space, so it never
  underflows, and `bits` is rounded half up (`floor(x + 0.5)`, also for a
  negative bit score). The four fields render empty under BLOSUM62 and in
  `query db`. BLOSUM62 columns, `bits` included, and the default columns are
  unchanged.
- **esm-codes Stage 2 speed** (measured on one AMD EPYC 7763 node, OpenBLAS,
  one BLAS thread per worker; the output does not depend on any of the
  settings below). On one core, scoring a 300-residue query against 1,000
  candidates and tracing back the hits that pass takes 0.25 s at
  `--max-evalue 1e-3` (none passed in this benchmark) and 0.49 s at
  `--max-evalue inf` (all 1,000 traced back); BLOSUM62's Stage 2 takes
  2.65 s on the same targets. The per-query panel pass that calibrates the
  E-value adds 0.11 s at 71 residues, 0.38 s at 300 and 1.17 s at 966. With
  100 candidates a query takes 0.15 / 0.40 / 1.29 s at 100 / 300 / 1,000
  residues on one core, 1.5-1.6x the BLOSUM62 time (codes are faster from
  about 160 candidates on), and 0.03 / 0.07 / 0.20 s on 8 workers. On 64
  workers, 640 queries x 1,000 candidates run at 128,000-154,000 candidate
  pairs per second at `1e-3` and 58,000-67,000 at `inf` (the lower ends
  with the workers pinned to 65 cores, the higher with the default
  affinity). A worker's memory stays under 70 MiB at 1,000 residues x 1,000
  candidates.
- **`fm-search download-models`**: the same command, with the same `--system`
  option and help, as `fm-embedding download-models` and `inference
  download-models`, since `fm-search` now uses the scoring bundle too.
- **`fm-search cluster --method greedy`**: greedy representatives in one
  streamed pass over the database, for collections whose similarity graph does
  not fit in memory. Chains are taken in database order; a chain in no cluster
  yet becomes a representative and takes the chains among its
  `--max-neighbors` nearest that score at least `--threshold` and are in no
  cluster yet. Each block's search results are dropped once used, so memory
  grows with the number of chains, not with the number of edges, and only
  chains no representative has taken are searched. Deterministic (no seed).
  Clusters have at most `--max-neighbors` + 1 chains and, when most
  representatives have `--max-neighbors` neighbours above `--threshold`, are
  bounded by `--max-neighbors` rather than by `--threshold` (the statistics
  report that share, with a warning when it is above half). Results depend on
  database order. The output gains a 4th column, `representative` (the
  representative's chain id), and cluster ids are numbered by decreasing size
  under both methods (`cluster_id` 0 is the largest cluster; Leiden's already
  were). `--method leiden`, the graph and Leiden as before, stays the default.
  Measured with this command: 30,430,281 chains, `ivf_pq`, `--max-neighbors`
  1000, `--threshold` 0.8, one NERSC m4468 CPU node (2 x AMD EPYC 7763, 128
  cores / 256 threads, `OMP_NUM_THREADS` 128): 53.4 min from the load to the
  last block, 54:11 min wall for the whole command (with the start-up, the
  statistics and the export of the 1.65 GB file), peak RSS 5.57 GiB.

### Changed

- **`fm-search cluster` and `fm-search similarity-graph` build the graph many
  chains per FAISS call.** They searched one chain per FAISS call and went
  through its neighbours in Python; they now read and search blocks of at most
  16,384 chains (whose results take about 200 MB at the default
  `--max-neighbors` 1000) and keep the edges with NumPy, which is much faster.
  The edge rule is unchanged: an edge comes from the search of its
  lower-numbered chain, in chain order, then in FAISS's rank order. On `hnsw`
  the graph is the same, and so are the files of `cluster` (for the same
  `--seed`) and `similarity-graph`. On `flat` it is the same up to float
  rounding (scores within about 2e-6 at 1536 dimensions), so a pair at
  `--threshold` or tied at a chain's `--max-neighbors`-th score can gain or lose
  its edge, and near-tied neighbours of a chain can change order, which can
  change the clusters of the same `--seed`; the scores now depend on FAISS's
  thread count, as batched `flat` searches already do. Both commands log the
  time of the graph build, and `cluster` that of the Leiden clustering.
- **`fm-search cluster` and `fm-search similarity-graph` need much less memory
  per edge to build the similarity graph.** The kept edges are no longer
  concatenated into one array, they are handed to igraph without a temporary
  NumPy array conversion, and equal edge weights are stored once. The graph,
  its weights, the clusters and the output files are unchanged.
- **BREAKING — `fm-search cluster --method greedy` refuses `--resolution` and
  `--seed`**, the Leiden options (greedy has no resolution and is
  deterministic), in one message. **`--max-neighbors` below 1 is refused** by
  `cluster` and `similarity-graph` before the database is loaded (it raised a
  bare FAISS `AssertionError` after the load). `--resolution`'s default, 1.0,
  is now stated in its help instead of Typer's `[default: 1.0]`.
- **BREAKING — `fm-search cluster`'s Leiden step runs on python-igraph's
  `Graph.community_leiden`** (modularity, the same objective at
  `--resolution`, a fixed 10 iterations by default, set by the new
  `--leiden-iterations`) instead of `leidenalg` run to convergence;
  `leidenalg` is no longer a dependency. `--resolution` works as before: at
  0.5 and 2.0 on a 1M-chain graph (`--max-neighbors` 50) the new partitions'
  largest cluster, cluster count and modularity overlap `leidenalg`'s across
  seeds, and the new partitions agree with `leidenalg`'s about as well as two
  seeds of either library agree. **Partitions and cluster labels change for
  the same `--seed`**, by about as much as a change of seed: on a 1M-chain
  graph (`hnsw`, `--threshold` 0.8, `--max-neighbors` 1000), the new
  partitions agree with `leidenalg`'s converged ones at AMI 0.857 (ARI 0.778;
  3 seeds against 2), while two `leidenalg` seeds agree at AMI 0.854 (ARI
  0.763) and two new seeds at 0.859 (ARI 0.790); modularity 0.6663-0.6687
  against 0.6653-0.6696. The Leiden step took 679-852 s instead of
  6,514-7,671 s on that graph (one thread, NERSC CPU and GPU nodes), and
  needed about 5.1 GiB of working memory instead of 11.8 GiB in a standalone
  run of the Leiden step on that graph (`cluster`'s own `leidenalg` Leiden
  phase measured about 8.7 GiB there). In `cluster` itself (seeds 42-44,
  `--threshold` 0.8, `--max-neighbors` 1000, Linux x86_64 at 128 threads),
  the Leiden phase needed 5.1 GiB above the built graph instead of 8.7 GiB
  on that `hnsw` database, and the run peaked at 20.2 GiB instead of 23.79
  GiB (VmHWM); on a 1M-chain `ivf_pq` database (447,547,205 edges), 10.3
  GiB instead of 17.1 GiB, a peak of 28.16 GiB instead of 34.99 GiB, and a
  Leiden step of 1,714-1,936 s instead of 17,945 s (new: a NERSC GPU node;
  old: a CPU node). Cluster ids stay by decreasing size (0 the largest),
  ties now by the smallest chain index, as under greedy. **`--seed` below 0
  is refused** (exit status 2, before the load): the new generator gives
  seeds n and -n the same partition. `--seed` 2**31 and above now work
  (`leidenalg` raised `OverflowError`). **`--threshold` below 0 with
  `--method leiden` is refused when a kept edge score is negative** (exit
  status 2, after the graph is built; previously `leidenalg` raised a bare
  `BaseException` then). A negative threshold whose kept scores are all at
  least 0 worked and still works. **Library**:
  `EmbeddingClusterer.cluster_leiden` returns a NumPy array (it returned a
  list); its `n_iterations` defaults to 10 and must be at least 1 (it
  defaulted to -1, run to convergence); it raises `ValueError` for a seed
  below 0 (`leidenalg` accepted negative seeds; the new generator gives seeds
  n and -n the same partition) and for a graph built with a negative kept
  weight. It seeds python-igraph's random generator privately
  (`random.Random(seed)`), leaving Python's global `random` state untouched
  as `leidenalg` did, and restores python-igraph's generator to the `random`
  module afterwards (a caller's own igraph generator is replaced). Seeds are
  integers of at least 0 (`operator.index`: NumPy integers accepted, floats
  refused).
- **Structure-based chain selection keeps chains with at least `min_res_n`
  residues** (was more than `min_res_n`). This covers `fm-search build
  structures`, `fm-embedding` and `inference`, and matches `FoldMatch(min_res=...)`
  at query time and the FASTA paths, which already used "at least". Databases and
  embeddings built with a non-zero minimum now also include chains of exactly
  that length.
- **The ESM3 weights are pinned.** FoldMatch now downloads `rcsb/rcsb-esm` at
  revision `636acb420daf674df37ab0220f56061a5de2f169` instead of whatever its
  `main` branch points to, and refuses any `esm3_sm_open_v1.pth` other than the
  one with sha256
  `5ead5a135c658068db6a4f1b933e72d6110992c4668822e1c0e2dcc53e38acd9`. These are
  the weights FoldMatch already used, so embeddings do not change. In the usual
  Hugging Face cache layout the check reads the file's blob name, which is its
  sha256, and costs nothing; when the layout hides it (a `local_dir` download or
  a copied snapshot), the 2.8 GB file is hashed once per process. An offline
  installation (`HF_HUB_OFFLINE=1`) whose cache holds only an older
  `rcsb/rcsb-esm` snapshot must run `download-models` once online.
  Every `torch.load` now passes `weights_only=True` (already PyTorch's default
  from 2.6), so model and residue-embedding files cannot run pickled code.
- **FASTA sequences are normalised before ESM3.** ASCII whitespace inside
  sequence lines is removed and ASCII letters are uppercased before a sequence
  is embedded, stored in the sequence store or aligned in Stage 2, on every
  FASTA path (`fm-search build sequences`, `fm-search query sequences`,
  `fm-embedding`, `inference`) and in `FoldMatch.sequence_embedding` (Python
  API). ESM3 used to read lowercase letters, and spaces or tabs inside a line,
  as unknown residues, so the chain embeddings of such records were wrong
  (cosine 0.31-0.34 to the correct ones on the test fixture): rebuild databases
  and redo embeddings made from lowercase or soft-masked FASTA. `--min-res-n`,
  and `min_res`/`max_res` of `FoldMatch.sequence_embedding`, now count residues
  without whitespace. Uppercase FASTA without whitespace inside its sequence
  lines gives exactly the same results as before.
- **FASTA problems and existing outputs are reported before the ESM3 pass.**
  `fm-search build sequences` now refuses an existing `.index`, `.metadata`,
  `.invlists`, `.sequences` or `.rescodes.*` file before computing any
  embedding; before, the existing database was only refused after the whole
  pass, and a leftover `.sequences` file made the build fail at the end.
  `fm-search build structures` checks `.index`, `.metadata` and `.invlists` up
  front in the same way. `build sequences` and `query sequences` scan the FASTA
  once on every rank before ESM3 and log a warning for duplicate ids, sequences
  containing `<` or `>`, and non-ASCII sequences, then go ahead as before. If
  the sequence store written after the pass disagrees with that scan (the FASTA
  changed during the build), the build fails and removes the database files it
  wrote, so it can simply be run again. A FASTA with no sequence of at least
  `--min-res-n` residues (or an empty one) is refused before ESM3 too, instead
  of failing after the pass with "No embeddings provided". `fm-search query
  sequences` and `fm-search query db` decide whether Stage 2 runs before ESM3
  or the search, and check the sequence stores it will read: `--seq-identity`
  without a store, an incomplete store and an E-value filter over an empty
  database are reported there.
- **An unknown `--format-output` field is refused before the ESM3 pass**
  by `fm-search query sequences --scoring blosum62` too, as under esm-codes:
  whenever Stage 2 runs, an empty list or an unknown field is now a usage
  error (exit status 2) reported before the queries are embedded. Before, the
  queries were embedded first and the command then failed with exit status 1
  (and the Python function `query_database_from_fasta` raised `ValueError`;
  it now raises `typer.BadParameter`). An embedding-only search does not use
  the option and still ignores it. `fm-search query db` now checks it too,
  before its search (see *BREAKING — the BLOSUM62 Stage 2 needs the native
  kernel* below).
- **An interrupted sequence-store build is detected.** A `.sequences` file
  whose build stopped part way (it now records its totals last) is refused
  with an "incomplete" error instead of being read as the whole database:
  delete the database and rebuild it.
- **Embedding shards are named per run.** The intermediate files in
  `--tmp-embedding-folder` are now `emb_<run id>-<rank>.parquet`. The run id is
  `FOLDMATCH_RUN_ID` when set; in a task of an `srun` step it is built from the
  job id, step id, restart count and a digest of the command's arguments, so
  the tasks of a step agree and the commands it runs one after another do not;
  otherwise, including the batch step of an `sbatch` script, the launching
  process draws a random id and passes it to the ranks it starts. `fm-search
  query sequences` deletes its query shards after the search; build shards are
  kept unless `--cleanup-embeddings` is given. A rank above 0 started without a
  shared id refuses to start: set `FOLDMATCH_RUN_ID` to the same value for every
  rank whenever something other than `srun` or Lightning starts the ranks, that
  is `torchrun`, or a multi-node run outside SLURM started on each node with
  `NODE_RANK` (set it on every node: otherwise the other nodes refuse and node 0
  waits for them until the one-day process-group timeout). Every rank also
  refuses to start when shards with its run id are already in
  `--tmp-embedding-folder` (the same command run twice in one `srun` step, or a
  reused `FOLDMATCH_RUN_ID`). After a FASTA pass, rank 0 checks that the shards
  hold exactly one embedding per entry, and a missing rank is now an error
  instead of being dropped silently.
- **`fm-search build sequences` logs its index phase.** When rank 0 starts the
  FAISS index it logs the FAISS version and OpenMP threads, how many of the
  node's CPUs (and physical cores) the process may use, and `OMP_NUM_THREADS`,
  with one line per thread pool threadpoolctl finds; a line naming FAISS's
  BLAS library when it is single-threaded, as the `faiss-cpu` 1.13.2 wheel's
  was (a warning, except on macOS: the `ivf_pq` training and adds then run on
  one core; the line says to install the pinned `faiss-cpu` 1.15.1, whose
  OpenBLAS is multi-threaded, or a FAISS built on MKL); and, except on
  macOS, a warning when FAISS has fewer threads than usable physical cores,
  naming the cause: `OMP_NUM_THREADS`, which Lightning's DDP launcher sets
  during a multi-device pass when it is unset (to the CPUs the rank may use
  divided by the devices per node; the lines say so, and exporting
  `OMP_NUM_THREADS` before the run chooses FAISS's threads); then the time
  taken by the FAISS index, the sequence store and the residue-code store. A
  build on more than one node (`--num-nodes`) also logs that the other nodes
  stay allocated through this one-process phase, and that `build
  sequences-embed` and `build sequences-index` (see *Added*) release them. The
  outputs are unchanged.
- **The `--load-batch-size` help of the build commands is corrected.** It said
  that larger batches (65536 and more) use many-core nodes better during an
  IVF-PQ build, but FAISS adds IVF-PQ vectors in chunks of 32768 whatever the
  batch: a larger one only takes more memory.
- **`--max-evalue` against an empty database is an error.** With an E-value
  filter (including the default `--max-evalue 1e-3`), `fm-search query
  sequences`, `fm-search query db` and `align_candidates` now refuse a database
  whose residue count is 0 or negative, with a message that names the likely
  cause (an empty or unbuilt sequence store) and the two ways out: delete the
  database and rebuild it with `fm-search build sequences`, or pass
  `--max-evalue inf` (`max_evalue=None`). The CLI reports it before the ESM3
  pass or the search. Before, a query against an empty sequence store returned
  no hits with only "missing from sequence store" warnings, and
  `align_candidates` failed with an unrelated error from deep inside the
  alignment loop.
- **`--min-coverage` help text corrected** on `fm-search query sequences` and
  `fm-search query db`: a hit is kept only if the query coverage and the subject
  coverage both reach the value, so it is dropped when either side is below.
  The old text suggested the opposite. Filtering itself is unchanged.
- **The BLOSUM62 Stage 2 aligns on FoldMatch's native SIMD kernel: the same
  output, about 23 times faster.** `fm-search query sequences`
  (`--scoring blosum62`, the default), `fm-search query db` and
  `align_candidates` align each (query, candidate) pair with `fmswi_align`, an
  integer Smith-Waterman added to FoldMatch's compiled library (the one of the
  esm-codes kernel), instead of biotite's `align_optimal`. It uses a striped
  query profile in 16-bit SIMD lanes (SSE2, AVX2, NEON, or a portable build) and
  redoes a pair in 32-bit lanes when its score could overflow them; the scores
  are exact integers, so every build gives the same results. It reproduces
  biotite 1.7.1's `align_optimal` with `local=True` and affine gaps, ties
  included: the same score, end cell and path, hence the same value in every
  output column. On the full nbt.3988 benchmark, the Stage-2 tables were
  byte-identical: 17,733,246 rows at `--threshold 0.7` and 9,503,077 at `0.8`.
  Stage 2 of the 0.7 search took 486 s instead of 11,403 s (468 to 486 s over
  the runs with the slices described below), on the CPU of one Perlmutter GPU
  node (a 64-core AMD EPYC 7763) with 128 workers. The kernel alone aligned the
  benchmark's largest query in 72 s instead of 9,864 s, and cut the end of the
  run that waited on the longest queries from 8,459 s to 4 s. Pairs are now also
  handed to the workers in slices of about a quarter of each worker's share of
  the DP cells (a pair larger than that is a slice of its own), the largest
  first, which shortens that end of the run to under 1 s. The composition-bias
  correction (`--comp-bias-corr`) is part of the query profile and costs nothing
  more. The traceback needs one byte per DP cell (359 MB for the benchmark's
  largest pair, where biotite took 4.87 GB). A worker process that cannot load
  the kernel now fails Stage 2 instead of hanging it.
  `python -m foldmatch.search.swkern`, the kernel's self-test, also checks
  `fmswi_align` against a golden digest and reports it under `fmswi`. biotite
  remains a dependency: it supplies the BLOSUM62 matrix and the
  `--significance-mode sampled` statistics.
- **BREAKING — the BLOSUM62 Stage 2 needs the native kernel, and its gap costs
  are checked before Stage 1.** A search that runs Stage 2 under BLOSUM62 now
  needs FoldMatch's compiled kernel, as `--scoring esm-codes` already did. An
  install without it (the pure-Python package a build from source falls back to
  when it finds no C compiler; see *Platform wheels* below) aligned with
  biotite; `fm-search query sequences` and `fm-search query db` now refuse it
  before Stage 1, with exit status 1 and the command that rebuilds or reinstalls
  the kernel, and `align_candidates` raises `KernelError`. There is no fallback.
  Embedding-only searches (`--no-seq-identity`, or a database without a sequence
  store) do not need the kernel. `--gap-open` must now be at least 1 (0 was
  accepted) and `--gap-extend` at least 0, both at most 1,048,576; the sign is
  still ignored. Called from Python, a gap cost must be a whole number: a float
  such as `11.0` is still taken as 11, but `10.5`, which biotite truncated to
  10, is now refused. Under `--significance-mode default`, gap costs other than
  11/1 are refused, as before, whenever the run needs significance (an `evalue`
  or `bits` column in `--format-output`, or a finite `--max-evalue`, `1e-3` by
  default). `--significance-sample-size` must now be at least 2 (the Python
  functions check it when they compute the sampled significance): under
  `--significance-mode sampled`, 1 and 0 gave infinite or NaN bit scores and
  E-values, and a negative size failed after Stage 1. These refusals now come
  before Stage 1, before the queries are embedded (`query sequences`, on every
  rank) or the database is loaded (`query db`), as usage errors (exit status 2)
  that name the options and, for 11/1, the ways out
  (`--gap-open 11 --gap-extend 1`; `--significance-mode sampled`; or
  `--max-evalue inf` with neither column); the 11/1 refusal came after Stage 1,
  with exit status 1 (the Python functions `query_database_from_fasta` and
  `query_database_from_database` now raise `typer.BadParameter` for them).
  `align_candidates` checks the gap costs the same way before it reads a
  sequence or starts a worker (`ValueError`, or `TypeError` for one that is not
  a whole number). A gap cost of `-11`/`-1` now counts as 11/1 under
  `--significance-mode default` (it was refused there). Whenever Stage 2 runs,
  `query db` also refuses an unknown or empty `--format-output` field before its
  search, as a usage error (exit status 2); it failed with exit status 1 after
  the search.
- **Long FASTA sequences need far less ESM3 memory.** For sequence-only input
  (the FASTA paths of `fm-search`, `fm-embedding` and `inference`, and
  `FoldMatch.sequence_embedding` in the Python API), ESM3 now runs without its
  geometric attention, which has no coordinates to attend to there but
  allocated a tensor that grows with the square of the sequence length. ESM3
  ran out of memory at 2,750 residues on a 40 GB A100; 16,000 residues now fit
  in about 10 GiB. On a CPU node a 4,000-residue sequence needed 83 GiB and now
  needs 8.3 GiB, and a 1,500-residue sequence takes 10 s instead of 56 s on an
  M1 Max CPU. Embeddings are bit-identical. Structure inputs are unchanged. In
  the Python API, ESM3 calls on one model from several threads now run one at
  a time, so that no structure embedding runs while another thread has
  geometric attention switched off.
- **Platform wheels; installing from source needs a C compiler.** FoldMatch now
  contains a small compiled library (the Smith-Waterman kernel above), so the
  release publishes platform wheels for Linux x86_64 and aarch64 (built in
  manylinux_2_28 images) and macOS arm64 and x86_64 (macOS 11 or later), and
  the classifiers name Linux and macOS instead of "OS Independent". Anything
  that builds FoldMatch from source compiles the kernel and needs GCC 12 or
  later, or Clang 14 or later: an install from the sdist (another platform, or
  `pip install --no-binary foldmatch`), an editable install (`pip install -e
  .`, `uv sync`) and `hatch test`. Without a usable compiler the install still
  succeeds, with a warning, as a pure-Python package: everything works as
  before except the Stage 2 of a search (under either scoring, and in `query
  db`: the BLOSUM62 Stage 2 aligns on the kernel too, see above), which refuses
  to run and prints the reinstall command, `pip install --no-cache-dir --force-reinstall
  --no-binary foldmatch foldmatch` (pip caches the pure-Python wheel, hence
  `--no-cache-dir`). Set `FOLDMATCH_REQUIRE_NATIVE=1` to make a failed compile
  an error instead; CI, the release wheels and the Docker image do. In a
  source checkout, rebuild the kernel after editing its C source with `python
  -m foldmatch._native.build`; a library built from other source is refused.
- **`threadpoolctl` is a declared dependency** (`threadpoolctl==3.6.0`,
  exactly pinned like the others). The esm-codes Stage 2 uses it to limit to
  one thread the BLAS of its worker processes and of an in-process run, which
  keeps reruns bit-identical; it already came with `esm` (through
  scikit-learn), and the code still works without it. threadpoolctl cannot
  limit Apple Accelerate (numpy's BLAS on macOS): an in-process run there
  keeps Accelerate's own thread count and says so once in the log, while the
  worker processes are limited through `VECLIB_MAXIMUM_THREADS=1` either way.
- **`faiss-cpu` 1.15.1** (was 1.13.2). On Linux its wheels bundle an OpenMP
  build of OpenBLAS, where 1.13.2's OpenBLAS was single-threaded. The OPQ and
  k-means training of an `ivf_pq` index, the IVF assignment of its adds and
  batched flat searches therefore run on FAISS's OpenMP threads, at most 128
  for BLAS in the x86_64 wheel (see the README, *FAISS threads*): an `ivf_pq`
  index of 30 million sequences, about 7 hours with 1.13.2 on any node, took
  1 h 45 min on a 64-core node at 64 threads and 2 h 37 min on a 128-core node
  at 128, where the wheel's OPQ training runs slower than at fewer threads.
  `OMP_NUM_THREADS` sets those threads; `OPENBLAS_NUM_THREADS` does not. The
  one-thread BLAS limit of an in-process esm-codes Stage 2 now reaches that
  OpenBLAS too, and so FAISS's OpenMP threads (and torch's, which share them
  when torch is loaded first) while it runs; it then sets every OpenMP runtime
  back to its thread count, where threadpoolctl's restore alone left them at
  the OpenBLAS's own, older count. Index files written by either version are
  read by both, and the two search one database alike up to float rounding,
  which can reorder tied hits (with `hnsw`, 5 to 7% of searches changed a
  hit). With the wheel, rounding and so the order of tied hits also depend on
  FAISS's thread count: set `OMP_NUM_THREADS` to the same value for
  bit-identical reruns. Any rebuild of an `ivf_pq` index gives a different,
  equally valid index (at 30 million entries, an MKL build below shared 57% of
  its top-100 hits with the 1.13.2 index, wheel builds 58 to 59% with an MKL
  build, and two wheel builds at 64 and 128 threads 59% with each other), so
  compare only searches made on the same database.
  A FAISS built on MKL, from the official `pytorch` conda channel (Linux
  x86_64, Python 3.12), is faster still for large `ivf_pq` builds; the README
  gives the install and its caveats. On macOS the wheel still uses Accelerate
  and bundles its own OpenMP runtime, so FoldMatch still sets
  `OMP_NUM_THREADS=1` there by default. On Linux x86_64, `import faiss` now
  logs at INFO that it "Could not load library with AVX2 support": expected,
  the wheel has one library that picks the CPU's instructions at run time. Its
  Linux wheels need glibc 2.27 (FoldMatch's own wheels need 2.28), its macOS
  wheels macOS 14 on arm64, as before, and macOS 15 on x86_64 (was 14);
  `faiss-cpu` still publishes no sdist.
  `uv.lock` is regenerated, and now also records FoldMatch 0.10.0 and its
  `threadpoolctl` pin.
- **`download-models` also fetches the esm-codes scoring bundle.** `fm-embedding
  download-models` and `inference download-models` now download, besides ESM3
  and the aggregator, the bundle of every registered esm-codes scoring system
  (one, about 26 MB, from `rcsb/foldmatch-esm-codes` at the revision pinned in
  FoldMatch) and check the sha256 of every file. `--system NAME` (repeatable)
  limits this to the named systems; an unknown name is refused before any
  download. A cached bundle file whose sha256 differs (a truncated or
  corrupted download) is downloaded again. The files go into the Hugging Face
  cache like the models, so later runs work with `HF_HUB_OFFLINE=1` and from
  a read-only cache; nothing else is written there.
- **`download-models` downloads only.** It fetches and checks the pinned files
  (the ESM3 snapshot, whose weights it hashes in full, the aggregator weights,
  now pinned by sha256 too, and the esm-codes bundles) without building ESM3
  or the aggregator, importing torch or touching a GPU. Before, it loaded both
  models, on the GPU when one was visible, which ran out of memory on shared
  GPU login nodes; the `CUDA_VISIBLE_DEVICES=` workaround is no longer
  needed. A cached ESM3 or aggregator file whose content differs from its pin
  is downloaded again, and the command prints one line per model with the
  verified pin.
- **The `--format-output` field list** in `fm-search query sequences --help`
  and `fm-search query db --help` names the four new esm-codes fields
  (`rawrev`, `q90`, `rawadj`, `ecal`); in `query db` they are always empty.
- **Docker image.** The image is built with a regular (non-editable) install
  that must compile the kernel, runs the kernel self-test at build time and
  again in the compiler-free runtime stage, and no longer copies the source
  tree into `/app`.
- **A `.pt` or `.csv` embedding file holds one vector: residue embeddings are
  refused.** `fm-search build embeddings` and `fm-search query embedding`
  read one embedding vector per `.pt` or `.csv` file: a tensor of shape
  `[D]`, `[1, D]` or `[D, 1]`, or a CSV of one column (as `fm-embedding` and
  `inference` write chain and assembly embeddings) or of one line. A file of
  residue embeddings (one row per residue, as `fm-embedding from-structures
  residue`, `fm-embedding from-sequences residue` and `inference
  residue-embedding` write them), or any other table, now stops the command
  with an error that names the file and its shape. Such a file was averaged
  over its rows without a message, and the mean indexed or queried as the
  chain's embedding, which it is not: on the test chains its cosine to the
  chain embedding is -0.03 to 0.01, and the means of any two chains, related
  or not, score 0.86 to 0.97. Compute chain embeddings with `fm-embedding
  from-structures chain` or `fm-embedding from-sequences chain`, or from
  residue files `NAME.CHAIN.pt` or `NAME.CHAIN.csv` with `inference
  chain-embedding --src-file LIST --res-embedding-location DIR
  --res-embedding-format pt|csv --output-folder OUT`, `LIST` holding one line
  `NAME,,CHAIN` per file. **Rebuild databases built from residue
  embeddings**: the mean has the width of the residue embeddings, which for
  FoldMatch's ESM3 ones is the dimension of its chain embeddings (1536), so
  `fm-search stats` cannot tell such a database apart, but building it again
  from the same folder now stops with this error, which identifies it.
  Results of such databases, and of residue embeddings used as queries, are
  meaningless. A `[D, 1]` tensor is now read as its `D` values; it was read
  as their mean, one value. A NaN or infinite value is now refused too (such
  an embedding was never found, and as a query it found nothing), and so are
  a file that cannot be read or holds no values, a `.pt` that does not hold a
  dense tensor, and a CSV that is not numbers (its error named no file and
  could quote a whole line), each with the file's name.
- **BREAKING — residue embeddings in Parquet keep their shape.** With
  `--output-format parquet`, `fm-embedding from-structures residue`,
  `fm-embedding from-sequences residue` and `inference residue-embedding`
  write one row per chain whose `embedding` holds one list of `D` values per
  residue (ESM3's BOS and EOS rows included, as before): its type is
  `list<fixed_size_list<float32, D>>`, so the file stores `D`. They wrote each
  chain's residue table flattened into one row of `list<float32>`, which
  stores no shape. The Python readers `ResidueEmbeddingFromParquet` and
  `ResidueAssemblyEmbeddingFromParquet`, and `chain_inference.predict`, lose
  their `embedding_dim` argument, so a call that passes it now fails (for
  `chain_inference.predict`, whatever its `src_from`), and the arguments of
  `ResidueAssemblyEmbeddingFromParquet` after `parquet_path`, and
  `return_predictions` of `chain_inference.predict`, are now keyword-only, so
  that an old positional call fails too. The readers take `D` from the file,
  read only the new layout and refuse a flat file, or one that cannot be read,
  naming it. They read one file, or a list of files
  (`ResidueEmbeddingFromParquet` only), such as the shards of a multi-device
  run: `sorted(Path(OUT).glob("*.parquet"))`. A folder, which they read
  before, is refused. `fm-search build embeddings` and `fm-search query
  embedding` refuse the new files as residue embeddings, whatever their row
  lengths. The files are written in row groups of about 256 MB, so a residue
  run no longer holds up to 16,384 chains in memory. `ParquetBatchWriter`
  writes the new layout with `residue_embeddings=True` (not with a residue
  output); without it, it now refuses a tensor with more than one axis longer
  than 1, and the chain, assembly and sequence embeddings and the residue-code
  shards it writes are unchanged byte for byte. Recompute the residue Parquet
  files of earlier versions, or convert one with this function (pyarrow only),
  giving the number of values per residue (1536 for FoldMatch's ESM3), as in
  `nest("inference-0.parquet", "inference-0-nested.parquet", 1536)`:

  ```python
  import pyarrow as pa
  import pyarrow.parquet as pq

  def nest(src, dst, d):
      table = pq.read_table(src)
      chunks = []
      for flat in table.column("embedding").chunks:
          offsets = flat.offsets.to_numpy() - flat.offsets[0].as_py()
          if (offsets % d).any():
              raise ValueError(f"{src}: a row is not a multiple of {d} values")
          values = flat.flatten().cast(pa.float32())
          offsets = pa.array(offsets // d, pa.int32())  # in residues
          residues = pa.FixedSizeListArray.from_arrays(values, d)
          chunks.append(pa.ListArray.from_arrays(offsets, residues))
      kind = pa.list_(pa.list_(pa.float32(), d))
      nested = pa.chunked_array(chunks, type=kind)
      i = table.column_names.index("embedding")
      pq.write_table(table.set_column(i, "embedding", nested), dst)
  ```
- **BREAKING — `--min-res-n` only where it selects chains.** `inference
  residue-embedding`, `inference structure-embedding` and `inference
  chain-embedding` took `--min-res-n`, whose help said that it keeps the
  chains of a structure with at least that many residues, but each row of
  their chain list names one chain, embedded as listed, so it did nothing.
  They no longer take it: a command line that passes it stops with `No such
  option` (exit status 2); leave it out. `inference complete-embedding`
  keeps it, with the help of `inference assembly-embedding` ("Consider only
  assembly chains with at least <min_res_n> residues."), and passes it to
  its assembly step only, where it selects the chains of each assembly. In
  the library, `esm_inference.predict` and `structure_inference.predict`
  given chains (`src_from=SrcProteinFrom.chain`, their default), and
  `chain_inference.predict` given residue embedding files (`src_from` file,
  its default) or Parquet, or an `inference_set`, now refuse a `min_res_n`
  other than 0 (`RefusalError`) before anything is read: `min_res_n` selects
  the protein chains of structures read whole (`src_from` structure). Leave
  it at 0 in these calls, or list only the chains to embed. Their signatures
  are unchanged.
- **BREAKING — one chain list, one name per row.** The chain lists of
  `inference residue-embedding`, `structure-embedding`, `chain-embedding` and
  `complete-embedding` (`--src-file`, `--src-chain-file`), and the file or
  stream of the library's `EsmProtFromChain`, are read one way: CSV without a
  header (a quoted field read as CSV reads it), of structure name, structure
  file or URL, chain ID and embedding name. The embedding name now defaults
  to `<structure name>.<chain ID>` when the 4th column is missing or empty:
  for such a row, `residue-embedding` stopped with torch's `invalid file
  name: .../.pt` (with `--output-format csv`, it wrote a hidden `.csv` that
  the next such row replaced; with `parquet` or `json`, an empty id), and
  `structure-embedding` wrote an empty id. In the stream of
  `EsmProtFromChain`, a row of fewer than four elements, which pandas refused
  unless another row had four (its missing elements then read as `nan`), is
  now read like a short line of a file, and a `None` name, read as `nan`,
  gets the default too. `chain-embedding` read the residue embedding
  `<structure name>.<chain ID>` from `--res-embedding-location` and wrote the
  chain embedding under that name, whatever the 4th column said, so it could
  not find what `residue-embedding` wrote under another name, and it skipped
  lines of one or two fields without a word. It now reads `<embedding
  name>.<res-embedding-format>`, writes under the embedding name and does not
  read the structure file column; a line of one or two fields gets an empty
  chain ID; and a missing residue file is reported with its path and the
  row's embedding name. Its old list reader,
  `adapt_csv_to_embedding_chain_stream` in `foldmatch.utils.data`, is
  removed. Lists that name each row `<structure name>.<chain ID>`, and the
  `NAME,,CHAIN` lists of residue files above, give the same files as before,
  except that: (1) a space, a tab or other whitespace at a line's start or
  end is part of a field (`chain-embedding` stripped each line; `x,,A ` now
  names `x.A `; and `complete-embedding`, which gave ` x,x.cif,A,x.A` the
  files of `x,x.cif,A,x.A`, refuses it, as its structure name is ` x`: remove
  the whitespace); (2) a quoted field, or a byte-order mark at the start of
  the file, is read as CSV (`chain-embedding` kept the quotes or the mark in
  the names, and stopped on the missing file; the new reading works); (3) a
  row of more than 4 fields is refused (`RefusalError`, naming the file or
  the stream and the row) by the four commands, before any model is loaded,
  and by `EsmProtFromChain`: `chain-embedding` ignored the fields after the
  3rd, and `residue-embedding`, `structure-embedding` and `EsmProtFromChain`
  misread them, or stopped on a bare pandas error (but read right a list
  whose every row started with an index column, as pandas'
  `to_csv(header=False)` writes it); remove the extra fields (a comma after
  the embedding name makes a 5th; write such a list with
  `to_csv(header=False, index=False)`); (4) a list whose file name
  ends in `.gz`, `.bz2`, `.zip`, `.xz`, `.zst` or `.tar` (letter case
  ignored) is read as compressed, as `residue-embedding` and
  `structure-embedding` read it (`chain-embedding` read it as plain text):
  rename a plain-text list so named. Any other pandas `ParserError` (an
  unclosed quote, say) is refused as in (3), with pandas' message.
  `complete-embedding`, whose assembly step reads residue embeddings as
  `<structure name>.<chain ID>`, as `inference assembly-embedding` does, now
  refuses a chain list with other embedding names before any model is loaded,
  naming up to 5 rows (it failed, or ran on the residue embeddings found
  under `<structure name>.<chain ID>`: the row's own, as in (1), an earlier
  run's, or another row's, as when two rows swap names): name them
  `<structure name>.<chain ID>`, or leave their 4th column out. The help of
  `--src-file` and `--src-chain-file` describes the columns and the names.
- **BREAKING — an assembly list row of more than 4 fields is refused.** The
  assembly lists of `inference assembly-embedding` (`--src-file`) and
  `inference complete-embedding` (`--src-assembly-file`), and the file or
  stream of the library's `ResidueAssemblyEmbeddingFromTensorFile` and
  `ResidueAssemblyEmbeddingFromParquet`, hold 4 fields per row: structure
  name, structure file or URL, assembly ID and embedding name. A row of more
  is now refused (`RefusalError`, naming the file or the stream and the row),
  by both commands before any model is loaded (by `complete-embedding`, for
  an assembly list in a regular file), as a chain list row of more than 4
  fields is (above): remove the extra fields (a comma after the embedding
  name makes a 5th). Before, pandas read the leading fields of a first such
  row as the index, which shifted the columns of every row: a trailing comma
  or a 5th field ended in a misleading error, such as `Structure file source
  is neither a recognized URL nor file: '1'` (the assembly ID read as the
  file) or the refusal of a structure name given to two files. A list whose
  every row started with one or more extra fields, such as the index column
  that pandas' `to_csv` writes unless `index=False`, worked (pandas took them
  as the index, so the columns lined up) and is now refused: write it without
  them (`to_csv(header=False, index=False)`). A longer later row stopped with
  a bare pandas `ParserError` that named no file, and a stream row of 5
  elements with pandas' `ValueError`. Any other pandas `ParserError` (an
  unclosed quote, say) is refused the same way, with pandas' message. Lists
  of at most 4 fields per row are read as before. `complete-embedding` now
  reads its assembly list before its residue step, so such a list, or one
  that gives one structure name to two files, is refused before the ESM3
  step instead of after its chain step, which had written the residue and
  chain embeddings. A list given as a pipe (a named pipe, or `<(...)` on
  macOS), or on macOS as `/dev/stdin` or `/dev/fd/N` (even of a regular
  file), which can be read once only, or at any other path under `/dev` (a
  file in `/dev/shm`, say), is read once, into memory, and its text given to
  the assembly step. The help
  of `--src-file` and `--src-assembly-file` describes the columns.
- **BREAKING — a structure list or residue file list row of too many fields
  is refused.** A structure list holds 3 fields per row (structure name,
  structure file or URL, embedding name): it is the file or stream of the
  library's `EsmProtFromStructure`, `EsmAssemblyFromStructure`,
  `ResidueEmbeddingFromStructure` and
  `ResidueAssemblyDatasetFromStructure`. A residue file list holds 2 (residue
  embedding file, embedding name): it is the file or stream of
  `ResidueEmbeddingFromTensorFile`. These lists are given in a file through
  the library only, to `predict` of `esm_inference`, `structure_inference`,
  `chain_inference`, `assembly_inferece`, `chain_complete_inference` and
  `assembly_complete_inference`. The commands that use these readers
  (`fm-embedding from-structures`, `fm-search build structures`,
  `inference chain-embedding` and `complete-embedding`) give them streams
  they build themselves, of the right length, and are unaffected. A row of
  more fields is now refused (`RefusalError`, naming the file or the stream
  and the row), before any model is loaded, as a chain or assembly list row
  is (above): remove the extra fields (a comma after the embedding name makes
  a 4th in a structure list, a 3rd in a residue file list). Before, pandas
  read the leading fields of a first such row as the index, which shifted the
  columns of every row (after a trailing comma, the embedding name was read
  as the file). A list whose every row started with one or more extra fields,
  such as the index column that pandas' `to_csv` writes unless `index=False`,
  worked (pandas took them as the index, so the columns lined up) and is now
  refused: write it without them (`to_csv(header=False, index=False)`). A
  longer later row stopped with a bare pandas `ParserError` that named no
  file, and a longer stream row with pandas' `ValueError`. Any other pandas
  `ParserError` (an unclosed quote, say) is refused the same way, with
  pandas' message. A residue file list in a file is now read as strings, as
  its stream and every other list are: otherwise pandas 3 reads an index
  column `0, 1, 2` like no index at all, and the refusal would miss it. So
  the names of a list whose names all look like numbers, or all like booleans
  (any of them may be empty), which pandas read as such, keep their spelling:
  `007` and `1.50` give `007.csv` and `1.50.csv` (or `.pt`) where they gave
  `7.0.csv` and `1.5.csv`, `TRUE` gives `TRUE.csv` where it gave `True.csv`,
  and `1` next to an empty name gives `1.csv` where it gave `1.0.csv`; `1`
  and `2` give `1.csv` and `2.csv`, as before. A space around a number, which
  pandas dropped, now stays in the name (`a.pt, 1` gives ` 1.csv`). In JSON
  output their ids are strings (`"007"`, `"1"`, `"TRUE"`) where they were
  numbers or booleans (`7.0`, `1`, `true`), and Parquet output, which stopped
  on them with pyarrow's `ArrowTypeError` and wrote nothing, now holds them
  as written. An empty name or `NA` stays NaN, as before: `nan.csv`, `null`
  in JSON, and that `ArrowTypeError` in Parquet. Lists of at most that many
  fields per row are otherwise read as before.

- **BREAKING — `inference chain-embedding` takes no `--structure-format`.** It
  reads residue embeddings and no structure file, so the option did nothing. A
  command line that passes it now stops with `No such option` (exit status 2);
  leave it out. `inference complete-embedding` keeps the option, for its
  residue and assembly steps, which read structures. In Python,
  `foldmatch.cli.inference.chain_embedding` no longer takes `structure_format`
  (`TypeError`); `chain_inference.predict` keeps it, for `src_from` structure.
- **BREAKING — `inference complete-embedding` names its assembly file
  `assembly-inference` by default.** `--output-assembly-name` defaulted to
  `chain-inference`, the default of `--output-chain-name`, so that with
  `--output-format parquet` or `json` and one folder for
  `--output-chain-path` and `--output-assembly-path`, the assembly file
  replaced the chain file. Both are now kept. In any folder, the default
  assembly file is now `assembly-inference-<rank>.parquet` or `.json.gz`: read
  it under that name. Output in `csv` or `pt` does not use the name.
- **BREAKING — every row of a list has an embedding name of its own.** The
  chain lists, assembly lists, structure lists and residue file lists of
  `inference` and of the library (`read_chain_list`, `read_assembly_list`,
  `read_structure_list`, `read_residue_file_list` and the readers built on
  them) read `NA`, `nan`, `null` and pandas' other NA words as text, and a
  missing or empty field as `''`, as chain lists already did; and a missing or
  empty embedding name is a default, as in chain lists
  (`<structure name>.<chain ID>`): `<structure name>-<assembly ID>` in an
  assembly list, the structure name in a structure list, the residue file's
  name without its extension in a residue file list (`x` for `x.pt`). Before,
  such a name was NaN, which gave the file `nan.csv` (every unnamed row of an
  assembly list into that one file), the id `nan` in JSON, an
  `ArrowTypeError` in Parquet, or, in a structure list, hidden files `.A.csv`
  shared by every unnamed structure. A name given to more than one row is now
  refused (`RefusalError`, naming the names and their rows), in every output
  format and before any model is built: with `csv` or `pt` each row replaced
  the one before, and in Parquet and JSON the rows could not be told apart
  (the assembly readers keep one). `read_structure_list` no longer takes
  `keep_default_na`. A list that relied on NaN names, or repeated a name, must
  give each row its own name.
- **BREAKING — an `inference` run refuses outputs that would replace each
  other or its inputs, before any model is built** (`RefusalError`, exit
  status 1). With `--output-format csv` or `pt`, an embedding name is a file
  name: one that is empty, `.` or `..`, holds `/` or NUL, or makes a file
  name over 255 bytes is refused (`../x` wrote outside the output folder), and
  so are two names that the output folder takes for one file (`A` and `a`,
  or `straße` and `strasse`, on macOS's case-insensitive file system; a
  case-sensitive folder keeps both), the names of a structure list's rows
  (`<name>.<chain ID>`) included. A folder that cannot be written is probed
  on the names it holds.
  `--output-name`, `--output-chain-name` and `--output-assembly-name` follow
  the same rules in every format (`<name>-<rank>.parquet`, a 6-digit rank
  reserved). No output may be an input of its run: the list file, a structure
  file of the list, or a residue embedding the run reads.
  `chain-embedding` refuses an `--output-folder` that is
  `--res-embedding-location` when `--output-format` is
  `--res-embedding-format` (each chain embedding replaced the residue
  embedding it was computed from); `assembly-embedding` refuses, in that same
  case, an assembly name `<structure name>.<anything>`, which can be a residue
  embedding's name (`1acb-1` is fine); `chain_inference.predict` refuses a
  Parquet input in `out_folder` named like its Parquet output. Folders, and
  inputs and output files joined by a link, are compared as files: a
  symbolic link to the folder is the folder, and a residue embedding linked
  (symbolic or hard link) from another folder to an output's file, or an
  output's file linked to it, is that file.
  `complete-embedding` checks all three steps before its residue step, and
  refuses two steps that would write one file: the residue and chain
  embeddings in one folder with `--output-format pt` (the chain step replaced
  its own input and the assembly step failed), or one name for
  `--output-chain-name` and `--output-assembly-name` with Parquet or JSON in
  one folder; and an output of any step over either list or a structure file
  of either. An assembly list that can be read once (a pipe, `/dev/fd/N`) is
  read once, before the residue step, and checked as one in a regular file is
  (before, it was not checked against the other steps). Files of earlier runs
  are not checked: a rerun into the same folders replaces its own earlier
  files, as before.
- **BREAKING — `fm-embedding from-sequences` refuses FASTA ids that conflict
  in its files, before ESM3.** A record id (the first word of a header)
  repeated among the records kept (`--min-res-n`) is refused in every format,
  as the residue-code pass of `fm-search build sequences --residue-codes`
  refuses it: in `csv` and `pt` the last record replaced the others, in
  Parquet and JSON two rows had one id. With `csv` or `pt`, an id that cannot
  name a file (`../x` wrote outside the output folder, `Q9/1-100` stopped the
  run with a traceback), ids that the output folder takes for one file (`abc`
  and `ABC` on macOS), and a `--fasta-file` among the output files are
  refused too; Parquet and JSON keep any id. `--output-name` follows the file
  name rules in every `fm-embedding` command. `fm-search` keeps accepting a
  repeated query id under BLOSUM62, with its warning.
- **BREAKING — a csv or pt writer refuses to write one file twice in a run.**
  `CsvBatchWriter` and `TensorBatchWriter` (`fm-embedding`, `inference` and
  the library with `csv` or `pt` output) keep the files they have written in
  the run, compared as the output folder compares names, and stop the run
  with a `RefusalError` naming the file at a second write of one: the first
  file is kept, the second item is not written. It catches what is known only
  while structures are read whole, such as chains `A` and `a` of one structure
  on macOS's case-insensitive file system (one of them was lost), and two
  structures whose `<name>.<chain ID>` coincide. The check is per process, so
  two ranks that write one file are not caught; it also refuses a name that
  cannot be a file name there.
- **BREAKING — `fm-search` refuses an `--output-file` that is one of its
  inputs, before any work.** `query structure`, `query embedding`, `query
  sequences`, `query db`, `cluster` and `similarity-graph` refuse
  (`RefusalError`, exit status 1) an output file that is a file of a
  database they read (`<db path>.index`, `.metadata`, `.invlists`,
  `.sequences` or `.rescodes.*`), the query FASTA or structure file, or a
  query embedding file that `query embedding` reads. Compared as files: a
  symbolic link to such a file, or on macOS another case of its name, is
  refused too. An output file written by an earlier command is not an input,
  even one named `<db path>.hits.tsv` beside the database, and is replaced as
  before.
- **BREAKING — `fm-search query embedding` refuses query embeddings that
  share an id**, before the database is loaded, naming the ids and their
  files: two rows of one id in a Parquet file, one id in two Parquet files,
  or a Parquet id that is also a `.pt` or `.csv` file's name. The results are
  kept by query id, so all but one of them disappeared from the output. Give
  each embedding its own id, or query the files apart (`--file-extension`).
- **`click` pinned at 8.3.1** (Typer's dependency, as in `uv.lock`): click
  8.5 words its usage errors differently. The tests no longer depend on
  that wording.

### Fixed

- **`ivf_pq` searches of several queries at once could silently return wrong
  hits.** With `faiss-cpu` 1.14.2 to 1.15.1, a FAISS call with 2 or more queries
  on an `ivf_pq` database of `--ivf-nlist` 10000 or more searched only the first
  `nlist // T` coarse cells for the queries in a slice of fewer than T queries,
  where T is the number of FAISS threads and `nlist >= 1024 * T`
  (facebookresearch/faiss#5824). With the default `--ivf-nlist` 16384 that means
  2 to 16 threads and fewer than T\*T queries per FAISS call: `query sequences`
  makes one call per query shard (one shard per rank), and `query db` one per
  4096 queries, so its last call is usually short. No error was raised.
  FoldMatch now sets FAISS's `parallel_mode` 3 on these databases, which gives
  the correct result at every thread count, and no rebuild is needed. Results in
  that range should be run again. A single-query call, an `nlist` under 10000 or
  under 1024 times the thread count (so 17 or more threads at the default
  16384), and `flat` or `hnsw` databases were not affected. The defect is likely
  solved in the next FAISS release: the upstream fix
  (facebookresearch/faiss#5824) was merged on 2026-10-31, but it is not in
  1.15.1, the latest release and FoldMatch's pin. When the `faiss-cpu` pin moves
  to a release that has it, this workaround is to be re-examined.
- **`fm-search cluster` and `fm-search similarity-graph` run on `ivf_pq`
  databases.** They failed on every `ivf_pq` database, at the first chain, with
  FAISS's `direct map not initialized`. The chains' embeddings are now read with
  `reconstruct_n`, which needs no direct map. On `ivf_pq` a score is the inner
  product of the chain's normalised decoded embedding with each stored PQ code,
  as in `query db`: an estimate of the cosine, so two identical chains score the
  norm of their code, close to but not exactly 1 (0.84 to 1.03 on a 30M-chain
  database, 98% of chains between 0.94 and 1.01).
- **Assembly embeddings of entries with more than one assembly.** Structures
  were cached under the entry name alone, so assemblies of an entry read one
  after another all got the first one's chains. `fm-search build structures
  --granularity assembly` and `fm-embedding from-structures assembly` gave
  every assembly of an entry the chains of its first; `inference
  assembly-embedding` and `inference complete-embedding` did the same for
  assemblies of one entry read in a row by one process (input rows are sorted
  by entry). `fm-search query structure --granularity assembly` read the
  requested assembly, so such queries were compared with wrong database
  vectors. The cache now keys on the assembly too, and each dataset has its
  own. An assembly with no protein chain long enough (`--min-res`,
  `--min-res-n`) is now skipped with a warning by the first two commands
  (before, it got the first assembly's chains, and a first assembly without
  one stopped the build); the `inference` commands refuse it when their input
  lists it (`No chains found for ...`), as they did for a first assembly.
  Given a URL, the assembly inference of the library
  (`foldmatch.inference.assembly_complete_inference`) read the download to its
  end while listing its assemblies, then failed on every entry; it now reads
  it from its start. **Rebuild assembly databases, and recompute assembly
  embeddings, of entries with more than one assembly.**
- **Assembly embeddings of assemblies with copies of a chain.** The copies of
  a chain that an assembly's operators make keep the chain's ID, and
  `fm-search build structures --granularity assembly` and `fm-embedding
  from-structures assembly`, with the assembly inference of the library
  (`foldmatch.inference.assembly_complete_inference`), read each protein
  chain of an assembly by its ID, from the first stretch of atoms with that
  ID: in mmCIF, BinaryCIF and PDB files alike, every copy of a chain was
  embedded with the first copy's coordinates. Each copy is now read from its
  own atoms, as `fm-search query structure --granularity assembly` already
  read it. ESM reads each chain as PDB text, which cannot hold a coordinate
  of -1000 Å or less, or of 10000 Å or more: a copy with one, embedded before
  with its first copy's coordinates, now stops the first two commands and the
  library (`Error while creating ESMProtein from structure chain ...`), as it
  already stopped the query (none of the 1,341 assemblies with copies
  checked, in 1,083 entries, has one). In mmCIF and BinaryCIF files laid out
  as the PDB archive's are (each ligand with an asym ID of its own, each
  chain's records in one block, with residue numbers that never decrease),
  the number and order of the chains are unchanged, and the first copy of
  each chain is read as before, bit for bit. In PDB files, which name chains
  by their author IDs, and in any other mmCIF or BinaryCIF file (one whose
  asym IDs are author chains, ligands included, as biotite writes from a PDB
  structure, say), one ID can cover several pieces of a chain: how such a
  chain is now read is in the next entry. `inference assembly-embedding` and
  `inference complete-embedding`, which repeat a chain's stored residue
  embeddings for each of its copies, and the chain-level commands are
  unaffected. ESM3 embeds each chain on its own, and a copy differs from the
  chain it copies only by a rigid motion and by the rounding of its
  coordinates to 0.001 Å (after the motion, each atom within 0.0015 Å of its
  first copy's, on 3,720 copies in 346 assemblies of 241 entries), so its
  embeddings stay close to its first copy's, which it was given before: on 10
  assemblies with copies, from C2 dimers to a 60-copy capsid, 30 of the
  copies' 17,875 structure tokens changed, and the assembly embeddings kept a
  cosine of at least 0.99987 to the old ones (at least 0.99999999 for 8 of
  them), no value moving by more than 0.31% of the vector's norm. Rebuilding
  assembly databases, or recomputing assembly embeddings, for the copies is
  therefore optional (for chains that one ID splits, see the next entry).
- **Chain and assembly embeddings of chains that one chain ID splits.** In
  PDB files, which name chains by their author IDs and numbers, and in mmCIF
  and BinaryCIF files not laid out as the archive's, one chain ID can cover
  several pieces of a chain: where its residue numbers decrease (a tag
  numbered 998-999 before residue 1, an insert numbered from 1001) and where
  records of other chains lie between its records (its free amino-acid
  ligands, HETATM groups listed after every chain, say). `fm-search build
  structures --granularity chain`, `fm-embedding from-structures residue` and
  `fm-embedding from-structures chain`, with the library's
  `chain_complete_inference`, `esm_inference` and `structure_inference` given
  structures (`foldmatch.inference`), listed such a chain once for each piece
  long enough and embedded, each time, the first piece of the atoms with its
  ID, in which blocks that only other chains separate run together, with the
  chain's free amino-acid ligands listed later: a database could hold the
  chain's id more than once, and only one piece of the chain, or all of it
  with its free amino acids appended. `inference residue-embedding`,
  `inference structure-embedding` and `inference complete-embedding`, with
  `esm_inference` and `structure_inference` given chains, embedded that first
  piece too; `fm-search query structure --granularity chain`
  (`FoldMatch.residue_embedding_by_chain`), with or without `--chain-id`,
  embedded every piece of at least `--min-res` amino acids and kept the last
  one, the others embedded for nothing; `fm-search query structure
  --granularity assembly` (`residue_embedding_by_assembly`), and since the
  fix above the assembly builds, embedded the pieces of each copy apart;
  `FoldMatch.residue_embedding` and `structure_embedding` embedded the pieces
  apart; and the datasets of stored residue embeddings (`inference
  assembly-embedding` and `inference complete-embedding`, and the library's
  `chain_inference` given structures, `assembly_inferece` and
  `ResidueAssemblyEmbeddingFromParquet`) took the chain's stored file once
  for each piece. Every path now reads a protein chain the same way: the
  pieces with its ID (in an assembly, of one copy), their amino-acid atoms
  joined in file order into one protein, embedded in one pass, leaving out
  the pieces whose amino acids are all HETATM records when it has amino acids
  in ATOM records (a chain made only of HETATM amino acids, a peptide of
  modified residues, say, keeps them all; HETATM groups within a piece of the
  chain, right after its records with rising numbers, stay in it, as before).
  It is a chain if its polymer amino-acid residues, counted piece by piece as
  before, reach `--min-res-n` (`--min-res` for `fm-search`) together, so a
  chain whose pieces are each shorter is now kept. Each chain is listed once
  (in an assembly, once per copy): the database and the query embed the same
  residues, each chain once (with `--chain-id`, that chain once), and the
  datasets of stored residue embeddings take each chain's file once, as the
  build writes it. A chain ID with no protein chain (water, or a lone free
  amino acid with an asym ID of its own) is refused by the `inference`
  commands above with an `OSError` that names the structure (the input's
  first column), the chain and the file (`No protein chain found for ...`); a
  lone amino acid was embedded before as a protein of one residue. In an
  assembly of a PDB file, each copy of a chain is a chain of its own: biotite
  numbers the copies made by each REMARK 350 list from 0, so FoldMatch now
  numbers them itself as biotite builds them, and the two copies of a chain
  in two lists no longer run together where its numbering rises from its last
  residue to its first (a tag numbered 998-999 before residue 1, say). In
  mmCIF and BinaryCIF files laid out as the archive's, every protein chain is
  one piece: the chains listed and their residues are unchanged, bit for bit,
  for every build; the query's threshold now counts polymer amino-acid
  residues, as the build does, instead of every amino acid, which changes
  only chains near `--min-res` and, at `--min-res` 0 or 1, free amino acids
  with an asym ID of their own, no longer embedded as chains.
  `FoldMatch.residue_embedding` and `structure_embedding` now read each chain
  as the other paths do: HETATM residues within a chain (selenomethionine,
  say), which ESM's PDB reader left out, are read, as X; a chain ID of two
  characters is accepted; each chain is embedded in one pass, with BOS and
  EOS rows at its ends only; and when no chain qualifies they raise `No
  protein chain ... found in the structure`, and
  `residue_embedding_by_assembly` returns an empty dict, as
  `residue_embedding_by_chain` does (so `fm-search query structure
  --granularity assembly` refuses the assembly with its own message), instead
  of torch's error. In any file, archive mmCIF included, the results of
  `residue_embedding` and `structure_embedding` for chains with HETATM
  residues therefore change, and now agree with the database: recompute them.
  `get_structure_from_src` and `StructureProvider.get_structure`
  (`foldmatch.utils`) no longer take a `chain_id`: a selection by chain ID
  joins the pieces that other chains separate; their `assembly_id`, which
  took its place, is now keyword-only, so that an old positional call fails
  too. In the database and the query, a chain that one ID does not split is
  embedded as before (on 420 archive entries, every build and the query at
  `--min-res` 10 gave the same chains and residues, bit for bit). On PDB
  files written from 206 of them, every path now reads each of the 546 chains
  that one ID splits once, as its archive mmCIF chain, bit for bit (before,
  the database had 13 of them right and listed 23 more than once at
  `--min-res` 10, 49 at 0, and the query kept the last piece of 26 at 10, and
  a wrong piece of every one at 0), and in 180 of their 206 assemblies each
  copy as in the mmCIF assembly, residue for residue (164 before; in the 26
  others, a chain keeps the free amino acids that the assembly leaves right
  after it, as before, while its stored file, which `inference
  assembly-embedding` and `inference complete-embedding` give each copy, now
  lacks them). With ESM3, the database vector of such a chain now equals the
  mmCIF chain's, bit for bit, and scores 1.0000 against the query vector of
  the same chain (13 chains of 8 entries; before, 0.19 to 0.83 for 9 chains
  cut where their numbering drops, and 0.999 for 2 with free amino acids
  appended). **Rebuild chain and assembly databases, and recompute chain,
  assembly and residue embeddings, made from PDB files, or from mmCIF and
  BinaryCIF files not laid out as the archive's, with chains that one ID
  splits**; a database built from them may hold a chain's id more than once.
- **`max_res` counts the residues of the chains a call embeds, as `min_res`
  counts them.** `FoldMatch.residue_embedding_by_chain` and
  `residue_embedding_by_assembly` (`fm-search query structure --max-res`,
  `--granularity chain` and `assembly`) counted every amino-acid residue of
  the structure or assembly, with its free amino acids, its chains under
  `min_res` and the pieces that a chain leaves out, even with `--chain-id`,
  so a chain within the limit was refused in a structure above it;
  `residue_embedding` and `structure_embedding` counted the same, or the
  atoms with the chain ID, their free amino acids included. Each now counts
  the protein chains it is about to embed, as `min_res` counts them (polymer
  amino-acid residues, piece by piece, summed over the pieces kept), all of
  them together: those with `chain_id` (in an assembly, one per copy), else
  every protein chain of the structure or assembly. Over `max_res`, the call
  raises `ValueError` before any ESM3 pass, with the count, the limit and
  what was counted. With no chain to embed, it gives what it gives without
  `max_res` (`residue_embedding` and `structure_embedding` their
  `ValueError`, the other two `{}`, and `fm-search query structure` its error
  that no chain qualifies), where the old count could refuse it as too long.
  Structures and chains refused before may now be embedded. The `--max-res`
  help says what is counted.
- **Chain and assembly embeddings saved as CSV.** `fm-embedding` and
  `inference` write a chain or assembly embedding to CSV (their default
  `--output-format`) as one column, one value per line. `fm-search build
  embeddings` and `fm-search query embedding` read a CSV of several rows as
  residue embeddings and averaged its rows, so each vector became one number:
  a database built from such files had dimension 1 (every score was +1 or -1),
  and a query with them failed. A one-column CSV is now read as one vector
  (and residue embeddings are refused: see *Changed*). **Rebuild
  databases built from CSV chain or assembly embeddings**: `fm-search stats`
  shows them as `Dimension: 1`, and the `fm-search query embedding`,
  `query db`, `cluster` and `similarity-graph` results made with them are
  meaningless (every score is 1 or -1).
- **Parquet embedding files, embedding dimensions and repeated ids.**
  `fm-search build embeddings` and `fm-search query embedding` read one
  embedding vector per row of a Parquet file's `embedding` column, a list of
  floating-point values, and every row of a file must hold as many values as
  its first. A file of residue embeddings, each chain's residue table
  flattened into one row as FoldMatch wrote them, was cut into equal slices
  that mixed chains (without a message when the values divided evenly) or
  stopped on a numpy error that named no file. It is now refused at any
  `--load-batch-size`, naming the file: compute chain embeddings with
  `fm-embedding from-structures chain` or `fm-embedding from-sequences chain`.
  A row with no embedding, whose batch was sliced the same way, a row with a
  NaN or infinite value (never found, and as a query it found nothing) and an
  `embedding` column of another type (a list of integers too, read before as
  floats) are refused, naming the row or the type. An unreadable Parquet file
  (empty, cut short by an interrupted run, or corrupted) and a file without
  the `id` or `embedding` column are now refused, naming the file; they
  stopped with pyarrow's message, which named no file, or with a traceback.
  The embeddings read must have one dimension: files of two dimensions
  stopped a build with a numpy error that named no file (or a FAISS error
  with `--index-type ivf_pq`), and query embeddings of another dimension than
  the database's stopped `fm-search query embedding` with an empty FAISS
  `AssertionError`. Both are now refused as they are read, before FAISS,
  naming the files (a Parquet file with its row) and the dimensions. A `.pt`
  and a `.csv` file of one name in one folder (left, for example, by a
  residue run and a chain run that wrote to one folder) were read as two
  embeddings of one id; they are now refused, and `--file-extension .pt` or
  `--file-extension .csv` reads one kind. A flat row stores no shape, so residue
  embeddings whose rows all have one length (a single chain, or chains of one
  length) still build a database, whose dimension is that length, but are
  refused as queries. **Rebuild databases built from Parquet residue
  embeddings** (`fm-search stats` shows a dimension other than that of the
  chain embeddings, such as 236544) **or from a folder that held a `.pt` and
  a `.csv` of one id.**
- **A structure name that names two files or URLs is refused.** The commands
  that read structures read a structure once for all the input rows that name
  it (one per chain or assembly), from a file or a download alike, so rows
  that gave one name to two files got the first file's structure for both.
  Such an input now stops with an error that names the files when the command
  reads its input list. A structure folder that holds one entry in two
  formats or compressions (`1acb.cif` and `1acb.cif.gz` both take the name
  `1acb`): keep one copy, or choose one with `--structure-file-extension`
  (`fm-embedding`) or `--file-extension` (`fm-search build structures`). An
  `inference` input that gives one name to several files, such as models of
  one target: give each its own name. One file under two spellings (a
  relative path, a link, a case variant on a case-insensitive volume) is one
  file. **Recompute embeddings, and rebuild databases, made from inputs that
  gave one name to more than one file or URL.**
- **`--log-level warn` sets up logging.** It set up none in every command of
  `fm-search`, `fm-embedding` and `inference` (the option's value is `warn`,
  the set-up looked for `warning`), so a warning printed in Python's default
  format (`WARNING:root:...`, `WARNING:foldmatch.<module>:...` or the bare
  message). It now prints in the format of `--log-level debug`
  (`> time - [proc-N] - WARNING - file:line - message`), at WARNING level. As
  at `debug`, Lightning's own INFO lines (`GPU available: ...`) still show;
  only `info` hides them.
- **`fm-search build structures --granularity assembly` now honours `--min-res`
  and `--batch-size`.** Both were dropped for assembly builds, so every chain
  went into the assembly embedding, while `fm-search query structure
  --granularity assembly` skips chains shorter than `--min-res`; database and
  query embeddings were computed over different chains. Assembly databases
  built with the default `--min-res 10` now leave out chains shorter than 10
  residues, so rebuild existing ones to match queries.
- **Multi-GPU runs without SLURM lost the embeddings of every rank but rank 0.**
  Each process drew its own shard-name prefix, so rank 0 built the database, or
  ran the query, from its own shard only and silently dropped the others. All
  ranks now share one run id (see *Changed*). Rebuild databases that were built
  outside SLURM on more than one device (`--devices` greater than 1, or the
  default `--devices auto` on a machine with several GPUs).
- **Apple Silicon GPU (MPS).** On Apple Silicon, where MPS is the default
  accelerator, embedding failed in the chain aggregator with
  `NotImplementedError: aten::_nested_tensor_from_mask_left_aligned`. The
  `PYTORCH_ENABLE_MPS_FALLBACK=1` workaround made it run, but gave wrong chain
  embeddings for chains padded within a batch, that is with `--batch-size`
  greater than 1. **Rebuild databases and redo embeddings computed on MPS with
  `PYTORCH_ENABLE_MPS_FALLBACK=1` and `--batch-size` greater than 1.** FASTA
  input now runs on MPS without the fallback flag and agrees with CPU to about
  1e-6 (relative), and the MPS memory cache is released after every batch.
  Structure input on MPS still needs `PYTORCH_ENABLE_MPS_FALLBACK=1`, because
  ESM3's structure encoder uses an operator MPS lacks; its chain and assembly
  embeddings are now correct at any batch size as well. Chain and assembly
  embeddings on CPU and CUDA are byte-identical to before (CUDA checked on an
  A100). Code that calls `ResidueEmbeddingAggregator` directly with a padding
  mask outside the batched inference fast path (autograd enabled, training, or
  an unbatched input with a mask) now also leaves the padded rows out of the
  sum, which changes, and corrects, its output.
- **`EmbeddingComputer.compute_from_fasta` (Python API) in a multi-process
  run** now returns on every rank only once every rank has finished the pass.
  Rank 0 could read the shards right after it returned and find another
  rank's shard not yet written ("Found 1 embeddings in 1 shard(s) ... a
  rank's shard is missing"). `fm-search` already waited and is unaffected.
- **A FASTA header without an id** (a line holding only `>`) is now refused
  before the ESM3 pass with a one-line error naming the file and position;
  it used to stop the build with an `IndexError` traceback.
- **A multi-rank `fm-search query sequences` writes the queries in input
  order.** With more than one rank (`--devices 2`, several GPUs, or the tasks
  of a multi-task `srun` step), rank 0 read the query embeddings rank by rank,
  so the output file listed rank 0's queries first, then rank 1's, and so on,
  under `--scoring blosum62` (with or without Stage 2) and `--scoring
  esm-codes` alike. The queries are now written in the order of the FASTA
  file, so a multi-rank run writes the file a 1-rank run writes from the same
  embeddings; each query's hits were already the same. A 1-rank run's output
  is unchanged. A repeated query id (accepted, with a warning, only under
  BLOSUM62) is reported once, at its first record, with the hits of its last
  record, as on one rank; on several ranks it could take its embedding scores
  and candidates from one record and its alignments from the other. Stage 2
  now also aligns the record that Stage 1 searched when the last record of a
  repeated id is shorter than `--min-res-n`: before, that short record's
  sequence was aligned, even on one rank (the one case in which a 1-rank
  run's output changes).

- **The help of `inference` and `fm-search`.** Only help text changes.
  `--log-level` read "Number of nodes to use for inference of embeddings." in
  every `inference` embedding command and in `fm-search stats`, `cluster`,
  `build structures`, `query structure` and `query db`. `inference
  structure-embedding` named a pandas DataFrame file, an option `out-df-name`
  that does not exist and a JSON file; it writes
  `<output-name>-<rank>.parquet`. `inference residue-embedding`,
  `chain-embedding`, `assembly-embedding` and `complete-embedding` named one
  output format, whatever `--output-format` said (`complete-embedding` a
  single JSON file, where its default is one CSV file per chain or assembly);
  they now name the default and say what each format writes. `chain-embedding`
  and `assembly-embedding` also name the CSV residue embeddings they read
  (`--res-embedding-format`).
- **`inference` runs that destroyed their own output or input, with exit
  status 0.** Two rows of one embedding name kept the last row's embedding
  only; unnamed assemblies all went to `nan.csv`; an embedding name `../x`
  replaced a file outside the output folder; `chain-embedding` into its
  residue folder, in the residue format, replaced every residue embedding by a
  chain vector; `complete-embedding` with `--output-format pt` and one folder
  for residues and chains did the same, then failed in its assembly step; and
  the recipe of P9.H2, `--output-assembly-name chain-inference` with one
  folder for chains and assemblies, brought back the loss it fixed. All are
  now refused before any model is built (see *BREAKING — an `inference` run
  refuses outputs that would replace each other or its inputs* and *BREAKING
  — every row of a list has an embedding name of its own*).
- **`fm-embedding` runs that lost their own output or input, with exit status
  0.** `from-sequences` kept the last of the records of one id, wrote a record
  `../x` outside the output folder, replaced its own `--fasta-file` when it was
  named like an output, and on macOS kept one of two ids that differ in case;
  `from-structures` kept one of two chains `A` and `a` of a structure on
  macOS. Each is now refused (see the two *BREAKING* entries on
  `fm-embedding from-sequences` and on the csv and pt writers).
- **`fm-search` commands that destroyed their own input, with exit status 0.**
  `--output-file <db path>.index` (or `.metadata`, `.sequences`, ...)
  replaced a file of the database the command had just searched, so every
  later command on it failed until a rebuild; an output file named like the
  query FASTA, structure or embedding file replaced it; and `query embedding`
  dropped every query but one of a repeated id. Each is now refused (see the
  two *BREAKING* entries on `fm-search`).
- **A step-2 build could delete another build's lock on Linux.** At its
  end, `fm-search build sequences-index` removed `<output-db>.build.lock`
  when the file there had the inode of its own lock; Linux can give that
  inode to a lock created right after the first was deleted, so a lock
  deleted by hand during a build, then taken by a second build, was removed
  by the first. The lock now holds a random `lock_id`, and a build removes
  only the lock with its own.
- **`complete-embedding --src-assembly-file /dev/fd/N` on Linux** named, in
  its refusals, the file the descriptor is open on instead of the path given,
  and `/dev/stdin` from a pipe was refused as a file that does not exist. A
  path under `/dev` is now taken as given (other paths are resolved as
  before).

## [0.10.0] - 2026-09-15

### Added

- **Compositional bias correction** (`--comp-bias-corr`, `--comp-bias-corr-scale`)
  on `fm-search query sequences` and `fm-search query db`, and as
  `comp_bias_corr` / `comp_bias_corr_scale` on `align_candidates`. A port of
  mmseqs's correction: each query position's score is offset according to its
  local (40-residue) composition before Smith-Waterman, which lowers scores of
  locally biased regions. With the same settings, raw scores, bit scores and
  E-values match `mmseqs search` 18-8cc5c on identical pairs, except for
  alignments containing a non-standard residue (`X`, `B`, `Z`, `J`, `U`, `O`,
  `*`), which FoldMatch still scores with biotite's BLOSUM62. Off by default,
  unlike mmseqs: on a 48-query SCOP benchmark it cost more true positives than
  the false positives it removed. When on, E-values rise (median about 1.8x on
  that benchmark) and alignments over biased regions get shorter, lowering
  coverage. Pass `--comp-bias-corr` to compare with a default mmseqs run.

## [0.9.0] - 2026-08-27

### Added

- **`--max-evalue`** on `fm-search query sequences` and `fm-search query db`:
  drops Stage-2 hits whose database E-value is above the threshold. Defaults to
  `1e-3`, so a default search now reports only statistically significant
  alignments; pass `--max-evalue inf` to keep every hit. Because the E-value is
  a significance quantity, the option turns the significance pass on even when
  neither `evalue` nor `bits` is in `--format-output` (and so, under
  `--significance-mode default`, requires the 11/1 gap penalties).

### Changed

- **`--min-coverage` now defaults to `0.8`** (was `0.0`) on `fm-search query
  sequences` and `fm-search query db`, matching the coverage cut-off other
  alignment tools apply by default. Pass `--min-coverage 0` for the previous
  behaviour.
- **`align_candidates` thresholds now default to the CLI's values**
  (`min_seq_identity=0.3`, `min_coverage=0.8`, `max_evalue=1e-3`), so the Python
  entry point filters like the equivalent `fm-search query` run instead of
  returning every alignment. Callers that want the old permissive behaviour pass
  `min_coverage=0.0, max_evalue=None`; `max_evalue=None` is also required when
  no `subject_db_size` is available, since an E-value threshold needs a search
  space.

## [0.8.0] - 2026-07-21

This release reworks how `fm-search` reports results and makes its alignment
statistics calibrated. **It contains breaking changes to every `fm-search query`
command and to `cluster` / `similarity-graph`** — see *Migration* below.

### Added

- **Selectable output columns.** Sequence-identity (Stage-2) searches accept
  `--format-output`, a comma-separated list of columns, e.g.
  `--format-output "query,target,evalue,qaln,taln"`. Twenty-five columns are
  supported: `query`, `target`, `embscore`, `evalue`, `gapopen`, `pident`,
  `fident`, `nident`, `qstart`, `qend`, `qlen`, `tstart`, `tend`, `tlen`,
  `alnlen`, `raw`, `bits`, `cigar`, `qseq`, `tseq`, `qaln`, `taln`, `mismatch`,
  `qcov`, `tcov`. An unknown column fails immediately with the supported list.
- **`embscore` column**, carrying the Stage-1 embedding similarity score through
  to the Stage-2 output so both stages' files line up.
- **`--format-mode`**, selecting the layout of the output file: `headless_tsv`
  (tab-separated with no header row — the default, and the previous behaviour)
  or `tsv` (the same, with a header row naming each column). Available on every
  command that writes a result file: the four `query` commands and `cluster`.
  The header names the columns actually emitted, in the order emitted, so for a
  sequence-identity search it reflects your `--format-output` selection.
  `--format-mode` controls the file's shape; `--format-output` controls which
  columns it contains.
- **Calibrated alignment significance.** E-values and bit scores are now computed
  from published Karlin-Altschul constants with a finite-size-corrected search
  space, making them exact and reproducible rather than sampled. Selected with
  `--significance-mode`: `default` (calibrated; requires the default gap
  penalties 11/1) or `sampled` (any gap penalties, magnitudes relative-only).
  `--significance-sample-size` tunes the `sampled` estimator.
- **Bit score** (`bits`) and raw alignment score (`raw`) as reportable columns.
- **Faster Stage-2 alignment.** Work is parallelized over (query, subject)
  *candidate pairs* rather than whole queries, so a single query with many
  candidates now uses the whole node. `--align-workers` sets the pool size and
  defaults to all CPUs, widening any scheduler CPU pinning.
- The significance pass is skipped automatically when neither `evalue` nor
  `bits` is requested, which also lifts the 11/1 gap-penalty restriction for
  those runs.

### Changed

- **BREAKING — `--output-csv` is now `--output-file`, and it is required** on
  `query structure`, `query embedding`, `query sequences`, and `query db`.
- **BREAKING — all result files are now tab-separated with no header row**
  (previously comma-separated with a header). Pass `--format-mode tsv` to get a
  header row back.
- **BREAKING — results are always written to a file.** Printing results to
  stdout when no output path was given has been removed.
- **BREAKING — the Stage-2 column set changed.** Output is now the
  `--format-output` columns, defaulting to
  `query,target,embscore,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits`.
  The previous `Query,Rank,Match,EmbScore,SeqIdentity_aln,...` columns are gone.
- **BREAKING — an embedding-only search emits three columns**,
  `query`, `target`, `embscore`. The former `Rank` column is gone; hits are
  ordered best-first, so rank is the row order.
- **BREAKING — `cluster --output` is now `--output-file`**, and its output is
  tab-separated with no header: `chain_id`, `cluster_id`, `cluster_size`.
  The default filename changed from `clusters.csv` to `clusters.tsv`.
- **BREAKING — `similarity-graph --output` is now `--output-file`.** The file is
  still GraphML.
- Relicensed from the EvolutionaryScale Cambrian Non-Commercial License
  Agreement to the **MIT License**.

### Removed

- **BREAKING — cluster JSON output.** `cluster` previously emitted JSON when the
  output filename ended in `.json`; output is always TSV now.
- **BREAKING — `EmbeddingDatabase.print_results()` and
  `EmbeddingDatabase.export_results()`** (Python API). Use
  `foldmatch.search.output.write_embedding_results(results, output_file)`.

### Internal

- New `foldmatch.search.output` module owning the tabular output contract for
  every command — column sets, per-field renderers, and the shared writer.
  `alignment.py` and `clustering.py` are now computation-only.

### Migration

| Before | After |
|---|---|
| `fm-search query structure --db-path db --query-structure q.cif` | add `--output-file hits.tsv` (now required) |
| `--output-csv results.csv` | `--output-file results.tsv` |
| `fm-search cluster --output clusters.csv` | `fm-search cluster --output-file clusters.tsv` |
| `fm-search cluster --output clusters.json` | no JSON equivalent; output is TSV |
| `fm-search similarity-graph --output g.graphml` | `--output-file g.graphml` |
| parsing results with `csv.reader(f)` after skipping a header | split on `\t`; there is no header row by default (`--format-mode tsv` restores one) |
| `db.export_results(results, path)` | `output.write_embedding_results(results, path)` |

Scripts that read the Stage-2 columns positionally must be updated: pass an
explicit `--format-output` to pin the column order you expect.

## 0.7.3 and earlier

Not tracked in this file; see the git history and release tags.

[0.24.0]: https://github.com/rcsb/foldmatch/releases/tag/v0.24.0
[0.23.0]: https://github.com/rcsb/foldmatch/releases/tag/v0.23.0
[0.22.0]: https://github.com/rcsb/foldmatch/releases/tag/v0.22.0
[0.21.0]: https://github.com/rcsb/foldmatch/releases/tag/v0.21.0
[0.20.0]: https://github.com/rcsb/foldmatch/releases/tag/v0.20.0
[0.19.1]: https://github.com/rcsb/foldmatch/releases/tag/v0.19.1
[0.19.0]: https://github.com/rcsb/foldmatch/releases/tag/v0.19.0
[0.18.0]: https://github.com/rcsb/foldmatch/releases/tag/v0.18.0
[0.17.0]: https://github.com/rcsb/foldmatch/releases/tag/v0.17.0
[0.16.0]: https://github.com/rcsb/foldmatch/releases/tag/v0.16.0
[0.15.0]: https://github.com/rcsb/foldmatch/releases/tag/v0.15.0
[0.14.0]: https://github.com/rcsb/foldmatch/releases/tag/v0.14.0
[0.13.0]: https://github.com/rcsb/foldmatch/releases/tag/v0.13.0
[0.12.0]: https://github.com/rcsb/foldmatch/releases/tag/v0.12.0
[0.11.0]: https://github.com/rcsb/foldmatch/releases/tag/v0.11.0
[0.10.0]: https://github.com/rcsb/foldmatch/releases/tag/v0.10.0
[0.9.0]: https://github.com/rcsb/foldmatch/releases/tag/v0.9.0
[0.8.0]: https://github.com/rcsb/foldmatch/releases/tag/v0.8.0
