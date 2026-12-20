# fmstruct: vendored research kernels

`fmstruct.c` and `assembly.c` (the assembly path's whole pair in one call) are FoldMatch's own. Every other `.c` file
here is a byte copy of a research kernel of FoldMatch's structural Stage 2 (algorithm C and the chain path). They are
not edited: a change is a new copy with a new kernel version, re-verified against the research pipeline. The research
libraries were built with gcc 14.3.0 and `-O2 -fPIC -std=c99 -ffp-contract=off -fno-fast-math`;
`foldmatch._native.build` uses the same flags.

| file | research source | sha256 | kernel version |
|---|---|---|---|
| `e0/tm_kernel.c` | E0 `code/e0/tm_kernel.c` (US-align 20260911 port) | `911c11451fef60e394c6b83c94e2e8f15dcd8a96c1f0a004203e716a4de173df` | `e0_tm_kernel_version` 4 |
| `e1/e1bounded.c` | E1 `code/e1/e1bounded.c` (includes `../e0/tm_kernel.c`) | `4bab0e0dbae8b47f539687bd746ce42fc301f1f83749f51c879cb9779cc3b65d` | `e1b_version` 1 |
| `e1/e1polish.c` | E1 `code/e1/e1polish.c` | `37d91e963c5203c654245966d2a9a3128b56448465764acc8a276c46146455c9` | `e1p_version` 2 |
| `e1b/tmc_kernel_e1b.c` | E1b `code/tmc_kernel_e1b.c` (includes `vendor/e0/tm_kernel.c`) | `0222657bd6d6597b01fc9fa76b7401bbfd121fef5e919c7157aa6c16f64fb429` | `e1b_tmc_version` 1 |
| `e1b/vendor/e0/tm_kernel.c` | E1b's byte copy of E0's `tm_kernel.c` | `911c11451fef60e394c6b83c94e2e8f15dcd8a96c1f0a004203e716a4de173df` | (as `e0/tm_kernel.c`) |
| `e0/d1_seed_kernel.c` | E0 `code/e0/mappers/d1_seed_kernel.c` | `6a700c8859c399b3e30d07f43b578d6ec1b5020a72028a6defe3e5e961494fd7` | `d1s_kernel_version` 1 |
| `d1x/d1x_kernel.c` | all-vs-all benchmark `code_e/d1x_kernel.c` (Stage B) | `f598d24cbcb6078458067688e4f1c5a7cec9b04e0ff75f3fd8b30246254622b0` | `d1x_version` 1100 |

`e0/tm_kernel.c` (and its copy under `e1b/vendor`) and `e1/e1polish.c` are ports of US-align code, which
`e1bounded.c` and `tmc_kernel_e1b.c` include: `LICENSE-USalign.txt` holds US-align's notice, reference information and
copyright notice, which its license requires in every copy; it ships with these files.

Each file is its own compilation unit, as in the research builds. `e1bounded.c` and `tmc_kernel_e1b.c` each include a
copy of `tm_kernel.c`, so the build renames the TMc unit's copies of E0's seven exported functions
(`fmstruct_tmc_e0_*`, `foldmatch._native.FMSTRUCT_UNITS`); the library exports E0's functions once, from the bounded
unit.
