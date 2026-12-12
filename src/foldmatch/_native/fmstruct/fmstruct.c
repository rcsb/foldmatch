/* fmstruct.c -- FoldMatch's own unit of the structural kernel library (_fmstruct).
 *
 * The other units are the research kernels, copied byte for byte (VENDORED.md); this one only identifies the build:
 *   fmstruct_abi()            the ABI of the library as foldmatch.structural.native declares it (bumped on any change
 *                             of an exported signature, of a kernel version or of the unit list)
 *   fmstruct_source_sha256()  the sha256 of every source file (foldmatch._native.fmstruct_source_sha256), injected by
 *                             the build as FMSTRUCT_SOURCE_SHA256; the loader refuses a library built from other source
 *   fmstruct_compiler()       the compiler that built it
 */
#ifndef FMSTRUCT_SOURCE_SHA256
#error "FMSTRUCT_SOURCE_SHA256 must be defined by the build (python -m foldmatch._native.build)"
#endif

#define FMSTRUCT_ABI 1

int fmstruct_abi(void) { return FMSTRUCT_ABI; }

const char *fmstruct_source_sha256(void) { return FMSTRUCT_SOURCE_SHA256; }

const char *fmstruct_compiler(void)
{
#if defined(__clang__)
    return "clang " __clang_version__;
#elif defined(__GNUC__)
    return "gcc " __VERSION__;
#else
    return "unknown";
#endif
}
