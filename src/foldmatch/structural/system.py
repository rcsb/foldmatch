"""Versioned structure-conditioned residue-code systems (``esm-codes-s8``) and their Hugging Face bundles.

A :class:`StructureCodesSystem` names everything that shapes the stored codes and the structural alignment: the ESM3
weights and tap, the input path (one protein chain with coordinates), the encoders and transform (by content digest),
the code layout, the kernel and its two Smith-Waterman settings, and the bundle (repo, revision, file sha256s).
Unlike :class:`foldmatch.search.scoring_system.EsmCodesSystem` it carries no E-value statistics: structural hits are
ranked by TM-score.

Principles, as for esm-codes-v1: registry entries are immutable (any change of a value is a new name); the bundle
identity exists only in the registry entry; files are sha256-verified on every load, and the loaded encoders'
content digests must equal the entry's. Importing this module loads neither torch nor numpy.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Dict, Iterable, Mapping, Optional, Tuple

from foldmatch.search.scoring_system import (BundleMismatchError, UnknownScoringSystemError, canonical_json,
                                             is_commit)

SYSTEM_DIGEST_TAG = "foldmatch-structure-codes-system/1"
ENCODING_DIGEST_TAG = "foldmatch-structure-codes-encoding/1"
DIGEST_HEX_DIGITS = 16
DEFAULT_STRUCTURE_CODES = "esm-codes-s8"
BUNDLE_FORMAT = "foldmatch-structure-codes-bundle/1"


@dataclass(frozen=True)
class DPSetting:
    """One Smith-Waterman setting of the fmsw kernel: cell score ``z - offset``, gap ``open + (L - 1) extend``."""
    offset: float
    gap_open: float
    gap_extend: float

    def params(self):
        """The kernel's :class:`foldmatch.search.swkern.DPParams`."""
        from foldmatch.search import swkern
        return swkern.DPParams(self.offset, self.gap_open, self.gap_extend)


#: Fields that determine the stored residue codes' bytes (:meth:`StructureCodesSystem.encoding_digest`).
ENCODING_FIELDS = ("esm_repo", "esm_weights_sha256", "embedding_tap", "input", "transform_name",
                   "transform_sha256", "target_encoder_sha256", "encoder_architecture", "code_bits", "code_bytes",
                   "bitorder", "sign_rule")


@dataclass(frozen=True)
class StructureCodesSystem:
    """One structure-conditioned residue-code system. Every field is required."""
    name: str
    # encoding: what the stored codes depend on
    esm_repo: str
    esm_weights_sha256: str
    embedding_tap: str
    input: str                         # "structure_chain_v1": one protein chain with coordinates
    transform_name: str
    transform_sha256: str
    target_encoder_sha256: str
    encoder_architecture: str
    code_bits: int
    code_bytes: int
    bitorder: str
    sign_rule: str
    # alignment
    query_encoder_sha256: str
    dp: str
    setting_chain: DPSetting           # chains, and step 1 of assemblies (s14)
    setting_corr: DPSetting            # chain-pair correspondences of assemblies (D)
    # bundle: the only place its repo, revision and file sha256s are named
    bundle_repo: str
    bundle_revision: str
    bundle_files: Tuple[Tuple[str, str], ...]
    encoders_file: str
    bundle_json: str

    def __post_init__(self):
        if not is_commit(self.bundle_revision):
            raise ValueError(f"{self.name}: bundle_revision must be a 40-hex commit, got {self.bundle_revision!r}")
        names = [n for n, _ in self.bundle_files]
        for f in (self.encoders_file, self.bundle_json):
            if f not in names:
                raise ValueError(f"{self.name}: {f} is not among the bundle files {names}")
        if self.code_bits != 8 * self.code_bytes:
            raise ValueError(f"{self.name}: code_bits {self.code_bits} != 8 * code_bytes {self.code_bytes}")

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["bundle_files"] = [list(p) for p in self.bundle_files]
        return d

    def _digest(self, tag: str, obj) -> str:
        h = hashlib.sha256((tag + "\n").encode("ascii") + canonical_json(obj).encode("utf-8"))
        return h.hexdigest()[:DIGEST_HEX_DIGITS]

    def digest(self) -> str:
        """16 hex digits over every field."""
        return self._digest(SYSTEM_DIGEST_TAG, self.to_dict())

    def encoding_digest(self) -> str:
        """16 hex digits over ``ENCODING_FIELDS`` only (what stored codes depend on); store manifests record it."""
        d = self.to_dict()
        return self._digest(ENCODING_DIGEST_TAG, {k: d[k] for k in ENCODING_FIELDS})

    def bundle_sha256(self, filename: str) -> str:
        for name, sha in self.bundle_files:
            if name == filename:
                return sha
        raise KeyError(f"{self.name}: {filename!r} is not a bundle file")


def _registry(*systems: StructureCodesSystem) -> Mapping[str, StructureCodesSystem]:
    out: Dict[str, StructureCodesSystem] = {}
    for s in systems:
        if s.name in out:
            raise AssertionError(f"registry: {s.name} registered twice")
        out[s.name] = s
    return MappingProxyType(out)


#: Every structure-code system this FoldMatch can build and query. Entries are immutable once frozen (golden digests
#: in tests/test_structural_system.py).
REGISTRY: Mapping[str, StructureCodesSystem] = _registry(
    # esm-codes-s8: the E3 S8 recipe's seed-0 head (S8_s0.pt sha256 f237e7c7...) + zcw50_struct (063a72f7...),
    # retrained 2026-12-10 on ESM3 rows computed in ESM3's training state (esm_to_device; same data, splits and recipe
    # as the first, unreleased S8 head of 2026-12-09) and converted as in P11 step 1; FROZEN 2026-12-10 at the upload to
    # rcsb/foldmatch-esm-codes. The encoder head with these files reproduces the research encoder bit for bit on the
    # run's 424,981 validation residues; 7,897-chain AUC1 0.945 / 0.991 / 1.000 (TM 0.6 / 0.7 / 0.8).
    StructureCodesSystem(
        name="esm-codes-s8",
        esm_repo="rcsb/rcsb-esm",
        esm_weights_sha256="5ead5a135c658068db6a4f1b933e72d6110992c4668822e1c0e2dcc53e38acd9",
        embedding_tap="per_residue_embedding",
        input="structure_chain_v1",
        transform_name="zcw50_struct",
        transform_sha256="d1ceffcea82e0ee2093e89820f0b27d3044cad1095d554af5f05bc8303f54b34",
        target_encoder_sha256="dca9937a226de0f6e4427d5eb0b1777423062a7640897e55d367b0f956dac36c",
        encoder_architecture="esm-codes-mlp-v1",
        code_bits=64,
        code_bytes=8,
        bitorder="big",
        sign_rule="bit_k = (h_k >= 0)",
        query_encoder_sha256="08a890c6f7d4280b79889e4abd8e3bf94123c079dcd8c0c0c26b96533dadf63f",
        dp="fmsw/1",
        setting_chain=DPSetting(0.25, 5.0, 0.5),
        setting_corr=DPSetting(1.0, 5.0, 0.5),
        bundle_repo="rcsb/foldmatch-esm-codes",
        bundle_revision="9983625e1fd16a7c1dedc86d25947405298b8b46",
        bundle_files=(
            ("LICENSE", "49f7a86fb623fa33dcb951fd53f840795989eadb9f03dda5c0587a2f451258d1"),
            ("README.md", "1350f6ff7ff3f91d35f2763eb0564a61a18d0c4a5d69b955af5c483b77424f4f"),
            ("esm-codes-s8/bundle.json", "7416cbdae40d2bf1ebb376465cf67133191a56f6f7b846bddd37638f9493ac49"),
            ("esm-codes-s8/esm_codes_s8_encoders.pt",
             "9f983524762fdc2ee7edb9dfc2c1031354cca46fc3fa2a979748f33b61856e50"),
        ),
        encoders_file="esm-codes-s8/esm_codes_s8_encoders.pt",
        bundle_json="esm-codes-s8/bundle.json",
    ),
)


def known_names() -> Tuple[str, ...]:
    return tuple(sorted(REGISTRY))


def get(name: str) -> StructureCodesSystem:
    system = REGISTRY.get(name) if isinstance(name, str) else None
    if system is None:
        raise UnknownScoringSystemError(
            f"unknown structure-code system {name!r}; this FoldMatch knows: {', '.join(known_names()) or 'none'}. "
            "A database built by a newer FoldMatch needs a FoldMatch upgrade.")
    return system


def registered(system: StructureCodesSystem) -> StructureCodesSystem:
    """``system``, refused unless it equals this FoldMatch's registry entry of its name in every value."""
    if not isinstance(system, StructureCodesSystem):
        raise TypeError(f"expected a StructureCodesSystem, got {type(system).__name__}")
    entry = get(system.name)
    if entry != system:
        diff = [f.name for f in dataclasses.fields(StructureCodesSystem)
                if getattr(entry, f.name) != getattr(system, f.name)]
        raise UnknownScoringSystemError(f"this {system.name} differs from the registry entry in {diff}")
    return system


# =====================================================================================================================
# bundle files and the encoder head
# =====================================================================================================================
def get_bundle(system: StructureCodesSystem, *, cache_dir=None, local_files_only: bool = False,
               redownload_corrupt: bool = False) -> Dict[str, Path]:
    """The system's bundle files ``{name: local path}``, each sha256-verified (same cache rules and errors as
    :func:`foldmatch.utils.model.get_esm_codes_bundle`)."""
    from foldmatch.utils.model import _fetch_file, _file_sha256
    registered(system)
    where = f"{system.bundle_repo}@{system.bundle_revision}"
    files: Dict[str, Path] = {}
    for filename, sha256 in system.bundle_files:
        path = _fetch_file(system, filename, cache_dir=cache_dir, local_files_only=local_files_only)
        got = _file_sha256(path)
        if got != sha256 and redownload_corrupt and not local_files_only:
            path = _fetch_file(system, filename, cache_dir=cache_dir, local_files_only=False, force_download=True)
            got = _file_sha256(path)
        if got != sha256:
            raise BundleMismatchError(
                f"structure-code bundle file {path} ({where}) has sha256 {got}, expected {sha256} for {system.name}: "
                "run `fm-search download-models` (it downloads a corrupt file again) or delete the cached file.")
        files[filename] = Path(path)
    return files


def check_bundle_json(system: StructureCodesSystem, path) -> None:
    """The bundle's own description must name this system, its encoders file sha256 and content digests."""
    doc = json.loads(Path(path).read_text())
    problems = []
    if doc.get("bundle_format") != BUNDLE_FORMAT:
        problems.append(f"bundle_format {doc.get('bundle_format')!r}")
    if doc.get("system") != system.name:
        problems.append(f"system {doc.get('system')!r}")
    enc = doc.get("files", {}).get(system.encoders_file, {})
    if enc.get("sha256") != system.bundle_sha256(system.encoders_file):
        problems.append("encoders sha256")
    cd = doc.get("content_digests", {})
    for k in ("transform_sha256", "query_encoder_sha256", "target_encoder_sha256"):
        if cd.get(k) != getattr(system, k):
            problems.append(k)
    dp = doc.get("alignment", {})
    if dp.get("dp") != system.dp:
        problems.append("dp")
    if problems:
        raise BundleMismatchError(f"{path}: does not describe {system.name} ({', '.join(problems)})")


def load_head(system: StructureCodesSystem, *, device="cpu", cache_dir=None, local_files_only: bool = False,
              files: Optional[Mapping[str, Path]] = None):
    """The encoder head (:class:`foldmatch.model.residue_code_encoder.ResidueCodeHead`) of ``system``: bundle files
    fetched and sha256-checked (or the given ``files``, checked the same way), ``bundle.json`` checked, the encoders
    loaded with ``weights_only=True`` and their content digests compared with the registry entry."""
    from foldmatch.model.residue_code_encoder import load_esm_codes_encoders
    from foldmatch.utils.model import _file_sha256
    if files is None:
        files = get_bundle(system, cache_dir=cache_dir, local_files_only=local_files_only)
    else:
        registered(system)
        for name in (system.encoders_file, system.bundle_json):
            got = _file_sha256(files[name])
            if got != system.bundle_sha256(name):
                raise BundleMismatchError(f"{files[name]}: sha256 {got} is not {system.name}'s {name}")
    check_bundle_json(system, files[system.bundle_json])
    head = load_esm_codes_encoders(files[system.encoders_file], sha256=system.bundle_sha256(system.encoders_file),
                                   device=device)
    got = head.content_digests()
    want = {k: getattr(system, k) for k in ("transform_sha256", "query_encoder_sha256", "target_encoder_sha256")}
    if got != want:
        raise BundleMismatchError(f"{system.name}: encoder content digests {got} differ from the registry {want}")
    return head


def download_bundles(names: Optional[Iterable[str]] = None, *, cache_dir=None) -> Dict[str, Dict[str, Path]]:
    """Fetch and verify the bundles of the named systems (default: all), ``{name: files}``."""
    names = list(dict.fromkeys(names)) if names else list(known_names())
    systems = [get(n) for n in names]
    return {s.name: get_bundle(s, cache_dir=cache_dir, redownload_corrupt=True) for s in systems}
