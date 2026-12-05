"""The sha256 of the pinned aggregator weights (``FILE_NAME`` at ``REVISION`` in :mod:`foldmatch.utils.model`, its
Hugging Face LFS blob name): checked by ``download-models`` and recorded by every database and file of chain vectors
(:mod:`foldmatch.aggregator_identity`).

Imports nothing, so that the modules that check a database's or a file's aggregator stay free of huggingface_hub.
:mod:`foldmatch.utils.model` re-exports it next to the other pins; change them together.
"""

AGGREGATOR_SHA256 = "213501d4bb4a7c446bbdb3e0c6ea48f2ccf1b7c70dffa40e4c1ce87158e09e08"
