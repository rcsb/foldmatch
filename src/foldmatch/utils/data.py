import os
import requests
import gzip
import pandas as pd
import torch
import logging
import pickle
import re

import typer
from requests import RequestException, ConnectTimeout
from io import BytesIO, TextIOWrapper
from urllib.parse import urlparse
import zlib

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from foldmatch.errors import RefusalError
from foldmatch.types.api_types import ResEmbeddingFormat, StructureFormat
from typing import Optional, Iterator, List, Tuple
from pathlib import Path


def load_residue_embedding(
        file_path: Path,
        res_embedding_format: ResEmbeddingFormat = ResEmbeddingFormat.pt
):
    """Load a residue-level embedding tensor from a .pt or .csv file."""
    if res_embedding_format == ResEmbeddingFormat.csv:
        values = pd.read_csv(file_path, header=None, index_col=None).values
        return torch.from_numpy(values).float()
    return torch.load(file_path, map_location=torch.device('cpu'), weights_only=True)


def residue_dimension(kind: pa.DataType) -> Optional[int]:
    """D when ``kind`` is the Parquet type of residue embeddings, ``list<fixed_size_list<float, D>>`` (one row per
    chain, one list of D values per residue, as ParquetBatchWriter(residue_embeddings=True) writes them), else None."""
    if ((pa.types.is_list(kind) or pa.types.is_large_list(kind)) and pa.types.is_fixed_size_list(kind.value_type)
            and pa.types.is_floating(kind.value_type.value_type)):
        return kind.value_type.list_size
    return None


def residue_embeddings_from_parquet(parquet_path: Path) -> Tuple[List[str], List[np.ndarray]]:
    """The ids and the residue embeddings ([L, D] float32 arrays) of a Parquet file whose 'embedding' column holds one
    list of D values per residue (:func:`residue_dimension`): D comes from the column type.

    The column is combined once, and each table is a view of its values (Arrow flatten and a numpy reshape, no Python
    lists). A :class:`RefusalError` names the file when it cannot be read as Parquet (a folder too) or lacks the column
    id or embedding, and when the column is flat (a list of numbers per row: chain or assembly embeddings, or residue
    embeddings as earlier versions wrote them, each table flattened), of another type, or holds a null row, residue
    or value (flatten skips them, which would shift the tables after them).
    """
    pf = _parquet_file(parquet_path)
    kind = pf.schema_arrow.field('embedding').type
    dim = residue_dimension(kind)
    if dim is None:
        if ((pa.types.is_list(kind) or pa.types.is_large_list(kind) or pa.types.is_fixed_size_list(kind))
                and pa.types.is_floating(kind.value_type)):
            raise RefusalError(
                f"{parquet_path} holds flat 'embedding' rows (one list of numbers per row): chain or assembly "
                f"embeddings, or residue embeddings as earlier versions wrote them, each table flattened. Residue "
                f"embeddings in Parquet now hold one list of D values per residue: recompute them, or convert an "
                f"earlier file as the CHANGELOG shows."
            )
        raise RefusalError(
            f"{parquet_path}: its 'embedding' column is of type {kind}, not residue embeddings, which are of type "
            f"list<fixed_size_list<float32, D>> (D in the type), as ParquetBatchWriter(residue_embeddings=True) writes "
            f"them. A column of lists of D values per residue converts with .cast(pa.list_(pa.list_(pa.float32(), D)))."
        )
    try:
        table = pf.read(columns=['id', 'embedding'])
    except (OSError, pa.ArrowException) as exc:  # a corrupted page, a null residue that pyarrow cannot read back
        raise RefusalError(
            f"{parquet_path} could not be read as Parquet ({_cause(exc)}). Write it again: an interrupted run or a "
            f"damaged copy leaves an unreadable file."
        ) from exc
    column = table.column('embedding').combine_chunks()
    residues = column.flatten()
    values = residues.flatten()
    if column.null_count or residues.null_count or values.null_count:
        raise RefusalError(f"{parquet_path}: its 'embedding' column holds a null row, residue or value.")
    values = values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False).reshape(-1, dim)
    offsets = column.offsets.to_numpy()
    offsets = offsets - offsets[0]
    return table.column('id').to_pylist(), [values[start:end] for start, end in zip(offsets[:-1], offsets[1:])]


def collate_seq_embeddings(
        batch_list: List[torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pads the tensors in a batch to the same size.

    Args:
        batch_list (list of torch.Tensor): A list of samples, where each sample is a tensor of shape (sequence_length, embedding_dim).

    Returns:
        tuple: A tuple containing:
            - padded_batch (torch.Tensor): A tensor of shape (batch_size, max_seq_length, embedding_dim), where each sample is padded to the max sequence length.
            - mask_batch (torch.Tensor): A tensor of shape (batch_size, max_seq_length) where padded positions are marked as False.
    """
    if batch_list[0] is None:
        return None
    device = batch_list[0].device  # Get the device of the input tensors
    max_len = max(sample.size(0) for sample in batch_list)  # Determine the maximum sequence length
    dim = batch_list[0].size(1)  # Determine the embedding dimension
    batch_size = len(batch_list)  # Determine the batch size

    # Initialize tensors for the padded batch and masks on the same device as the input tensors
    padded_batch = torch.zeros((batch_size, max_len, dim), dtype=batch_list[0].dtype, device=device)
    mask_batch = torch.ones((batch_size, max_len), dtype=torch.bool, device=device)

    for i, sample in enumerate(batch_list):
        seq_len = sample.size(0)  # Get the length of the current sequence
        padded_batch[i, :seq_len] = sample  # Pad the sequence with zeros
        mask_batch[i, :seq_len] = False  # Set mask positions for the actual data to False

    return padded_batch, mask_batch


def chain_vector(aggregator, rows: torch.Tensor) -> torch.Tensor:
    """The aggregator's vector of ONE chain's ESM3 rows ``[L + 2, D]`` (BOS and EOS included): the chain alone in a
    batch of one with its mask, as float32 ``[d]``, on the rows' device (the research recipe, prep_embed.py:86-89 on
    ``rows.float()``). It depends on that chain's rows alone, never on other chains or a batch's padding, so an
    assembly build and a query make the same vector of the same rows (the structural Stage 2's per-chain gate)."""
    if rows.dim() != 2:
        raise ValueError(f"a chain's ESM3 rows are [L + 2, D], got shape {tuple(rows.shape)}")
    with torch.inference_mode():
        x, x_mask = collate_seq_embeddings([rows.float()])
        return aggregator(x, x_mask)[0].float()


def identity_collate(batch):
    """Identity collate function for DataLoader."""
    return batch

def collate_embeddings(emb):
    return (
        collate_seq_embeddings([x for x, z in emb]),
        tuple([z for x, z in emb])
    )

def stringio_from_url(url, structure_format=None):
    """The structure file at url, downloaded (with retries on network errors) as the stream get_structure_from_src
    reads: binary (a BytesIO) for binarycif, UTF-8 text otherwise, gunzipped if the file is gzip (recognised by its
    content, whatever the URL ends with). The stream is named by the URL, so that a refusal of the file names it.
    Without structure_format, a URL whose path ends in .bcif or .bcif.gz (in any case) is taken for BinaryCIF.

    A downloaded file that is gzip but cannot be decompressed is refused (RefusalError), without retrying: downloading
    it again gives the same file."""
    return run_with_retries(
        __stringio_from_url,
        url,
        structure_format,
        retries=5,
        delay=60,
        backoff=2,
        exceptions=(RequestException, IOError)
    )

def __stringio_from_url(url, structure_format=None):
    binary = __is_binarycif(url, structure_format)
    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        data = response.content
    except (RequestException, ConnectTimeout) as e:
        raise RequestException(f"Error fetching URL {url}: {e}")
    if data[:2] == b"\x1f\x8b":  # gzip's magic number: neither text nor BinaryCIF (a msgpack map) starts with it
        try:
            data = gzip.decompress(data)
        except (OSError, EOFError, zlib.error) as e:
            raise RefusalError(f"Error reading structure from {url}: not a valid gzip file: {e}") from e
    stream = BytesIO(data)
    stream.name = url
    # Text is decoded as it is read, by the structure reader: a file that is not UTF-8 is refused as unreadable, as a
    # local file is
    return stream if binary else TextIOWrapper(stream, encoding="utf-8")


def __is_binarycif(url, structure_format):
    if structure_format is not None:
        return getattr(structure_format, "value", structure_format) == StructureFormat.bciff.value
    path = urlparse(url).path.lower()
    return path.endswith(".bcif") or path.endswith(".bcif.gz")


def concatenate_tensors(file_list, max_residues, dim=0, res_embedding_format=ResEmbeddingFormat.pt):
    """
    Concatenates a list of tensors stored in individual files along a specified dimension.
    A file that cannot be loaded is skipped with a warning, by design; a ValueError is raised only when none loads.

    Args:
        file_list (list of str): List of file paths to tensor files.
        max_residues (int): Maximum number of residues allowed in the assembly
        dim (int): The dimension along which to concatenate the tensors. Default is 0.
        res_embedding_format (ResEmbeddingFormat): Format of the residue embedding files (pt or csv).

    Returns:
        torch.Tensor: The concatenated tensor.
    """
    tensors = []
    total_residues = 0
    for file in file_list:
        try:
            tensor = load_residue_embedding(file, res_embedding_format=res_embedding_format)
            total_residues += tensor.shape[0]
            tensors.append(tensor)
        except Exception as e:
            # A warning and not an error, by design: an assembly whose chains include some for which ESM3 could not be
            # computed is still embedded from the chains that were. Only when no file loads is it an error (below).
            import logging
            logging.getLogger(__name__).warning(f"Error loading tensor from {file}: {e}")
            continue
        if total_residues > max_residues:
            break
    if tensors and len(tensors) > 0:
        tensor_cat = torch.cat(tensors, dim=dim)
        return tensor_cat
    else:
        raise ValueError(f"No valid tensors were loaded to concatenate. {', '.join(file_list)}")


# Generated by ChatGPT 5.1
import time
from typing import Callable, Iterable, Type, Any
def run_with_retries(
        func: Callable,
        *args,
        retries: int = 3,
        delay: float = 0.5,
        backoff: float = 1.0,
        exceptions: Iterable[Type[BaseException]] = (Exception,),
        **kwargs: Any
) -> Any:
    """
    Execute a function with automatic retries upon exception.

    Parameters
    ----------
    func : Callable
        The function to be executed.
    *args :
        Positional arguments forwarded to the function.
    retries : int, optional
        Maximum number of attempts. Default is 3.
    delay : float, optional
        Initial delay (seconds) before retrying. Default is 0.5.
    backoff : float, optional
        Multiplicative factor for exponential backoff.
        If 1.0, the delay remains constant.
    exceptions : iterable of Exception types, optional
        Exception types that should trigger a retry.
    **kwargs :
        Keyword arguments forwarded to the function.

    Returns
    -------
    Any
        The return value of the function if it succeeds.

    Raises
    ------
    Exception
        Re-raises the final exception after exhausting retries.
    """
    attempt = 0
    current_delay = delay

    while True:
        try:
            return func(*args, **kwargs)
        except exceptions as e:
            logger = logging.getLogger(__name__)
            logger.warning(f"Attempt {attempt} failed, will retry in {current_delay} seconds")
            logger.exception(f"Attempt {attempt} failed with exception: {str(e)}")
            attempt += 1
            if attempt > retries:
                raise e
            time.sleep(current_delay)
            current_delay *= backoff


_POINT_EXTS = ('.pt', '.csv')
_BATCH_EXTS = ('.parquet',)
_SUPPORTED_EXTS = _POINT_EXTS + _BATCH_EXTS


def _cause(exc: BaseException, limit: int = 200) -> str:
    """The first line of an exception's message, without ANSI codes (torch's bold, which would end the red of an
    'Error:' line) and cut to ``limit`` characters (a CSV parse error quotes the whole row). The exception's type comes
    first when the line holds no letter (a KeyError's key), and alone when there is no message (an
    EOFError of a cut-short read)."""
    lines = re.sub(r"\x1b\[[0-9;]*m", "", str(exc)).strip().splitlines()
    text = lines[0].strip() if lines else type(exc).__name__
    if not any(c.isalpha() for c in text):
        text = f"{type(exc).__name__}: {text}"
    return text if len(text) <= limit else f"{text[:limit]}..."


def _pt_load_cause(f: Path, exc: BaseException) -> str:
    """Why ``torch.load(f, weights_only=True)`` raised ``exc``, told from the file's first bytes where torch's error
    does not say it. torch's error for a file that is not a zip archive (torch.save's format) depends on its version:
    before 2.16 it unpickles the file and fails on the first byte it cannot use (EOFError for an empty file, KeyError:
    101 for text), from 2.16 it refuses any such file with an UnpicklingError that advises weights_only=False. An empty
    file and a file that is not a zip archive are named as such on every version; a zip archive keeps torch's error, or
    for an UnpicklingError (a pickle weights_only refuses) a cause without that advice, which the CLI cannot follow."""
    try:
        with open(f, 'rb') as fh:
            head = fh.read(4)
    except OSError:  # a missing file, a folder named *.pt: torch's own error says it
        head = None
    if head == b"":
        return "the file is empty"
    if head is not None and head != b"PK\x03\x04":
        return "it is not in the zip format that torch.save writes"
    if isinstance(exc, pickle.UnpicklingError):
        return "it holds pickled objects other than tensors, such as a numpy array, or is not a torch file"
    return _cause(exc)


def _file_vector(f: Path) -> np.ndarray:
    """The embedding vector of a .pt or .csv file, as a float32 [D] array.

    The file holds one vector: a dense tensor, or a CSV of numbers, with at most one axis longer than 1 ([D], [1, D],
    [D, 1]; a .csv of one column, as CsvBatchWriter writes a chain or assembly embedding, or of one line). Anything
    else is refused with a :class:`RefusalError` that names the file: a file that cannot be read, no values, NaN or
    infinite values (such an embedding is never found, and as a query it finds nothing), a table, such as residue
    embeddings ([L, D], one row per residue), whose mean is not a chain embedding, and fm-embedding's residue codes in
    a .pt (``--output-codes-folder``: a ``uint8 [L, 8]`` tensor, refused by its type whatever L). Non-finite values are
    reported before the shape in a CSV, where a line cut short reads as NaN (as does the empty field above the index
    column of pandas' to_csv layout), and after it in a .pt.
    """
    ext = f.suffix[1:]
    if ext == 'pt':
        try:
            emb = torch.load(f, map_location='cpu', weights_only=True)
        except Exception as exc:  # an empty or truncated file, not a torch file, a pickled object
            raise RefusalError(
                f"{f} could not be read as a tensor ({_pt_load_cause(f, exc)}). A .pt embedding holds one vector: a "
                f"tensor of D values saved with torch.save."
            ) from exc
        if not isinstance(emb, torch.Tensor):
            raise RefusalError(
                f"{f} holds a {type(emb).__name__}, not a tensor. A .pt embedding holds one vector: a tensor of D "
                f"values saved with torch.save."
            )
        if emb.dtype == torch.uint8 and emb.dim() == 2 and emb.shape[1] == 8:
            # fm-embedding's <codes folder>/<id>.pt (--output-codes-folder), which a one-residue sequence would make a
            # vector
            raise RefusalError(
                f"{f} holds residue codes (a uint8 tensor of {emb.shape[0]} x 8), as 'fm-embedding from-sequences ... "
                f"--output-codes-folder' writes them, not an embedding vector: residue codes belong in a folder of "
                f"their own (--output-codes-folder); move them out of the embedding folder."
            )
        try:
            values = emb.detach().float().numpy()
        except Exception as exc:  # a sparse, quantized, nested or meta tensor
            raise RefusalError(
                f"{f} holds a tensor that is not D dense values ({_cause(exc)}). A .pt embedding holds one vector: a "
                f"tensor of D values saved with torch.save."
            ) from exc
    else:  # .csv
        try:
            values = pd.read_csv(f, header=None).to_numpy(dtype=np.float32)
        except (ValueError, OverflowError) as exc:  # a parse, decode or empty-file error, a non-numeric or huge cell
            raise RefusalError(
                f"{f} is not a CSV of numbers ({_cause(exc)}). A .csv embedding holds one vector: numbers separated by "
                f"commas, one per line or all on one line, with no header line or index column."
            ) from exc
        except OSError as exc:  # a file that cannot be opened, or a folder named *.csv
            raise RefusalError(f"{f} could not be read ({_cause(exc)}).") from exc
    if values.size == 0:
        raise RefusalError(f"{f} holds no values.")
    axes = [n for n in values.shape if n > 1]  # the length-1 axes dropped
    bad = int(np.count_nonzero(~np.isfinite(values)))
    if bad and (ext == 'csv' or len(axes) <= 1):
        if (ext == 'csv' and bad == 1 and len(axes) > 1 and np.isnan(values[0, 0])
                and np.array_equal(values[0, 1:], np.arange(values.shape[1] - 1))):  # ',0,1,...' over 'i,...' lines
            hint = (" Its first line is a column header over an index column, as pandas' to_csv writes them unless "
                    "header=False and index=False: the empty field above the index reads as NaN.")
        elif ext == 'csv':
            hint = (" In a CSV an empty field reads as NaN: a line cut short by an interrupted write, or a comma at "
                    "the end of each line.")
        else:
            hint = ""
        raise RefusalError(
            f"{f} holds {bad} NaN or infinite value(s) among its {values.size}: such an embedding is never found, and "
            f"as a query it finds nothing.{hint}"
        )
    if len(axes) > 1:
        raise RefusalError(_table_message(f, values, axes))
    return values.reshape(-1)


def _table_message(f: Path, values: np.ndarray, axes: List[int]) -> str:
    """Why a .pt or .csv embedding file with two or more axes longer than 1 is refused, and what to do instead."""
    ext = f.suffix[1:]
    text = (
        f"{f} holds a table of {' x '.join(map(str, axes))} values, not one embedding vector. 'fm-search build "
        f"embeddings' and 'fm-search query embedding' read one embedding vector per .pt or .csv file (a .csv holds it "
        f"as one value per line or all on one line). Residue embeddings (one row per residue, as 'fm-embedding ... "
        f"residue' and 'inference residue-embedding' write them) are not chain embeddings: compute chain embeddings "
        f"with 'fm-embedding from-structures chain' or 'fm-embedding from-sequences chain', or from residue files "
        f"NAME.CHAIN.{ext} with 'inference chain-embedding --src-file LIST --res-embedding-location DIR "
        f"--res-embedding-format {ext} --output-folder OUT', LIST holding one line NAME,,CHAIN per file."
    )
    if (values.ndim == 2 and values.shape[1] == 8 and np.all(values == np.round(values))
            and values.min() >= 0 and values.max() <= 255):
        text += (f" A table of 8 columns of integers 0-255 may be residue codes, as 'fm-embedding from-sequences ... "
                 f"--output-codes-folder' writes them (<id>.{ext}): they are not embeddings either; residue codes "
                 f"belong in a folder of their own (--output-codes-folder): move them out of the embedding folder.")
    if ext == 'csv':  # pandas' layouts: a header line 0,1,...,C-1 (unless header=False), an index column
        rows, columns = values.shape
        if np.array_equal(values[0], np.arange(columns)):
            first = ",".join(map(str, range(columns))) if columns <= 3 else f"0,1,...,{columns - 1}"
            text += f" Its first line is {first}: a column header such as pandas writes unless header=False; remove it."
        if 2 in (rows, columns):
            text += " A header line, an index column or a decimal comma makes a vector a table."
    return text


class _OneDimension:
    """The one dimension of a stream's embeddings: the database's when given (a query), else the first item's."""

    def __init__(self, dimension: Optional[int]):
        self.dimension = dimension
        self.first = None  # the item that set the dimension; None when it is the database's

    def check(self, item: str, n: int) -> None:
        """Refuse ``item`` (a file, or a Parquet file and row) when its ``n`` values are not the stream's dimension."""
        if self.dimension is None:
            self.dimension, self.first = n, item
        elif n != self.dimension and self.first is None:
            raise RefusalError(
                f"{item} has {n} values, but the database has dimension {self.dimension}: query it with embeddings "
                f"of the kind it was built from."
            )
        elif n != self.dimension:
            raise RefusalError(
                f"{item} has {n} values, but {self.first} has {self.dimension}: all embeddings of a database have one "
                f"dimension."
            )


def _parquet_file(f: Path) -> pq.ParquetFile:
    """The Parquet file ``f``, which must hold the columns id and embedding (``iter_batches`` and ``read`` would drop a
    missing one without a word). A :class:`RefusalError` names a file that cannot be opened, with the system's reason
    (a missing path or broken link, no read permission: pyarrow's message puts it after the whole path, past
    :func:`_cause`'s cut), a folder, a file that cannot be read as Parquet (empty, or without the footer that an
    interrupted run leaves out) and a file without one of the two columns."""
    try:
        pf = pq.ParquetFile(f)
    except (OSError, pa.ArrowException) as exc:
        if isinstance(exc, OSError) and exc.errno:  # not opened: a missing path or broken link, no read permission
            raise RefusalError(f"{f} could not be opened ({os.strerror(exc.errno)}).") from exc
        if isinstance(f, (str, Path)) and Path(f).is_dir():  # a dataset folder named *.parquet, as Spark writes one
            raise RefusalError(f"{f} is a folder, not a Parquet file.") from exc
        raise RefusalError(
            f"{f} could not be read as Parquet ({_cause(exc)}). Write it again: an interrupted run or a damaged copy "
            f"leaves an unreadable file."
        ) from exc
    missing = [f"'{name}'" for name in ('id', 'embedding') if name not in pf.schema_arrow.names]
    if missing and _is_code_table(pf.schema_arrow):
        raise RefusalError(
            f"{f} holds residue codes, as 'fm-embedding from-sequences ... --output-codes-folder' writes them (one "
            f"table of 8-byte codes per sequence), not embeddings: residue codes belong in a folder of their own "
            f"(--output-codes-folder); move them out of the embedding folder."
        )
    if missing:
        raise RefusalError(
            f"{f} has no {' or '.join(missing)} column: a Parquet embedding file holds the columns id and embedding."
        )
    return pf


def _is_code_table(schema: pa.Schema) -> bool:
    """Whether a Parquet schema is that of fm-embedding's residue-code files (--output-codes-folder), which are not
    embeddings."""
    from foldmatch.search.residue_shards import META_RESIDUE_OUTPUT, RESIDUE_CODE_TABLE
    return (schema.metadata or {}).get(META_RESIDUE_OUTPUT) == RESIDUE_CODE_TABLE.encode("ascii")


def _read_batches(f: Path, batches: Iterator[pa.RecordBatch]) -> Iterator[pa.RecordBatch]:
    """The ``batches`` of the Parquet file ``f``: a read error (a corrupted page) is a :class:`RefusalError` that names
    the file. An error in the caller's loop body is raised in the caller, not in this generator, so it is not caught."""
    try:
        yield from batches
    except (OSError, pa.ArrowException) as exc:
        raise RefusalError(
            f"{f} could not be read as Parquet ({_cause(exc)}). Write it again: an interrupted run or a damaged copy "
            f"leaves an unreadable file."
        ) from exc


def _parquet_vectors(f: Path, batch_size: int, dimension: _OneDimension) -> Iterator[tuple[list, np.ndarray]]:
    """The (ids, [B, D] float32) batches of a Parquet file's columns id and embedding, one vector per row.

    A list of floats stores no shape, so every row of the file must hold as many values as its first row, across all
    its batches: a file of residue embeddings flattened one table per row, whose rows differ in length, is refused
    (its values were cut into equal slices, one per row). So are residue embeddings as FoldMatch writes them (one
    list of values per residue, :func:`residue_dimension`), any other 'embedding' column that is not a list of
    floats, a row with no values (null or empty) and NaN or infinite values. The file's first row is checked against
    the stream's dimension.
    """
    pf = _parquet_file(f)
    kind = pf.schema_arrow.field('embedding').type
    if residue_dimension(kind) is not None:
        raise RefusalError(
            f"{f} holds residue embeddings (one list of values per residue), not one embedding vector per row: compute "
            f"chain embeddings with 'fm-embedding from-structures chain' or 'fm-embedding from-sequences chain', or in "
            f"Python with foldmatch.inference.chain_inference.predict(src_stream=FILE, src_from=SrcTensorFrom.parquet, "
            f"out_folder=OUT), which writes one chain embedding per .csv file to the existing folder OUT."
        )
    if not ((pa.types.is_list(kind) or pa.types.is_large_list(kind) or pa.types.is_fixed_size_list(kind))
            and pa.types.is_floating(kind.value_type)):
        raise RefusalError(
            f"{f}: its 'embedding' column is of type {kind}, not a list of floating-point numbers: a row holds one "
            f"embedding vector."
        )
    first = None  # the file's first row (id, number of values)
    for record in _read_batches(f, pf.iter_batches(batch_size=batch_size, columns=['id', 'embedding'])):
        ids = record.column('id').to_pylist()
        column = record.column('embedding')
        lengths = pc.list_value_length(column).fill_null(0).to_numpy(zero_copy_only=False)
        empty = np.flatnonzero(lengths == 0)
        if empty.size:
            raise RefusalError(f"{f}: row {ids[int(empty[0])]} has no embedding.")
        first_batch = first is None
        if first_batch:
            first = (ids[0], int(lengths[0]))
        other = np.flatnonzero(lengths != first[1])
        if other.size:
            i = int(other[0])
            raise RefusalError(
                f"{f}: row {first[0]} has {first[1]} values, but row {ids[i]} has {int(lengths[i])}. A row holds one "
                f"embedding vector; rows of different lengths are usually residue embeddings flattened by an earlier "
                f"FoldMatch: compute chain embeddings with 'fm-embedding from-structures chain' or 'fm-embedding "
                f"from-sequences chain'."
            )
        if first_batch:  # after the row lengths, whose refusal says more about residue embeddings
            dimension.check(f"{f} (row {first[0]})", first[1])
        # flatten() honours a slice's offset (.values does not); the lengths are checked, so the reshape is exact.
        flat = column.flatten().to_numpy(zero_copy_only=False)
        arr = np.ascontiguousarray(flat.reshape(len(ids), first[1]).astype(np.float32, copy=False))
        finite = np.isfinite(arr)
        if not finite.all():
            i = int(np.flatnonzero(~finite.all(axis=1))[0])
            raise RefusalError(
                f"{f}: row {ids[i]} holds {first[1] - int(finite[i].sum())} NaN or infinite value(s) among its "
                f"{first[1]}: such an embedding is never found, and as a query it finds nothing."
            )
        yield ids, arr


def stream_embeddings(
        path: Path,
        file_extension: Optional[str] = None,
        batch_size: int = 32768,
        expected_dim: Optional[int] = None,
        *,
        warn_folders: bool = True,
) -> Iterator[tuple[list[str], np.ndarray]]:
    """Yield (ids, [B, D] float32) batches from a file or directory of .pt / .csv / .parquet.

    Parquet shards are streamed via ``ParquetFile.iter_batches`` (many chains per file): each
    row of the 'embedding' column, a list of floats, holds one vector, every row of a file as
    many values as its first row (:func:`_parquet_vectors`; residue embeddings, null
    rows and NaN are refused). .pt and .csv hold one chain or assembly vector per file (ID =
    filename stem) and are chunked into batches of ``batch_size``: a tensor or CSV with at
    most one axis longer than 1 ([D], [1, D], [D, 1]; a .csv of one column, as CsvBatchWriter
    writes a vector, or of one line). A table, such as residue embeddings ([L, D], one row per
    residue), is refused with a :class:`RefusalError` naming the file, not averaged: its mean
    is not a chain embedding. So are files that cannot be read, of no values or with NaN or
    infinite values (:func:`_file_vector`), and a .pt and a .csv of one stem (one id twice).
    Every embedding has one dimension: ``expected_dim`` (a query's database's) when given,
    else the first one's (Parquet files are read first, then .pt, then .csv). A single file is
    handled as a degenerate directory-of-one; ``file_extension`` is ignored in that case. A
    folder's subfolders are not read, not even one named like an embedding file, which is
    skipped with a WARNING unless ``warn_folders`` is False (:func:`embedding_files`). Before any vector is read, the
    files' aggregator is checked (:func:`check_embedding_aggregators`).
    """
    parquet_files, point_files = embedding_files(path, file_extension, warn_folders=warn_folders)
    check_embedding_aggregators(parquet_files, point_files)

    by_id = {}
    for f in point_files:
        by_id.setdefault(f.stem, []).append(f)
    pairs = [same for same in by_id.values() if len(same) > 1]  # a .pt and a .csv of one stem
    if pairs:
        a, b = pairs[0][:2]
        more = f", as do {len(pairs) - 1} more pair(s) of .pt and .csv files" if len(pairs) > 1 else ""
        raise RefusalError(
            f"{a} and {b} give the same id, {a.stem}{more}: the id of a .pt or .csv embedding is its file name "
            f"without the extension. Read one kind of file with --file-extension .pt or --file-extension .csv (runs "
            f"that write residue and chain embeddings to one folder leave such pairs)."
        )

    dimension = _OneDimension(expected_dim)
    for parquet_file in parquet_files:
        yield from _parquet_vectors(parquet_file, batch_size, dimension)

    ids_buf: list[str] = []
    emb_buf: list[np.ndarray] = []
    for f in point_files:
        vector = _file_vector(f)
        dimension.check(str(f), vector.shape[0])
        ids_buf.append(f.stem)
        emb_buf.append(vector)
        if len(ids_buf) >= batch_size:
            yield ids_buf, np.ascontiguousarray(np.stack(emb_buf))
            ids_buf, emb_buf = [], []
    if ids_buf:
        yield ids_buf, np.ascontiguousarray(np.stack(emb_buf))


def check_embedding_aggregators(parquet_files: List[Path], point_files: List[Path]) -> None:
    """Refuse (:class:`~foldmatch.aggregator_identity.AggregatorMismatchError`) a Parquet file of embeddings that
    records another aggregator than this FoldMatch's; warn once about the files that record none, which are read as
    this FoldMatch's: every .pt and .csv file (their formats hold no metadata) and the Parquet files of FoldMatch 0.15.0
    or earlier (or of other tools). Reads the Parquet footers only."""
    from foldmatch import aggregator_identity
    pinned = aggregator_identity.current()
    unrecorded = len(point_files)
    for f in parquet_files:
        try:
            recorded = aggregator_identity.from_parquet_metadata(pq.read_schema(f).metadata)
        except (pa.ArrowException, OSError):
            recorded = None  # an unreadable file: _parquet_vectors refuses it, naming it
        if recorded is None:
            unrecorded += 1
        elif recorded != pinned:
            aggregator_identity.check(recorded, f"The embedding file {f}",
                                      remedy="compute its embeddings again with this FoldMatch")
    if unrecorded:
        logging.getLogger(__name__).warning(
            f"{unrecorded} of the {len(parquet_files) + len(point_files)} embedding file(s) do not record the "
            f"aggregator that computed them (.pt and .csv files never do; Parquet files of FoldMatch 0.15.0 or earlier "
            f"do not): they are read as this FoldMatch's aggregator's ({aggregator_identity.short(pinned)}). "
            f"Embeddings of another aggregator cannot be compared with them (see the CHANGELOG, 0.16.0).")


def embedding_files(path: Path, file_extension: Optional[str] = None, *,
                    warn_folders: bool = True) -> Tuple[List[Path], List[Path]]:
    """The (Parquet files, .pt and .csv files) that stream_embeddings reads from a file or a folder, each list sorted
    by extension then name; a ValueError for a missing path, an unsupported extension or a folder without them.

    A folder is read one level deep: its files named ``*.parquet``, ``*.pt`` or ``*.csv`` (a symbolic link to a file
    is a file). An entry so named that is a folder (``x.parquet``, the dataset folder that Spark writes, say, or a
    symbolic link to a folder) is not an embedding file: it is skipped, with a WARNING that names the skipped folders
    (:func:`skipped_folders_message`; not with ``warn_folders=False``, for a listing whose folder another one reports),
    and a folder that holds no embedding file but such folders is refused as a folder without embedding files."""
    p = Path(path)
    if not p.exists():
        raise ValueError(f"Embeddings path does not exist: {path}")

    if file_extension is not None and file_extension not in _SUPPORTED_EXTS:
        raise ValueError(
            f"Unsupported file extension '{file_extension}'. "
            f"Use one of: {', '.join(_SUPPORTED_EXTS)}"
        )

    if p.is_file():
        if p.suffix not in _SUPPORTED_EXTS:
            raise ValueError(
                f"Unsupported file extension '{p.suffix}'. "
                f"Use one of: {', '.join(_SUPPORTED_EXTS)}"
            )
        files = [p]
    else:
        extensions = (file_extension,) if file_extension is not None else _SUPPORTED_EXTS
        files, folders = [], []
        for ext in extensions:
            for entry in sorted(p.glob(f"*{ext}")):
                (folders if entry.is_dir() else files).append(entry)
        if folders and warn_folders:
            logging.getLogger(__name__).warning(skipped_folders_message(path, folders))
        if not files:
            skipped = (f" ({len(folders)} folder(s) named like embedding files skipped: "
                       f"{_shown_names(folders)})" if folders else "")
            raise ValueError(
                f"No embedding files found with extensions {list(extensions)} in {path}{skipped}"
            )

    parquet_files = [f for f in files if f.suffix in _BATCH_EXTS]
    point_files = [f for f in files if f.suffix in _POINT_EXTS]
    return parquet_files, point_files


#: The skipped folders that a message names, the rest counted.
_SHOWN_FOLDERS = 5


def _shown_names(paths: List[Path]) -> str:
    shown = ", ".join(path.name for path in paths[:_SHOWN_FOLDERS])
    return shown + (f" and {len(paths) - _SHOWN_FOLDERS} more" if len(paths) > _SHOWN_FOLDERS else "")


def skipped_folders_message(path, folders: List[Path]) -> str:
    """The WARNING of :func:`embedding_files` for the folders of ``path`` named like embedding files, which it skips."""
    return (f"{path}: {len(folders)} folder(s) named like embedding files skipped, not read: {_shown_names(folders)}. "
            f"The embedding files of a folder are read, not those of its subfolders; to read the files of such a "
            f"folder (the parts of a Parquet dataset that Spark writes, say), give that folder itself.")


def refuse_repeated_query_ids(path: Path, file_extension: Optional[str] = None):
    """Refuse (RefusalError) query embeddings in which two vectors share an id (P9.N D7), read before any search as
    stream_embeddings would read them: the ids of the Parquet files (their id column only) and the stems of the .pt and
    .csv files. A search's results are kept by query id, so a repeated id kept one vector's hits and dropped the
    others' without notice. A Parquet file whose ids cannot be read, or without embeddings (fm-embedding's residue
    codes), is left to stream_embeddings, which refuses it. The folders it skips (:func:`embedding_files`) are not
    reported here: stream_embeddings, or the caller's own listing, reports them."""
    parquet_files, point_files = embedding_files(path, file_extension, warn_folders=False)
    where = {}
    for f in parquet_files:
        try:
            if 'embedding' not in pq.read_schema(f).names:
                continue    # not embeddings (fm-embedding's residue codes, say): stream_embeddings refuses it
            ids = pq.read_table(f, columns=["id"]).column("id").to_pylist()
        except Exception:
            continue
        for embedding_id in ids:
            where.setdefault(embedding_id, []).append(f.name)
    for f in point_files:
        where.setdefault(f.stem, []).append(f.name)
    repeated = [(embedding_id, files) for embedding_id, files in where.items() if len(files) > 1]
    if repeated:
        def describe(item):
            embedding_id, files = item
            counts = {name: files.count(name) for name in dict.fromkeys(files)}
            return f"{embedding_id!r} in " + " and ".join(
                f"{n} rows of {name}" if n > 1 else name for name, n in counts.items())
        listed = "; ".join(describe(item) for item in repeated[:5])
        more = f"; and {len(repeated) - 5} more ids" if len(repeated) > 5 else ""
        raise RefusalError(
            f"{path}: {len(repeated)} id(s) held by more than one query embedding: {listed}{more}. The results are "
            f"written by query id, so a repeated id would keep the hits of one of its embeddings and drop the others': "
            f"give each embedding its own id, or query its files apart (--file-extension, or one folder per kind)."
        )

STRUCTURE_FORMAT_EXTENSIONS = {
    StructureFormat.pdb: ('.pdb', '.pdb.gz'),
    StructureFormat.mmcif: ('.cif', '.cif.gz'),
    StructureFormat.bciff: ('.bcif', '.bcif.gz'),
}


def scan_structure_folder(folder_path: Path, structure_format: StructureFormat, file_extension: str=None):
    """Scan a folder for structure files and return stream tuples (name, path, name)."""
    if file_extension is not None:
        extensions = (file_extension,)
    else:
        extensions = STRUCTURE_FORMAT_EXTENSIONS.get(structure_format)
        if extensions is None:
            raise typer.BadParameter(f"Unknown structure format: {structure_format}")

    entries = []
    for filename in sorted(os.listdir(folder_path)):
        if any(filename.endswith(ext) for ext in extensions):
            file_path = os.path.join(folder_path, filename)
            name = filename
            for ext in extensions:
                if ext and name.endswith(ext):
                    name = name[:-len(ext)]
                    break
            entries.append((name, file_path, name))

    if not entries:
        raise typer.BadParameter(
            f"No structure files with extensions {extensions} found in {folder_path}"
        )

    return tuple(entries)