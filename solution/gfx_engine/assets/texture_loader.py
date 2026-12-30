"""Hardened loader for custom lossless .gfxtex textures."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

from gfx_engine.errors import AssetFormatError, TextureLimitError

GFXTEX_MAGIC = b"GFXT"
HEADER_FMT = "<4sIIBB"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
MAX_TEX_DIM = 4096
MAX_TEX_BYTES = 64 * 1024 * 1024
SUPPORTED_CHANNELS = (3, 4)
COMPRESSION_RAW = 0
COMPRESSION_ZLIB = 1


def encode_gfxtex(pixels: np.ndarray, compress: bool = False) -> bytes:
    """Encode an HxWxC uint8 image array into .gfxtex binary bytes."""
    arr = np.asarray(pixels, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] not in SUPPORTED_CHANNELS:
        raise AssetFormatError("Texture array must have shape (H, W, 3|4)")
    height, width, channels = arr.shape
    if not (1 <= width <= MAX_TEX_DIM and 1 <= height <= MAX_TEX_DIM):
        raise TextureLimitError("Texture dimensions exceed MAX_TEX_DIM")
    if width * height * channels > MAX_TEX_BYTES:
        raise TextureLimitError("Texture byte size exceeds MAX_TEX_BYTES")
    raw = np.ascontiguousarray(arr).tobytes()
    if compress:
        payload = zlib.compress(raw, level=6)
        compression = COMPRESSION_ZLIB
    else:
        payload = raw
        compression = COMPRESSION_RAW
    header = struct.pack(HEADER_FMT, GFXTEX_MAGIC, width, height, channels, compression)
    return header + payload


def _decompress_bounded(payload: bytes, expected_bytes: int) -> bytes:
    decompressor = zlib.decompressobj()
    try:
        decoded = decompressor.decompress(payload, expected_bytes + 1)
    except zlib.error as exc:
        raise TextureLimitError("Corrupt zlib stream in .gfxtex payload") from exc
    if decompressor.unconsumed_tail or len(decoded) > expected_bytes:
        raise TextureLimitError("Decompressed texture payload exceeds header size")
    if not decompressor.eof:
        raise TextureLimitError("Truncated zlib stream in .gfxtex payload")
    if decompressor.unused_data:
        raise TextureLimitError("Unexpected trailing data after zlib stream")
    try:
        tail = decompressor.flush()
    except zlib.error as exc:
        raise TextureLimitError("Failed flushing zlib stream in .gfxtex payload") from exc
    if len(decoded) + len(tail) != expected_bytes:
        raise TextureLimitError("Decompressed texture length does not match header")
    return decoded + tail


def load_gfxtex_bytes(data: bytes) -> np.ndarray:
    """Decode .gfxtex bytes with arbitrary-precision limits and bounded zlib inflation."""
    if len(data) < HEADER_SIZE:
        raise TextureLimitError("Truncated .gfxtex header")
    magic, width, height, channels, compression = struct.unpack(HEADER_FMT, data[:HEADER_SIZE])
    if magic != GFXTEX_MAGIC:
        raise TextureLimitError("Invalid .gfxtex magic bytes")
    if not (1 <= width <= MAX_TEX_DIM and 1 <= height <= MAX_TEX_DIM):
        raise TextureLimitError("Texture dimensions out of allowed range")
    if channels not in SUPPORTED_CHANNELS:
        raise TextureLimitError("Unsupported .gfxtex channel count")
    expected_bytes = int(width) * int(height) * int(channels)
    if expected_bytes > MAX_TEX_BYTES:
        raise TextureLimitError("Texture byte size exceeds MAX_TEX_BYTES")
    payload = data[HEADER_SIZE:]
    if compression == COMPRESSION_RAW:
        if len(payload) != expected_bytes:
            raise TextureLimitError("Raw texture payload length does not match header")
        raw = payload
    elif compression == COMPRESSION_ZLIB:
        raw = _decompress_bounded(payload, expected_bytes)
    else:
        raise TextureLimitError("Unsupported .gfxtex compression mode")
    return np.frombuffer(raw, dtype=np.uint8).reshape((height, width, channels)).copy()


def load_gfxtex_file(path: str | Path) -> np.ndarray:
    """Load and decode a .gfxtex texture file with a file size guard."""
    file_path = Path(path)
    if file_path.stat().st_size > MAX_TEX_BYTES + HEADER_SIZE:
        raise TextureLimitError("Texture file size exceeds MAX_TEX_BYTES")
    return load_gfxtex_bytes(file_path.read_bytes())
