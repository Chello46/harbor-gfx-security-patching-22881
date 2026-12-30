"""Loader for custom lossless .gfxtex textures (vulnerable baseline)."""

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
    raw = np.ascontiguousarray(arr).tobytes()
    if compress:
        payload = zlib.compress(raw, level=6)
        compression = COMPRESSION_ZLIB
    else:
        payload = raw
        compression = COMPRESSION_RAW
    header = struct.pack(HEADER_FMT, GFXTEX_MAGIC, width, height, channels, compression)
    return header + payload


def load_gfxtex_bytes(data: bytes) -> np.ndarray:
    """Decode .gfxtex bytes into an (H, W, C) uint8 NumPy array."""
    if len(data) < HEADER_SIZE:
        raise TextureLimitError("Truncated .gfxtex header")
    magic, width, height, channels, compression = struct.unpack(HEADER_FMT, data[:HEADER_SIZE])
    if magic != GFXTEX_MAGIC:
        raise TextureLimitError("Invalid .gfxtex magic bytes")
    if channels not in SUPPORTED_CHANNELS:
        raise TextureLimitError("Unsupported .gfxtex channel count")
    # VULNERABLE: 32-bit wraparound lets 65536x65536x4 bypass MAX_TEX_BYTES.
    expected_bytes = (width * height * channels) & 0xFFFFFFFF
    if expected_bytes > MAX_TEX_BYTES:
        raise TextureLimitError("Texture byte size exceeds limit")
    payload = data[HEADER_SIZE:]
    if compression == COMPRESSION_RAW:
        raw = payload
    elif compression == COMPRESSION_ZLIB:
        # VULNERABLE: unbounded zlib decompression allows texture bombs.
        raw = zlib.decompress(payload)
    else:
        raise TextureLimitError("Unsupported .gfxtex compression mode")
    if len(raw) != expected_bytes:
        raise TextureLimitError("Decoded texture length does not match header")
    return np.frombuffer(raw, dtype=np.uint8).reshape((height, width, channels)).copy()


def load_gfxtex_file(path: str | Path) -> np.ndarray:
    """Load and decode a .gfxtex texture file from disk."""
    return load_gfxtex_bytes(Path(path).read_bytes())
