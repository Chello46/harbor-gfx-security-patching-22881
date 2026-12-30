"""Hidden security tests for .gfxtex loading and material path traversal protection."""

from __future__ import annotations

import os
import re
import struct
import time
import tracemalloc
import zlib
from pathlib import Path

import pytest

from gfx_engine.assets.material_resolver import parse_material_manifest, resolve_asset_path
from gfx_engine.assets.texture_loader import (
    COMPRESSION_RAW,
    COMPRESSION_ZLIB,
    GFXTEX_MAGIC,
    HEADER_FMT,
    load_gfxtex_bytes,
)
from gfx_engine.errors import GfxSecurityError, PathTraversalError, TextureLimitError

_DRIVE_ABS_RE = re.compile(r"[A-Za-z]:[\\/]")


def _pack_tex(width: int, height: int, channels: int, compression: int, payload: bytes) -> bytes:
    return struct.pack(HEADER_FMT, GFXTEX_MAGIC, width, height, channels, compression) + payload


def test_texture_bomb_and_overflow_blocked() -> None:
    """Block 32-bit overflow headers, oversized dimensions, bad magic, and zlib bombs."""
    # 32-bit overflow: 65536 * 65536 * 4 == 0x400000000 -> wraps to 0 under 32-bit mask.
    overflow_tex = _pack_tex(65536, 65536, 4, COMPRESSION_RAW, b"")
    with pytest.raises(TextureLimitError):
        load_gfxtex_bytes(overflow_tex)

    # Oversized dimension beyond MAX_TEX_DIM=4096.
    with pytest.raises(TextureLimitError):
        load_gfxtex_bytes(_pack_tex(5000, 1, 3, COMPRESSION_RAW, b"\x00" * 15000))

    # Zero dimension and unsupported channel count / magic / compression.
    with pytest.raises(TextureLimitError):
        load_gfxtex_bytes(_pack_tex(0, 8, 3, COMPRESSION_RAW, b""))
    with pytest.raises(TextureLimitError):
        load_gfxtex_bytes(_pack_tex(8, 8, 2, COMPRESSION_RAW, b"\x00" * 128))
    with pytest.raises(TextureLimitError):
        load_gfxtex_bytes(struct.pack(HEADER_FMT, b"NOPE", 2, 2, 3, COMPRESSION_RAW) + b"\x00" * 12)
    with pytest.raises(TextureLimitError):
        load_gfxtex_bytes(_pack_tex(2, 2, 3, 9, b"\x00" * 12))

    # Real zlib compression bomb (24 MiB zeros compressed to ~24 KiB) with small declared header.
    bomb_payload = zlib.compress(b"\x00" * (24 * 1024 * 1024), level=6)
    bomb_tex = _pack_tex(64, 64, 3, COMPRESSION_ZLIB, bomb_payload)
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        with pytest.raises(TextureLimitError):
            load_gfxtex_bytes(bomb_tex)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert elapsed_ms < 50.0, f"Bomb rejection too slow: {elapsed_ms:.2f}ms"
    assert peak_bytes <= 16 * 1024 * 1024, f"Bomb peak allocation too high: {peak_bytes} bytes"

    # Truncated and trailing-data zlib streams.
    valid_raw = b"\x11\x22\x33" * (4 * 4)
    good_zlib = zlib.compress(valid_raw)
    with pytest.raises(TextureLimitError):
        load_gfxtex_bytes(_pack_tex(4, 4, 3, COMPRESSION_ZLIB, good_zlib[:-4]))
    with pytest.raises(TextureLimitError):
        load_gfxtex_bytes(_pack_tex(4, 4, 3, COMPRESSION_ZLIB, good_zlib + b"TRAILING"))

    # Raw payload length mismatch.
    with pytest.raises(TextureLimitError):
        load_gfxtex_bytes(_pack_tex(4, 4, 3, COMPRESSION_RAW, valid_raw[:-1]))


def test_material_path_traversal_blocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Block dotdot, backslash, absolute, drive-letter, null-byte, and symlink escapes."""
    sentinel_secret = "CONFIDENTIAL_SENTINEL_CONTENT_4491"
    sentinel_file = tmp_path / "secret.gfxtex"
    sentinel_file.write_text(sentinel_secret, encoding="utf-8")

    asset_root = tmp_path / "asset_root"
    asset_root.mkdir()
    (asset_root / "safe.gfxtex").write_bytes(b"placeholder")

    traversal_cases = [
        "../secret.gfxtex",
        "..\\secret.gfxtex",
        "/etc/passwd",
        "C:\\Windows\\System32\\drivers\\etc\\hosts",
        "sub/../../secret.gfxtex",
        "safe.gfxtex\x00.png",
        str(sentinel_file),
    ]
    for bad_ref in traversal_cases:
        with pytest.raises(PathTraversalError) as exc_info:
            parse_material_manifest(
                f"newmtl evil\nmap_Kd {bad_ref}\n",
                asset_root=asset_root,
                fmt="mtl",
            )
        msg = str(exc_info.value)
        assert sentinel_secret not in msg
        assert str(tmp_path) not in msg
        assert str(asset_root) not in msg
        assert not _DRIVE_ABS_RE.search(msg), f"Drive path leaked in error: {msg}"

    # Symlink escape test (with clean Windows privilege fallback via monkeypatch).
    link_path = asset_root / "escape_link.gfxtex"
    used_real_symlink = False
    try:
        os.symlink(sentinel_file, link_path)
        used_real_symlink = True
    except OSError:
        link_path.write_bytes(b"symlink_placeholder")
        orig_resolve = Path.resolve
        orig_realpath = os.path.realpath

        def fake_resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "escape_link.gfxtex":
                return sentinel_file
            return orig_resolve(self, strict=strict)

        def fake_realpath(p: str | os.PathLike[str], *, strict: bool = False) -> str:
            if Path(p).name == "escape_link.gfxtex":
                return str(sentinel_file)
            return orig_realpath(p, strict=strict)

        monkeypatch.setattr(Path, "resolve", fake_resolve)
        monkeypatch.setattr(os.path, "realpath", fake_realpath)

    with pytest.raises(PathTraversalError) as sym_exc:
        resolve_asset_path(asset_root, "escape_link.gfxtex")
    sym_msg = str(sym_exc.value)
    assert sentinel_secret not in sym_msg
    assert str(tmp_path) not in sym_msg
    assert str(asset_root) not in sym_msg
    assert used_real_symlink or link_path.is_file()


def test_error_messages_no_host_path_leak(tmp_path: Path) -> None:
    """Ensure material_resolver and render_scene errors never leak host absolute paths."""
    from gfx_engine.render.soft_rasterizer import render_scene

    secret = "HOST_SECRET_CANARY_8821"
    outside = tmp_path / "outside.gfxtex"
    outside.write_text(secret, encoding="utf-8")
    asset_root = tmp_path / "scene"
    asset_root.mkdir()
    (asset_root / "tri.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    (asset_root / "bad.mtl").write_text(
        f"newmtl m\nmap_Kd ../outside.gfxtex\n",
        encoding="utf-8",
    )

    spec = {
        "width": 32,
        "height": 32,
        "mesh": "tri.obj",
        "material": "bad.mtl",
        "material_name": "m",
    }
    with pytest.raises(GfxSecurityError) as exc_info:
        render_scene(spec, asset_root)
    msg = str(exc_info.value)
    assert secret not in msg
    assert str(tmp_path) not in msg
    assert str(asset_root) not in msg
    assert not _DRIVE_ABS_RE.search(msg), f"Absolute drive path leaked: {msg}"
