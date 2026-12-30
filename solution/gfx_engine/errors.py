"""Controlled exception hierarchy for graphics engine security checks."""

from __future__ import annotations


class GfxSecurityError(Exception):
    """Base class for all rendering engine security and validation failures."""


class MeshBoundsError(GfxSecurityError):
    """Raised when mesh counts, indices, coordinates, or buffer bounds are invalid."""


class TextureLimitError(GfxSecurityError):
    """Raised when texture dimensions, channel counts, or payload expansion exceed limits."""


class PathTraversalError(GfxSecurityError):
    """Raised when an asset path attempts to escape the configured asset root."""


class ShaderMacroError(GfxSecurityError):
    """Raised when shader macro preprocessing violates count, depth, cycle, or size limits."""


class AssetFormatError(GfxSecurityError):
    """Raised when an asset container, manifest, or header is malformed or missing."""
