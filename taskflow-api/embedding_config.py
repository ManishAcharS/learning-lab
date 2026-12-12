"""Shared embedding model constants.

The ingestion schema fixes the database vector width to the default output
dimension of the configured Gemini model. Changing the embedding model (or
requesting a different ``output_dimensionality``) requires a new migration; the
ingestion service rejects vectors that do not match this width before writing.

Verified against the official Gemini documentation on 2026-12-12:
``gemini-embedding-001`` returns a 3072-dimensional embedding by default.
"""

from __future__ import annotations

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 3072
