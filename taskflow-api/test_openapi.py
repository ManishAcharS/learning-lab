"""Regression tests for the generated and saved OpenAPI schema.

These checks do not start the application or touch a database. They confirm
that the schema served by the app is valid OpenAPI 3.1 and matches the reviewed
copy committed at ``docs/openapi.json``, so clients cannot silently drift from
the documented contract.
"""

import json
from pathlib import Path

from openapi_spec_validator import validate

import main

SCHEMA_PATH = Path(__file__).resolve().parent / "docs" / "openapi.json"


def load_saved_schema() -> dict:
    """Load the committed OpenAPI document from disk."""
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def test_saved_openapi_schema_is_valid():
    validate(load_saved_schema())


def test_generated_openapi_schema_is_valid():
    validate(main.app.openapi())


def test_generated_schema_matches_the_committed_copy():
    assert main.app.openapi() == load_saved_schema()
