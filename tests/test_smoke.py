"""Smoke test: every src module imports."""

import importlib

import pytest

MODULES = ["src", "src.ingest", "src.chunk", "src.index", "src.retrieve",
           "src.emergency", "src.guard", "src.llm", "src.pipeline"]


@pytest.mark.parametrize("name", MODULES)
def test_import(name):
    importlib.import_module(name)
