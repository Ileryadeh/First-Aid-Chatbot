"""Put the project root on sys.path so `import src` works under pytest.

Also works around a macOS crash ("Fatal Python error: Aborted" in
make_embedder): faiss and torch each ship their own OpenMP runtime, and
loading torch after faiss has started its threads aborts the process.
Allowing the duplicate runtime and importing sentence_transformers (torch)
before faiss keeps the full test run alive.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

try:  # torch before faiss; both are optional for the non-retrieval tests
    import sentence_transformers  # noqa: F401
except ImportError:
    pass
try:
    import faiss  # noqa: F401
except ImportError:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "ollama: makes a real call to a local Ollama model (skipped if unreachable)"
    )
