"""Put the project root on sys.path so `import src` works under pytest."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "ollama: makes a real call to a local Ollama model (skipped if unreachable)"
    )
