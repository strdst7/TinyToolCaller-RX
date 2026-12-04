"""pytest bootstrap: make the tinytoolcaller_rx package importable.

Pytest inserts only each test module's own directory into sys.path, so without
this root conftest `import tinytoolcaller_rx` fails (ModuleNotFoundError) even
though the package lives in src/. Keep this file — tests and notebooks depend
on it.
"""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
