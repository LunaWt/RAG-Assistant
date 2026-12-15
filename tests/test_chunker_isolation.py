"""The chunking primitives need neither the API client nor application settings."""
from pathlib import Path
import subprocess
import sys


def test_chunker_does_not_require_application_configuration():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable, "-I", "-S", "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from app.services.chunker import chunk_with_pages; "
            "print(chunk_with_pages('<page-3/> note', 100, 5))",
            str(root),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[('note', [3])]"
