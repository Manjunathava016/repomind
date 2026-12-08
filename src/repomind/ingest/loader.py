from collections import Counter
from pathlib import Path

SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", "dist", "build", ".tox"}
EXTENSIONS = {".py", ".md", ".rst", ".txt", ".toml", ".cfg", ".yaml", ".yml"}
MAX_BYTES = 200_000  # skip huge files


def load_files(root: str) -> list[dict]:
    """Walk a folder and return [{'path': ..., 'text': ...}] for text/code files."""
    root_path = Path(root)
    files = []
    for path in sorted(root_path.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix not in EXTENSIONS:
            continue
        if path.stat().st_size > MAX_BYTES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        files.append({"path": str(path.relative_to(root_path)), "text": text})
    return files


def summarize(files: list[dict]) -> Counter:
    """Count files by extension."""
    return Counter(Path(f["path"]).suffix for f in files)