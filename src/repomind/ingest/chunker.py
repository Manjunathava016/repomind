def chunk_text(text: str, size: int = 1000, overlap: int = 200) -> list[tuple[int, str]]:
    """Split text into overlapping pieces. Returns [(start_offset, piece), ...]."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    step = size - overlap
    chunks = []
    for start in range(0, len(text), step):
        piece = text[start : start + size]
        if piece.strip():
            chunks.append((start, piece))
        if start + size >= len(text):
            break
    return chunks


def chunk_files(files: list[dict], size: int = 1000, overlap: int = 200) -> list[dict]:
    """Chunk every file. Each chunk remembers where it came from."""
    chunks = []
    for f in files:
        for start, piece in chunk_text(f["text"], size, overlap):
            chunks.append(
                {
                    "id": f"{f['path']}:{start}",
                    "path": f["path"],
                    "start": start,
                    "text": piece,
                }
            )
    return chunks