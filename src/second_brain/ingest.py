"""Document loading and line-aware overlapping chunking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


@dataclass
class Chunk:
    """A single indexed text chunk with exact source location metadata."""

    chunk_id: str
    source: str
    start_line: int
    end_line: int
    text: str

    @property
    def citation(self) -> str:
        """Format a human-readable citation tag."""
        return f"{self.source}#L{self.start_line}-L{self.end_line}"

    def to_dict(self) -> dict:
        """Serialize chunk to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Chunk:
        """Deserialize chunk from a dictionary."""
        return cls(**data)


def _read_lines(file_path: Path) -> list[str]:
    """Read lines from a .md, .txt, or .pdf file."""
    suffix = file_path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return file_path.read_text(encoding="utf-8", errors="replace").splitlines()

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        lines: list[str] = []
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            lines.append(f"[Page {page_num}]")
            lines.extend(page_text.splitlines())
        return lines

    return []


def chunk_lines(
    lines: list[str],
    source: str,
    max_chars: int = 600,
    overlap_lines: int = 2,
) -> list[Chunk]:
    """Split lines into overlapping chunks while preserving exact 1-based line numbers."""
    chunks: list[Chunk] = []
    n = len(lines)
    if n == 0:
        return chunks

    idx = 0
    chunk_num = 0
    while idx < n:
        start_idx = idx
        char_count = 0
        end_idx = idx

        while end_idx < n:
            line_len = len(lines[end_idx]) + 1
            if char_count > 0 and char_count + line_len > max_chars:
                break
            char_count += line_len
            end_idx += 1

        # Guarantee progress even if a single line exceeds max_chars
        if end_idx == start_idx:
            end_idx += 1

        chunk_text = "\n".join(lines[start_idx:end_idx]).strip()
        if chunk_text:
            chunk_num += 1
            chunks.append(
                Chunk(
                    chunk_id=f"{source}::chunk_{chunk_num}",
                    source=source,
                    start_line=start_idx + 1,
                    end_line=end_idx,
                    text=chunk_text,
                )
            )

        if end_idx >= n:
            break

        next_idx = max(start_idx + 1, end_idx - overlap_lines)
        idx = next_idx

    return chunks


def load_documents(
    docs_dir: Path,
    max_chars: int = 600,
    overlap_lines: int = 2,
) -> list[Chunk]:
    """Recursively load and chunk all supported documents in docs_dir."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    all_chunks: list[Chunk] = []
    files = sorted(
        p for p in docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    for file_path in files:
        rel_source = file_path.relative_to(docs_dir).as_posix()
        lines = _read_lines(file_path)
        all_chunks.extend(
            chunk_lines(
                lines=lines,
                source=rel_source,
                max_chars=max_chars,
                overlap_lines=overlap_lines,
            )
        )

    return all_chunks
