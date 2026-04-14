import re
import pdfplumber
from dataclasses import dataclass

@dataclass
class Chunk:
    chunk_id: str
    paper_id: str
    text: str
    section: str
    char_start: int
    char_end: int
    paper_title: str
    authors: list[str]
    doi: str
    arxiv_url: str
    published_date: str

SECTION_PATTERNS = re.compile(
    r'^(?:\d+\.?\s+)?'
    r'(abstract|introduction|background|related work|methodology|methods|'
    r'experiments?|results?|discussion|conclusion|references?)',
    re.IGNORECASE | re.MULTILINE
)

def chunk_paper(paper, chunk_size: int = 400, overlap: int = 80) -> list[Chunk]:
    text = ""
    if paper.pdf_path:
        try:
            with pdfplumber.open(paper.pdf_path) as pdf:
                text = "\n".join(p.extract_text() or "" for p in pdf.pages)
        except Exception:
            text = ""

    if len(text.strip()) < 100:
        text = paper.abstract
        return _make_chunks(text, paper, "Abstract", chunk_size, overlap)

    return _chunk_with_sections(text, paper, chunk_size, overlap)

def _chunk_with_sections(text: str, paper, chunk_size: int, overlap: int) -> list[Chunk]:
    sections = _split_by_sections(text)
    chunks = []
    global_idx = 0
    for section_name, section_text in sections:
        new_chunks = _make_chunks(section_text, paper, section_name, chunk_size, overlap, start_idx=global_idx)
        global_idx += len(new_chunks)
        chunks.extend(new_chunks)
    return chunks if chunks else _make_chunks(text, paper, "Unknown", chunk_size, overlap)

def _split_by_sections(text: str) -> list[tuple[str, str]]:
    matches = list(SECTION_PATTERNS.finditer(text))
    if not matches:
        return [("Unknown", text)]
    sections = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections.append((m.group(1).title(), text[start:end]))
    return sections

def _make_chunks(text: str, paper, section: str, chunk_size: int, overlap: int, start_idx: int = 0) -> list[Chunk]:
    words = text.split()
    chunks = []
    idx = start_idx
    # Build word start positions in the original text
    pos = 0
    word_positions = []
    for w in words:
        start = text.find(w, pos)
        word_positions.append(start)
        pos = start + len(w)

    i = 0
    while i < len(words):
        chunk_words = words[i:i + chunk_size]
        chunk_text = " ".join(chunk_words)
        if len(chunk_text.strip()) > 50:
            char_start = word_positions[i]
            last_word_idx = min(i + len(chunk_words) - 1, len(word_positions) - 1)
            char_end = word_positions[last_word_idx] + len(words[last_word_idx])
            chunks.append(Chunk(
                chunk_id=f"{paper.arxiv_id}_{idx}",
                paper_id=paper.arxiv_id,
                text=chunk_text,
                section=section,
                char_start=char_start,
                char_end=char_end,
                paper_title=paper.title,
                authors=paper.authors,
                doi=paper.doi,
                arxiv_url=paper.arxiv_url,
                published_date=paper.published_date,
            ))
            idx += 1
        i += chunk_size - overlap
    return chunks
