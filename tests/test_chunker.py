from citesight.ingestion.chunker import chunk_paper, Chunk
from citesight.ingestion.arxiv_fetcher import PaperMeta

def test_chunk_from_abstract_fallback():
    """When pdf_path is None, should chunk from abstract."""
    meta = PaperMeta(
        arxiv_id="test123", title="Test Paper",
        authors=["Alice", "Bob"], doi="", abstract="This is the abstract. " * 20,
        pdf_path=None, published_date="2024-01-01",
        arxiv_url="https://arxiv.org/abs/test123"
    )
    chunks = chunk_paper(meta)
    assert len(chunks) >= 1
    assert all(isinstance(c, Chunk) for c in chunks)
    assert all(c.paper_id == "test123" for c in chunks)
    assert chunks[0].section == "Abstract"
